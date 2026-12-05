/* -------------------------------------------------------------------------------

   This file is part of GtkRadiant.

   GtkRadiant is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 2 of the License, or
   (at your option) any later version.

   GtkRadiant is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with GtkRadiant; if not, write to the Free Software
   Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA

   ----------------------------------------------------------------------------------

   q3map_mergeDecal

   A brush face whose shader has q3map_mergeDecal is a decal that is baked into
   the visible brush faces it lies on (same plane, same facing, same bsp model).
   Each such receiver face is cut along the decal's outline; the uncovered pieces
   keep the receiver's shader, the covered pieces get a generated shader that
   draws the receiver's base texture, blends the decal over it and then applies
   the receiver's lightmap. The generated shaders go to their own script,
   scripts/q3map2_<mapname>_decals.shader, which -bsp rewrites and -light only reads:

     <mapname>/<hash>
     {
       q3map_baseShader <receiver>      // compiler-side properties (also in -light)
       q3map_mergedDecalShader          // keeps the receiver's properties from rewriting it
       <receiver's renderer directives>
       { map <receiver base>  rgbGen identity }
       { map <decal image>  blendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA  rgbGen identity
         tcMod transform ... }          // receiver's final st -> decal st
       { map $lightmap  blendFunc GL_DST_COLOR GL_ZERO  rgbGen identity }
     }

   The decal's st are an affine function of the receiver's final st on the
   plane, so stock tcGen base + tcMod transform express them. The transform is
   fitted per emitted surface after the surface's st were biased
   (BiasSurfaceTextures), so it maps the st that end up in the bsp.

   Until then the covered pieces use a placeholder shader (a copy of the
   receiver's) per receiver texture projection and decal, so meta merging only
   joins pieces one transform can serve.

   Parts of a decal that do not merge (no receiver under them, unsupported
   receiver or decal shader, another merged decal under them) are drawn as an
   ordinary brush face with the decal's shader, and reported.

   ------------------------------------------------------------------------------- */



/* dependencies */
#include "q3map2.h"
#include <string>
#include <vector>
#include <deque>
#include <map>
#include <set>
#include <array>
#include <tuple>
#include <cmath>



namespace
{

constexpr float MERGE_CLIP_EPSILON = 0.1f;   /* windings this close to a decal edge are not cut by it */
constexpr float MERGE_MIN_AREA = 0.5f;       /* pieces smaller than this (square units) are slivers */
constexpr float MERGE_REPORT_AREA = 1.0f;    /* unmerged decal area that is reported */
constexpr double MERGED_DECAL_ST_EPSILON = 1.0 / 4096; /* decal st error (1 = the decal image) a shared or rounded transform may have */



/* -------------------------------------------------------------------------------
   shader text analysis
   ------------------------------------------------------------------------------- */

using ShaderLine = std::vector<std::string>;

struct ShaderTextParts
{
	std::vector<ShaderLine> globals;
	std::vector<std::vector<ShaderLine>> stages;
	std::string error;
};

/* splits shader text ("{ ... { stage } ... }", without the name) into shader-level lines and stage lines */
ShaderTextParts SplitShaderText( const char *text ){
	ShaderTextParts parts;
	int depth = 0;
	bool done = false;
	ShaderLine line;

	const auto flush = [&](){
		if ( !line.empty() ) {
			if ( depth == 1 ) {
				parts.globals.push_back( std::move( line ) );
			}
			else if ( depth == 2 ) {
				parts.stages.back().push_back( std::move( line ) );
			}
			else if ( parts.error.empty() ) {
				parts.error = "text outside of the shader's braces";
			}
			line.clear();
		}
	};

	for ( const char *p = text; *p != '\0' && !done; )
	{
		/* end of line */
		if ( *p == '\n' ) {
			flush();
			++p;
			continue;
		}
		if ( isspace( (unsigned char)*p ) ) {
			++p;
			continue;
		}
		/* comment */
		if ( p[ 0 ] == '/' && p[ 1 ] == '/' ) {
			while ( *p != '\0' && *p != '\n' )
				++p;
			continue;
		}

		/* token */
		const char *start = p;
		if ( *p == '{' || *p == '}' ) {
			++p;
		}
		else{
			while ( *p != '\0' && !isspace( (unsigned char)*p ) && *p != '{' && *p != '}' )
				++p;
		}
		std::string token( start, p );

		if ( token == "{" ) {
			flush();
			if ( ++depth == 2 ) {
				parts.stages.emplace_back();
			}
			else if ( depth > 2 && parts.error.empty() ) {
				parts.error = "braces nested too deep";
			}
		}
		else if ( token == "}" ) {
			flush();
			if ( --depth == 0 ) {
				done = true;
			}
		}
		else{
			line.push_back( std::move( token ) );
		}
	}
	flush();

	if ( depth != 0 && parts.error.empty() ) {
		parts.error = "unbalanced braces";
	}
	return parts;
}

std::string JoinLine( const ShaderLine& line ){
	std::string out;
	for ( const std::string& token : line ) {
		if ( !out.empty() ) {
			out += ' ';
		}
		out += token;
	}
	return out;
}

std::string Upper( std::string s ){
	for ( char& c : s )
		c = toupper( (unsigned char)c );
	return s;
}

struct StageInfo
{
	std::string mapLine;            /* "map <image>" or "clampMap <image>" */
	std::string image;
	std::string blendSrc = "GL_ONE", blendDst = "GL_ZERO";  /* no blendFunc */
	bool isLightmap = false;
	std::string reason;             /* not empty: unsupported */

	bool blendIs( const char *src, const char *dst ) const {
		return blendSrc == src && blendDst == dst;
	}
	bool blendIsNone() const {
		return blendIs( "GL_ONE", "GL_ZERO" );
	}
	bool blendIsFilter() const {
		return blendIs( "GL_DST_COLOR", "GL_ZERO" ) || blendIs( "GL_ZERO", "GL_SRC_COLOR" );
	}
	bool blendIsAlpha() const {
		return blendIs( "GL_SRC_ALPHA", "GL_ONE_MINUS_SRC_ALPHA" );
	}
};

/* reads a stage; decal: stage of the decal shader (rgbGen vertex ok, as the lightmap lights it now) */
StageInfo AnalyzeStage( const std::vector<ShaderLine>& lines, bool decal ){
	StageInfo stage;
	const auto unsupported = [&stage]( const std::string& what ){
		if ( stage.reason.empty() ) {
			stage.reason = what;
		}
	};

	for ( const ShaderLine& line : lines )
	{
		const char *kw = line[ 0 ].c_str();
		const char *arg = line.size() > 1 ? line[ 1 ].c_str() : "";

		if ( striEqual( kw, "map" ) || striEqual( kw, "clampMap" ) ) {
			if ( line.size() < 2 ) {
				unsupported( "a map without an image" );
			}
			stage.mapLine = std::string( striEqual( kw, "map" )? "map " : "clampMap " ) + arg;
			stage.image = arg;
			stage.isLightmap = striEqual( arg, "$lightmap" );
		}
		else if ( striEqual( kw, "blendFunc" ) ) {
			if ( line.size() == 2 ) {
				if ( striEqual( arg, "add" ) ) {
					stage.blendSrc = "GL_ONE", stage.blendDst = "GL_ONE";
				}
				else if ( striEqual( arg, "filter" ) ) {
					stage.blendSrc = "GL_DST_COLOR", stage.blendDst = "GL_ZERO";
				}
				else if ( striEqual( arg, "blend" ) ) {
					stage.blendSrc = "GL_SRC_ALPHA", stage.blendDst = "GL_ONE_MINUS_SRC_ALPHA";
				}
				else{
					unsupported( "blendFunc " + line[ 1 ] );
				}
			}
			else if ( line.size() >= 3 ) {
				stage.blendSrc = Upper( line[ 1 ] );
				stage.blendDst = Upper( line[ 2 ] );
			}
			else{
				unsupported( "an empty blendFunc" );
			}
		}
		else if ( striEqual( kw, "rgbGen" ) ) {
			if ( !( striEqual( arg, "identity" ) || striEqual( arg, "identityLighting" )
			     || ( decal && ( striEqual( arg, "vertex" ) || striEqual( arg, "exactVertex" ) ) ) ) ) {
				unsupported( JoinLine( line ) );
			}
		}
		else if ( striEqual( kw, "alphaGen" ) ) {
			if ( !striEqual( arg, "identity" ) ) {
				unsupported( JoinLine( line ) );
			}
		}
		else if ( striEqual( kw, "tcGen" ) ) {
			if ( !( striEqual( arg, "base" ) || striEqual( arg, "texture" ) || striEqual( arg, "lightmap" ) ) ) {
				unsupported( JoinLine( line ) );
			}
		}
		else if ( striEqual( kw, "depthFunc" ) ) {
			if ( !striEqual( arg, "lequal" ) ) {
				unsupported( JoinLine( line ) );
			}
		}
		else if ( striEqual( kw, "depthWrite" ) || striEqual( kw, "detail" ) ) {
			/* the combined material uses the receiver's depth behavior */
		}
		else{
			unsupported( "stage directive " + JoinLine( line ) );
		}
	}

	if ( stage.mapLine.empty() ) {
		unsupported( "a stage without map or clampMap" );
	}
	return stage;
}


struct ReceiverInfo
{
	std::string reason;                 /* not empty: unsupported */
	std::string baseMapLine;
	std::vector<std::string> globals;   /* renderer directives copied to the combined shader */
};

ReceiverInfo AnalyzeReceiver( const shaderInfo_t& si ){
	ReceiverInfo info;
	const auto fail = [&info]( const std::string& reason ){
		info.reason = reason;
		return info;
	};

	if ( si.compileFlags & C_NODRAW ) {
		return fail( "nodraw" );
	}
	if ( si.compileFlags & C_TRANSLUCENT ) {
		return fail( "translucent" );
	}
	if ( si.compileFlags & C_SKY ) {
		return fail( "sky" );
	}
	if ( si.compileFlags & C_FOG ) {
		return fail( "fog" );
	}
	if ( si.compileFlags & C_VERTEXLIT ) {
		return fail( "vertex lit: no lightmap" );
	}
	if ( si.compileFlags & ( C_HINT | C_SKIP | C_AREAPORTAL | C_ANTIPORTAL | C_ORIGIN ) ) {
		return fail( "a compiler-only surface" );
	}
	if ( si.polygonOffset ) {
		return fail( "polygonOffset" );
	}
	if ( si.autosprite ) {
		return fail( "autosprite" );
	}
	if ( si.indexed ) {
		return fail( "indexed (terrain) shader" );
	}
	if ( si.furNumLayers > 0 ) {
		return fail( "q3map_fur" );
	}
	if ( !strEmptyOrNull( si.cloneShader ) || !strEmptyOrNull( si.backShader ) || !strEmptyOrNull( si.remapShader ) ) {
		return fail( "q3map_cloneShader, q3map_backShader or q3map_remapShader" );
	}
	if ( si.mergeDecal ) {
		return fail( "itself a q3map_mergeDecal shader" );
	}
	if ( si.mergedDecalShader ) {
		return fail( "already a merged decal" );
	}
	if ( si.implicitMap == EImplicitMap::Masked || si.implicitMap == EImplicitMap::Blend ) {
		return fail( "implicitMask or implicitBlend" );
	}

	/* the default shader (no script): lightmap * <shader>.tga, as CustomShader() makes it */
	if ( si.shaderText == nullptr ) {
		if ( si.implicitMap == EImplicitMap::Opaque ) {
			info.baseMapLine = StringStream( "map ", si.implicitImagePath, ".tga" ).c_str();
		}
		else{
			info.baseMapLine = StringStream( "map ", si.shader, ".tga" ).c_str();
		}
		return info;
	}

	const ShaderTextParts parts = SplitShaderText( si.shaderText );
	if ( !parts.error.empty() ) {
		return fail( "shader text has " + parts.error );
	}

	/* shader-level directives */
	for ( const ShaderLine& line : parts.globals )
	{
		const char *kw = line[ 0 ].c_str();
		if ( striEqualPrefix( kw, "qer_" ) || striEqualPrefix( kw, "q3map_" )
		  || striEqual( kw, "tessSize" ) || striEqual( kw, "light" ) ) {
			/* compiler or editor only: q3map_baseShader carries these */
		}
		else if ( striEqual( kw, "implicitMap" ) && si.implicitMap == EImplicitMap::Opaque ) {
			/* handled below */
		}
		else if ( striEqual( kw, "surfaceparm" ) || striEqual( kw, "cull" ) || striEqual( kw, "nopicmip" )
		       || striEqual( kw, "nomipmaps" ) || striEqual( kw, "entityMergable" ) || striEqual( kw, "sort" ) ) {
			info.globals.push_back( JoinLine( line ) );
		}
		else{
			return fail( "shader directive " + JoinLine( line ) );
		}
	}

	/* et implicitMap: lightmap * image */
	if ( si.implicitMap == EImplicitMap::Opaque ) {
		info.baseMapLine = StringStream( "map ", si.implicitImagePath, ".tga" ).c_str();
		return info;
	}

	/* exactly one base texture and a standard lightmap */
	if ( parts.stages.size() != 2 ) {
		return fail( StringStream( parts.stages.size(), " stages, not a base texture and a lightmap" ).c_str() );
	}
	const StageInfo a = AnalyzeStage( parts.stages[ 0 ], false );
	const StageInfo b = AnalyzeStage( parts.stages[ 1 ], false );
	for ( const StageInfo *stage : { &a, &b } )
		if ( !stage->reason.empty() ) {
			return fail( "a stage has " + stage->reason );
		}
	if ( a.isLightmap == b.isLightmap ) {
		return fail( "not a base texture and a $lightmap stage" );
	}
	const StageInfo& base = a.isLightmap ? b : a;
	if ( base.image.empty() || base.image[ 0 ] == '$' || base.image[ 0 ] == '*' ) {
		return fail( "base stage maps " + base.image );
	}
	if ( a.isLightmap ) {
		/* lightmap, then texture * lightmap */
		if ( !a.blendIsNone() || !b.blendIsFilter() ) {
			return fail( "a $lightmap stage then a texture stage, but not blendFunc filter" );
		}
	}
	else{
		/* texture, then lightmap * texture */
		if ( !a.blendIsNone() || !b.blendIsFilter() ) {
			return fail( "a texture stage then a $lightmap stage, but not blendFunc filter" );
		}
	}

	info.baseMapLine = base.mapLine;
	return info;
}


struct DecalStageInfo
{
	std::string reason;
	std::string mapLine;
};

DecalStageInfo AnalyzeDecalShader( const shaderInfo_t& si ){
	DecalStageInfo info;
	if ( si.shaderText == nullptr ) {
		info.reason = "the decal shader has no stages";
		return info;
	}
	const ShaderTextParts parts = SplitShaderText( si.shaderText );
	if ( !parts.error.empty() ) {
		info.reason = "the decal shader text has " + parts.error;
		return info;
	}
	if ( parts.stages.size() != 1 ) {
		info.reason = StringStream( "the decal shader has ", parts.stages.size(), " stages, not one alpha-blended image stage" ).c_str();
		return info;
	}
	const StageInfo stage = AnalyzeStage( parts.stages[ 0 ], true );
	if ( !stage.reason.empty() ) {
		info.reason = "the decal stage has " + stage.reason;
	}
	else if ( stage.isLightmap || stage.image.empty() || stage.image[ 0 ] == '$' || stage.image[ 0 ] == '*' ) {
		info.reason = "the decal stage maps " + stage.image + ", not an image";
	}
	else if ( !stage.blendIsAlpha() ) {
		info.reason = "the decal stage is not blendFunc blend (GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA)";
	}
	else{
		info.mapLine = stage.mapLine;
	}
	return info;
}



/* -------------------------------------------------------------------------------
   geometry
   ------------------------------------------------------------------------------- */

/* the planes through the edges of the convex winding w, perpendicular to its plane, facing out */
std::vector<Plane3f> EdgePlanes( const winding_t& w, const Vector3& normal ){
	std::vector<Plane3f> planes;
	const Vector3 center = WindingCenter( w );
	for ( size_t i = 0; i < w.size(); ++i )
	{
		const Vector3& p0 = w[ i ];
		const Vector3& p1 = w[ ( i + 1 ) % w.size() ];
		const Vector3 edge = p1 - p0;
		if ( vector3_length( edge ) < 0.001f ) {
			continue;
		}
		Plane3f plane( vector3_normalised( vector3_cross( edge, normal ) ), 0 );
		plane.dist() = vector3_dot( plane.normal(), p0 );
		if ( plane3_distance_to_point( plane, center ) > 0 ) {
			plane.normal() = -plane.normal();
			plane.dist() = -plane.dist();
		}
		planes.push_back( plane );
	}
	return planes;
}

/* the part of w inside the convex region bounded by planes; the parts outside are appended to outside */
winding_t ClipToRegion( const winding_t& w, const std::vector<Plane3f>& planes, std::vector<winding_t> *outside ){
	winding_t rest = w;
	for ( const Plane3f& plane : planes )
	{
		auto [front, back] = ClipWindingEpsilon( rest, plane, MERGE_CLIP_EPSILON );
		if ( outside != nullptr && !front.empty() ) {
			outside->push_back( std::move( front ) );
		}
		rest.swap( back );
		if ( rest.empty() ) {
			break;
		}
	}
	return rest;
}

/* the convex pieces of each of pieces that lie outside every winding in cut */
std::vector<winding_t> Subtract( std::vector<winding_t> pieces, const std::vector<winding_t>& cut, const Vector3& normal ){
	for ( const winding_t& c : cut )
	{
		const std::vector<Plane3f> planes = EdgePlanes( c, normal );
		std::vector<winding_t> next;
		for ( const winding_t& piece : pieces )
		{
			std::vector<winding_t> outside;
			const winding_t inside = ClipToRegion( piece, planes, &outside );
			if ( inside.empty() || WindingArea( inside ) < MERGE_MIN_AREA ) {
				next.push_back( piece );
			}
			else{
				for ( winding_t& o : outside )
					next.push_back( std::move( o ) );
			}
		}
		pieces.swap( next );
	}
	std::erase_if( pieces, []( const winding_t& w ){ return w.size() < 3 || WindingArea( w ) < MERGE_MIN_AREA; } );
	return pieces;
}

/* inserts into the edges of each winding the corners of the others that lie on them, so the pieces of one face
   share all their vertices: no t-junctions inside the face, whose fixing would give the inserted verts st
   interpolated along an edge the snapped vertex is slightly off */
void MakeConforming( std::vector<winding_t*>& windings ){
	constexpr float epsilon = 0.02f;
	std::vector<Vector3> corners;
	for ( const winding_t *w : windings )
		corners.insert( corners.end(), w->cbegin(), w->cend() );

	for ( winding_t *w : windings )
	{
		winding_t out;
		for ( size_t i = 0; i < w->size(); ++i )
		{
			const Vector3& p0 = ( *w )[ i ];
			const Vector3& p1 = ( *w )[ ( i + 1 ) % w->size() ];
			out.push_back( p0 );

			const Vector3 edge = p1 - p0;
			const float length = vector3_length( edge );
			if ( length < 2 * epsilon ) {
				continue;
			}
			const Vector3 dir = edge / length;
			std::vector<std::pair<float, Vector3>> onEdge;
			for ( const Vector3& c : corners )
			{
				const float t = vector3_dot( c - p0, dir );
				if ( t > epsilon && t < length - epsilon && vector3_length( c - ( p0 + dir * t ) ) < epsilon
				  && std::ranges::none_of( onEdge, [&c]( const auto& e ){ return vector3_equal_epsilon( e.second, c, epsilon ); } ) ) {
					onEdge.emplace_back( t, c );
				}
			}
			std::ranges::sort( onEdge, {}, &std::pair<float, Vector3>::first );
			for ( const auto& e : onEdge )
				out.push_back( e.second );
		}
		if ( out.size() <= MAX_POINTS_ON_WINDING ) {
			w->swap( out );
		}
	}
}

float TotalArea( const std::vector<winding_t>& pieces ){
	float area = 0;
	for ( const winding_t& w : pieces )
		area += WindingArea( w );
	return area;
}

/* st at the plane point closest to the world origin and its derivatives along the plane's axis base */
struct Projection
{
	Vector2 st0, dS, dT;
	bool degenerate() const {
		return std::fabs( dS[ 0 ] * dT[ 1 ] - dS[ 1 ] * dT[ 0 ] ) < 1e-8f;
	}
};

Projection SideProjection( const side_t& side, const shaderInfo_t& si, const Vector3& origin, bool tcMod ){
	const plane_t& plane = mapplanes[ side.planenum ];
	Vector3 texX, texY;
	ComputeAxisBase( plane.normal(), texX, texY );
	const Vector3 p0 = plane.normal() * plane.dist();
	const auto st = [&]( const Vector3& p ){
		Vector2 st = SideTexcoordForPoint( side, si, p + origin );
		if ( tcMod ) {
			TCMod( si.mod, st );
		}
		return st;
	};
	const Vector2 st0 = st( p0 );
	return Projection{ st0, st( p0 + texX ) - st0, st( p0 + texY ) - st0 };
}



/* -------------------------------------------------------------------------------
   state
   ------------------------------------------------------------------------------- */

struct MergeDecal
{
	const brush_t *brush;
	const side_t *mapSide;              /* the decal face (culled) */
	side_t side;                        /* copy of the decal face, not culled; drawn for the parts that do not merge */
	shaderInfo_t *si;
	Vector3 origin;                     /* entity origin brush offset, as DrawSurfaceForSide() adds it */
	winding_t winding;
	MinMax bounds;
	std::vector<Plane3f> edges;
	Vector2 bias{ 0, 0 };               /* the st bias the face would get as a normal surface */
	std::string reason;                 /* not empty: the decal can not merge at all */
	std::string mapLine;

	std::vector<winding_t> merged;      /* covered receiver pieces */
	std::vector<winding_t> blocked;     /* overlaps with receivers it could not merge into */
	std::set<std::string> reasons;
	std::set<const side_t*> receivers;
};

struct PendingMerge
{
	const shaderInfo_t *receiver;
	ReceiverInfo receiverInfo;
	size_t decal;
	shaderInfo_t *placeholder;
};

std::deque<MergeDecal> g_decals;
std::vector<size_t> g_entityDecals;
std::deque<PendingMerge> g_pending;
std::map<std::tuple<const shaderInfo_t*, size_t, std::array<long long, 6>>, size_t> g_pendingByKey;
std::map<const shaderInfo_t*, ReceiverInfo> g_receivers;
std::deque<side_t> g_mergeSides;    /* sides referenced by the drawsurfs made here */
std::set<const shaderInfo_t*> g_mergedShaders;
/* the generated shaders by their text without the transform, with the transform each has: a surface that one of
   them already serves within MERGED_DECAL_ST_EPSILON reuses it, so placements that agree share one shader */
std::map<std::string, std::vector<std::pair<std::array<double, 6>, shaderInfo_t*>>> g_mergedByText;
int g_numMergeFailures;

const ReceiverInfo& ReceiverInfoFor( const shaderInfo_t& si ){
	auto it = g_receivers.find( &si );
	if ( it == g_receivers.end() ) {
		it = g_receivers.emplace( &si, AnalyzeReceiver( si ) ).first;
	}
	return it->second;
}

long long Quantize( float value, float scale ){
	return std::llround( double( value ) * scale );
}

/* the side the covered pieces of receiver side rside under decal d reference: its shader is the placeholder */
const side_t *PlaceholderSide( const side_t& rside, size_t decal, const ReceiverInfo& info, const Projection& projection ){
	const shaderInfo_t *rsi = rside.shaderInfo;
	const auto key = std::make_tuple( rsi, decal, std::array<long long, 6>{
		Quantize( projection.st0[ 0 ], 1e4f ), Quantize( projection.st0[ 1 ], 1e4f ),
		Quantize( projection.dS[ 0 ], 1e7f ), Quantize( projection.dS[ 1 ], 1e7f ),
		Quantize( projection.dT[ 0 ], 1e7f ), Quantize( projection.dT[ 1 ], 1e7f ) } );

	auto it = g_pendingByKey.find( key );
	if ( it == g_pendingByKey.end() ) {
		const size_t index = g_pending.size();
		shaderInfo_t& placeholder = AllocShaderInfoCopy( StringStream( "_q3map2_mergedecal_pending_", index ), *rsi );
		placeholder.mergeDecalPending = index + 1;
		placeholder.cloneShader = nullptr;
		placeholder.backShader = nullptr;
		placeholder.remapShader = nullptr;
		g_pending.push_back( PendingMerge{ rsi, info, decal, &placeholder } );
		it = g_pendingByKey.emplace( key, index ).first;
	}

	side_t& side = g_mergeSides.emplace_back( rside );
	side.shaderInfo = g_pending[ it->second ].placeholder;
	side.culled = false;
	side.outputNum = -1;    /* the bsp brush side keeps the receiver's shader */
	return &side;
}

Vector2 DecalTexcoord( const MergeDecal& d, const Vector3& vTranslated ){
	Vector2 st = SideTexcoordForPoint( d.side, *d.si, vTranslated );
	TCMod( d.si->mod, st );
	return st - d.bias;
}

/* solves the 3x3 system m x = b, false if singular */
bool Solve3( double m[ 3 ][ 3 ], double b[ 3 ], double x[ 3 ] ){
	double a[ 3 ][ 4 ];
	for ( int i = 0; i < 3; ++i ) {
		for ( int j = 0; j < 3; ++j )
			a[ i ][ j ] = m[ i ][ j ];
		a[ i ][ 3 ] = b[ i ];
	}
	for ( int c = 0; c < 3; ++c )
	{
		int pivot = c;
		for ( int r = c + 1; r < 3; ++r )
			if ( std::fabs( a[ r ][ c ] ) > std::fabs( a[ pivot ][ c ] ) ) {
				pivot = r;
			}
		if ( std::fabs( a[ pivot ][ c ] ) < 1e-12 ) {
			return false;
		}
		std::swap( a[ c ], a[ pivot ] );
		for ( int r = 0; r < 3; ++r )
		{
			if ( r != c ) {
				const double f = a[ r ][ c ] / a[ c ][ c ];
				for ( int k = c; k < 4; ++k )
					a[ r ][ k ] -= f * a[ c ][ k ];
			}
		}
	}
	for ( int i = 0; i < 3; ++i )
		x[ i ] = a[ i ][ 3 ] / a[ i ][ i ];
	return true;
}

std::string FormatNumber( double value, int decimals ){
	if ( std::fabs( value - std::round( value ) ) < 1e-6 ) {
		value = std::round( value );
	}
	if ( value == 0 ) {
		value = 0;  /* no -0 */
	}
	char buffer[ 64 ];
	snprintf( buffer, sizeof( buffer ), "%.*f", decimals, value );
	/* trim zeros */
	char *end = buffer + strlen( buffer ) - 1;
	while ( *end == '0' )
		*end-- = '\0';
	if ( *end == '.' ) {
		*end = '\0';
	}
	return strEqual( buffer, "-0" )? "0" : buffer;
}

} // namespace



/*
   CollectMergeDecals()
   takes the q3map_mergeDecal brush faces of entity e out of the normal face path, before coplanar face culling
   and clipping into the tree, keeping their whole windings; MergeEntityDecals() draws them
 */

void CollectMergeDecals( entity_t& e ){
	g_entityDecals.clear();

	for ( brush_t& b : e.brushes )
	{
		for ( side_t& side : b.sides )
		{
			if ( side.bevel || side.winding.size() < 3 || side.shaderInfo == nullptr || !side.shaderInfo->mergeDecal ) {
				continue;
			}

			MergeDecal& d = g_decals.emplace_back();
			d.brush = &b;
			d.mapSide = &side;
			d.side = side;
			d.side.culled = false;
			d.si = side.shaderInfo;
			d.origin = e.originbrush_origin;
			d.winding = side.winding;
			WindingExtendBounds( d.winding, d.bounds );
			d.edges = EdgePlanes( d.winding, mapplanes[ side.planenum ].normal() );

			/* the st bias BiasSurfaceTextures() would give the decal face (matters for clampMap) */
			if ( !d.si->globalTexture ) {
				Vector2 mins( 999999, 999999 ), maxs( -999999, -999999 );
				for ( const Vector3& p : d.winding )
				{
					Vector2 st = SideTexcoordForPoint( d.side, *d.si, p + d.origin );
					TCMod( d.si->mod, st );
					for ( int i = 0; i < 2; ++i ) {
						value_minimize( mins[ i ], st[ i ] );
						value_maximize( maxs[ i ], st[ i ] );
					}
				}
				for ( int i = 0; i < 2; ++i )
					d.bias[ i ] = floor( 0.5f * ( mins[ i ] + maxs[ i ] ) );
			}

			/* can it merge at all */
			const DecalStageInfo stage = AnalyzeDecalShader( *d.si );
			d.reason = stage.reason;
			d.mapLine = stage.mapLine;
			if ( d.reason.empty() && flat ) {
				d.reason = "-flat replaces texture coordinates";
			}
			if ( d.reason.empty() && SideProjection( d.side, *d.si, d.origin, true ).degenerate() ) {
				d.reason = "the decal face's texture projection is degenerate";
			}
			if ( d.reason.empty() && d.edges.size() < 3 ) {
				d.reason = "the decal face is degenerate";
			}

			/* the face is drawn by MergeEntityDecals(): baked into receivers, or as a normal face where it can not */
			side.culled = true;

			g_entityDecals.push_back( g_decals.size() - 1 );
		}
	}

	if ( !g_entityDecals.empty() ) {
		Sys_FPrintf( SYS_VRB, "%9zu q3map_mergeDecal faces\n", g_entityDecals.size() );
	}
}



/*
   MergeEntityDecals()
   cuts the face surfaces of entity e along the q3map_mergeDecal faces lying on them
   and draws what does not merge as normal decal faces
 */

void MergeEntityDecals( const entity_t& e, const tree_t& tree ){
	if ( g_entityDecals.empty() ) {
		return;
	}

	/* note it */
	Sys_FPrintf( SYS_VRB, "--- MergeEntityDecals ---\n" );

	/* decals by plane */
	std::map<int, std::vector<size_t>> byPlane;
	for ( const size_t i : g_entityDecals )
		byPlane[ g_decals[ i ].side.planenum ].push_back( i );

	int numCut = 0, numCovered = 0;

	/* walk the original surfaces, numMapDrawSurfs grows */
	const int numSurfs = numMapDrawSurfs;
	for ( int s = e.firstDrawSurf; s < numSurfs; ++s )
	{
		mapDrawSurface_t& ds = mapDrawSurfs[ s ];
		if ( ds.type != ESurfaceType::Face || !ds.planar || ds.mapBrush == nullptr || ds.sideRefs.empty() || ds.verts.size() < 3 ) {
			continue;
		}
		const auto found = byPlane.find( ds.planeNum );
		if ( found == byPlane.end() ) {
			continue;
		}
		const side_t& rside = *ds.sideRefs.front();
		if ( rside.shaderInfo == nullptr || rside.planenum != ds.planeNum ) {
			continue;
		}

		struct Piece
		{
			winding_t w;
			const side_t *side;     /* null: uncovered */
			size_t decal;
		};
		const winding_t rwinding = WindingFromDrawSurf( ds );
		MinMax rbounds;
		WindingExtendBounds( rwinding, rbounds );
		std::vector<Piece> pieces{ Piece{ rwinding, nullptr, 0 } };
		bool cut = false;

		for ( const size_t di : found->second )
		{
			MergeDecal& d = g_decals[ di ];
			if ( !d.bounds.test( rbounds, MERGE_CLIP_EPSILON ) ) {
				continue;
			}

			std::vector<Piece> next;
			for ( Piece& piece : pieces )
			{
				std::vector<winding_t> outside;
				winding_t inside = ClipToRegion( piece.w, d.edges, &outside );
				if ( inside.size() < 3 || WindingArea( inside ) < MERGE_MIN_AREA ) {
					next.push_back( std::move( piece ) );
					continue;
				}

				/* why could it not merge */
				const char *problem = nullptr;
				std::string receiverProblem;
				if ( !d.reason.empty() ) {
					problem = d.reason.c_str();
				}
				else if ( piece.side != nullptr ) {
					problem = "it overlaps another merged decal";
				}
				else{
					const ReceiverInfo& info = ReceiverInfoFor( *rside.shaderInfo );
					if ( !info.reason.empty() ) {
						receiverProblem = StringStream( "receiver ", rside.shaderInfo->shader, " is not supported (", info.reason.c_str(), ")" ).c_str();
					}
					else if ( SideProjection( rside, *rside.shaderInfo, e.originbrush_origin, false ).degenerate() ) {
						receiverProblem = StringStream( "receiver ", rside.shaderInfo->shader, " has a degenerate texture projection" ).c_str();
					}
					if ( !receiverProblem.empty() ) {
						problem = receiverProblem.c_str();
					}
				}
				if ( problem != nullptr ) {
					d.reasons.insert( problem );
					d.blocked.push_back( std::move( inside ) );
					next.push_back( std::move( piece ) );
					continue;
				}

				/* split it */
				const side_t *covered = PlaceholderSide( rside, di, ReceiverInfoFor( *rside.shaderInfo ),
				                                         SideProjection( rside, *rside.shaderInfo, e.originbrush_origin, false ) );
				for ( winding_t& o : outside )
					if ( o.size() >= 3 ) {
						next.push_back( Piece{ std::move( o ), nullptr, 0 } );
					}
				d.merged.push_back( inside );
				d.receivers.insert( &rside );
				next.push_back( Piece{ std::move( inside ), covered, di } );
				cut = true;
			}
			pieces.swap( next );
		}

		if ( !cut ) {
			continue;
		}

		/* replace the surface by its pieces */
		{
			std::vector<winding_t*> windings;
			for ( Piece& piece : pieces )
				windings.push_back( &piece.w );
			MakeConforming( windings );
		}
		const brush_t& brush = *ds.mapBrush;
		const int fogNum = ds.fogNum;
		ClearSurface( ds );
		++numCut;
		for ( const Piece& piece : pieces )
		{
			mapDrawSurface_t *nds = DrawSurfaceForSide( e, brush, piece.side != nullptr ? *piece.side : rside, piece.w );
			if ( nds != nullptr ) {
				nds->fogNum = fogNum;
				if ( piece.side != nullptr ) {
					++numCovered;
				}
			}
		}
	}

	/* report, and draw what did not merge as a normal decal face */
	int numMerged = 0, numLegacy = 0;
	for ( const size_t di : g_entityDecals )
	{
		MergeDecal& d = g_decals[ di ];
		const Vector3& normal = mapplanes[ d.side.planenum ].normal();
		const float area = WindingArea( d.winding );
		const std::vector<winding_t> rest = Subtract( { d.winding }, d.merged, normal );
		const float restArea = TotalArea( rest );

		if ( restArea < MERGE_REPORT_AREA ) {
			++numMerged;
			Sys_FPrintf( SYS_VRB, "q3map_mergeDecal: entity %d brush %d (%s) merged into %zu receiver faces\n",
			             d.brush->entityNum, d.brush->brushNum, d.si->shader.c_str(), d.receivers.size() );
			continue;
		}

		/* where no receiver is */
		if ( TotalArea( Subtract( rest, d.blocked, normal ) ) >= MERGE_REPORT_AREA ) {
			d.reasons.insert( "no visible brush face on the same plane (with the same facing) under it" );
		}
		std::string reasons;
		for ( const std::string& reason : d.reasons ) {
			reasons += reasons.empty()? "" : "; ";
			reasons += reason;
		}

		++g_numMergeFailures;
		Sys_Warning( "q3map_mergeDecal: entity %d brush %d (%s) near ( %.0f %.0f %.0f ): %.0f of %.0f square units not merged: %s\n"
		             "         drawing that part as a normal decal face\n",
		             d.brush->entityNum, d.brush->brushNum, d.si->shader.c_str(),
		             d.bounds.origin()[ 0 ], d.bounds.origin()[ 1 ], d.bounds.origin()[ 2 ],
		             restArea, area, reasons.c_str() );
		if ( mergeDecalStrict ) {
			Error( "q3map_mergeDecal failed with -mergedecalstrict" );
		}

		/* the legacy path: the visible part, as ClipSidesIntoTree() would have drawn it */
		side_t& side = g_mergeSides.emplace_back( d.side );
		side.outputNum = d.mapSide->outputNum;  /* set by EmitBrushes() after CollectMergeDecals(): FixBrushSides() links the bsp brush side */
		for ( const winding_t& w : rest )
		{
			const winding_t hull = VisibleHullForWinding( w, side, tree );
			if ( hull.size() >= 3 && DrawSurfaceForSide( e, *d.brush, side, hull ) != nullptr ) {
				++numLegacy;
			}
		}
	}

	Sys_FPrintf( SYS_VRB, "%9zu q3map_mergeDecal faces (%d fully merged)\n", g_entityDecals.size(), numMerged );
	Sys_FPrintf( SYS_VRB, "%9d receiver faces cut, %d covered pieces\n", numCut, numCovered );
	Sys_FPrintf( SYS_VRB, "%9d unmerged decal pieces drawn as normal faces\n", numLegacy );

	g_entityDecals.clear();
}



/*
   FinalizeMergedDecalSurface()
   the combined shader of a covered surface (whose shader is a placeholder), for its final st
 */

shaderInfo_t& FinalizeMergedDecalSurface( const entity_t& e, const mapDrawSurface_t& ds ){
	const PendingMerge& pm = g_pending[ ds.shaderInfo->mergeDecalPending - 1 ];
	const MergeDecal& d = g_decals[ pm.decal ];

	/* least squares fit of decal st = M * st + t over the surface's verts (exact, both are affine on the plane) */
	double m[ 3 ][ 3 ] = {}, bs[ 3 ] = {}, bt[ 3 ] = {};
	std::vector<Vector2> decalST;
	for ( const bspDrawVert_t& vert : ds.verts )
	{
		const Vector2 dst = DecalTexcoord( d, vert.xyz + e.originbrush_origin );
		decalST.push_back( dst );
		const double r[ 3 ] = { vert.st[ 0 ], vert.st[ 1 ], 1.0 };
		for ( int i = 0; i < 3; ++i ) {
			for ( int j = 0; j < 3; ++j )
				m[ i ][ j ] += r[ i ] * r[ j ];
			bs[ i ] += r[ i ] * dst[ 0 ];
			bt[ i ] += r[ i ] * dst[ 1 ];
		}
	}
	double xs[ 3 ], xt[ 3 ];
	if ( ds.verts.size() < 3 || !Solve3( m, bs, xs ) || !Solve3( m, bt, xt ) ) {
		Sys_Warning( "q3map_mergeDecal: can not fit the decal's texture coordinates on a surface of %s (%zu verts), drawing it without the decal\n",
		             pm.receiver->shader.c_str(), ds.verts.size() );
		return *const_cast<shaderInfo_t*>( pm.receiver );
	}

	/* how far a transform puts the verts from their decal st */
	const auto errorOf = [&]( const std::array<double, 6>& r ){
		double error = 0;
		for ( size_t i = 0; i < ds.verts.size(); ++i )
		{
			const Vector2& st = ds.verts[ i ].st;
			value_maximize( error, std::fabs( r[ 0 ] * st[ 0 ] + r[ 1 ] * st[ 1 ] + r[ 2 ] - decalST[ i ][ 0 ] ) );
			value_maximize( error, std::fabs( r[ 3 ] * st[ 0 ] + r[ 4 ] * st[ 1 ] + r[ 5 ] - decalST[ i ][ 1 ] ) );
		}
		return error;
	};

	/* the combined material: base, decal blended over it, lightmap
	   tcMod transform <m00> <m01> <m10> <m11> <t0> <t1>: s' = s * m00 + t * m10 + t0, t' = s * m01 + t * m11 + t1 */
	std::string shaderText = StringStream( "\n{ // Q3Map2 q3map_mergeDecal: ", d.si->shader, " on ", pm.receiver->shader, "\n"
	                                       "\tq3map_baseShader ", pm.receiver->shader, "\n"
	                                       "\tq3map_mergedDecalShader\n" ).c_str();
	for ( const std::string& line : pm.receiverInfo.globals )
		shaderText += "\t" + line + "\n";
	shaderText += "\t{\n"
	              "\t\t" + pm.receiverInfo.baseMapLine + "\n"
	              "\t\trgbGen identity\n"
	              "\t}\n"
	              "\t{\n"
	              "\t\t" + d.mapLine + "\n"
	              "\t\tblendFunc GL_SRC_ALPHA GL_ONE_MINUS_SRC_ALPHA\n"
	              "\t\trgbGen identity\n"
	              "\t\ttcMod transform ";
	const size_t transformAt = shaderText.size();
	shaderText += "\n"
	              "\t}\n"
	              "\t{\n"
	              "\t\tmap $lightmap\n"
	              "\t\tblendFunc GL_DST_COLOR GL_ZERO\n"
	              "\t\trgbGen identity\n"
	              "\t}\n"
	              "}\n";

	/* an earlier shader of the same decal on the same receiver that already serves this surface */
	auto& sameText = g_mergedByText[ shaderText ];
	for ( const auto& [ transform, shader ] : sameText )
		if ( errorOf( transform ) <= MERGED_DECAL_ST_EPSILON ) {
			return *shader;
		}

	/* the transform with the fewest decimals that still maps the verts: fit noise does not split shaders */
	const std::array<double, 6> t{ xs[ 0 ], xs[ 1 ], xs[ 2 ], xt[ 0 ], xt[ 1 ], xt[ 2 ] };
	std::array<std::string, 6> text;
	std::array<double, 6> rounded;
	double error = 0;
	for ( int decimals = 1; decimals <= 6; ++decimals )
	{
		for ( size_t i = 0; i < 6; ++i ) {
			text[ i ] = FormatNumber( t[ i ], decimals );
			rounded[ i ] = atof( text[ i ].c_str() );
		}
		error = errorOf( rounded );
		if ( error <= MERGED_DECAL_ST_EPSILON ) {
			break;
		}
	}
	if ( error > 1e-3 ) {
		Sys_Warning( "q3map_mergeDecal: decal texture coordinates of %s on %s are off by up to %f\n",
		             d.si->shader.c_str(), pm.receiver->shader.c_str(), error );
	}
	shaderText.insert( transformAt, text[ 0 ] + " " + text[ 3 ] + " " + text[ 1 ] + " " + text[ 4 ] + " " + text[ 2 ] + " " + text[ 5 ] );

	/* identical texts share one shader by name */
	shaderInfo_t& csi = CustomShaderFromText( *pm.receiver, shaderText.c_str() );
	csi.mergedDecalShader = true;
	csi.mergeDecal = false;
	csi.mergeDecalPending = 0;
	csi.implicitMap = EImplicitMap::None;
	csi.styleMarker = 0;
	csi.polygonOffset = false;
	csi.cloneShader = nullptr;
	csi.backShader = nullptr;
	csi.remapShader = nullptr;

	if ( g_mergedShaders.insert( &csi ).second ) {
		sameText.emplace_back( rounded, &csi );
		Sys_FPrintf( SYS_VRB, "q3map_mergeDecal: %s = %s on %s\n", csi.shader.c_str(), d.si->shader.c_str(), pm.receiver->shader.c_str() );
	}
	return csi;
}
