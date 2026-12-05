/* -------------------------------------------------------------------------------

   Snowfall generator.

   A brush entity with the classname "snowfall_region" marks an area of the map. While the
   map is loaded, the entity is removed and remembered; once every world brush and patch is
   known, thin vertical "curtain" brushes are generated inside the region:

   - a vertical ray is traced down at every sample point along each curtain line;
   - the ray must first meet a sky brush (so the point is open to the sky), and the snow then
     ends on the first solid brush, liquid (water, slime, lava) or patch below it (the ground,
     a roof or a water surface);
   - samples are taken every step and refined by bisection where the column opens or closes and
     where the ground isn't straight between two samples, so roof edges, steps and slope changes
     are found to a 16th of a unit;
   - the brush bottom follows the ground: it is the lowest convex outline under the sampled ground,
     one bottom face per straight piece, so slopes and valleys are hugged exactly and the brush
     stays convex; at a ridge the bottom cuts under the crest, by up to tolerance, and then the
     curtain is split at the crest;
   - the bottom never comes out of the bottom of the brushes it lands on: where it would, e.g. a
     thin roof next to lower ground, the curtain is cut at the edge and continues in a new brush;
     patches have no thickness, so the space under them is not checked; liquids are see-through,
     so over them the bottom stays exactly on the surface;
   - curtains end a margin away from roofs, walls and height jumps larger than tolerance;
   - each continuous stretch becomes one nodraw brush with a single snowfall face.

   Curtains are translucent, so they are detail brushes and do not affect vis. The part of a
   curtain that ends up inside solid geometry is clipped away by the normal BSP process.

   Keys on the entity:

     shader      snowfall shader name, with the "textures/" prefix  (textures/huwi_sfx/snowfall)
     spacing     distance between parallel curtains                 (256)
     angles      curtain directions in degrees, e.g. "0 90 45"      ("0 90")
     step        distance between trace samples along a curtain     (64)
     tolerance   highest step crossed, and deepest the bottom may cut under a crest (64)
     thickness   brush thickness                                    (8)
     margin      distance kept from a roof edge or a higher step    (8)
     minlength   shortest curtain worth making                      (32)
     minheight   shortest snow column worth making                  (64)
     skyless     1: don't require a sky brush above, snow starts at the region top
     patches     0: ignore patches when tracing                     (1)
     texscale    texture size multiplier: 2 = twice as large, so one repeat covers
                 twice as many units, like the scale fields of the surface inspector  (2)
                 the texture is anchored to the world: curtains at the same angle and
                 texscale continue one pattern across brushes and regions
     jitter      1: give each curtain line a random texture offset, driven by seed    (0)
     seed        changes the random offsets                                           (0)

   ------------------------------------------------------------------------------- */

#include "q3map2.h"

#include <limits>


namespace {

struct SnowRegion
{
	MinMax bounds;
	std::string shader;
	float spacing, step, tolerance, thickness, margin, minLength, minHeight;
	std::vector<float> angles;
	bool needSky, usePatches;
	float texScale;
	bool jitter;
	unsigned seed;
};

std::vector<SnowRegion> g_regions;

float KeyFloat( const entity_t& e, const char *key, float def ){
	const char *value = e.valueForKey( key );
	return strEmpty( value )? def : static_cast<float>( atof( value ) );
}

struct Item
{
	float lo, hi;
	bool sky;
	bool surface; // a patch triangle: no thickness, nothing known about what is under it
	bool liquid;  // water, slime, lava: snow lands on its surface but it is see-through, so nothing may go under it
};

struct Column
{
	bool open;
	float top, bottom;
	float solidLo; // a brush may reach down to here and still be inside the solid it lands on
};

struct Triangle
{
	Vector3 a, b, c;
};

/* everything a vertical ray can hit, bucketed in a 2D grid */
struct TraceWorld
{
	struct BrushRef
	{
		const brush_t *brush;
		bool sky;
		bool liquid;
	};
	std::vector<BrushRef> brushes;
	std::vector<Triangle> triangles;

	Vector2 origin{ 0 };
	float cell = 128;
	int nx = 1, ny = 1;
	std::vector<std::vector<int>> cellBrushes, cellTriangles;

	void setupGrid( const MinMax& bounds ){
		origin = { bounds.mins[0], bounds.mins[1] };
		const float w = bounds.maxs[0] - bounds.mins[0], h = bounds.maxs[1] - bounds.mins[1];
		while ( ( w / cell + 2 ) * ( h / cell + 2 ) > 262144 ) {
			cell *= 2;
		}
		nx = static_cast<int>( w / cell ) + 1;
		ny = static_cast<int>( h / cell ) + 1;
		cellBrushes.assign( nx * ny, {} );
		cellTriangles.assign( nx * ny, {} );
	}

	template<typename F>
	void forCells( float minx, float miny, float maxx, float maxy, F&& f ){
		const int x0 = std::max( 0, static_cast<int>( std::floor( ( minx - origin[0] ) / cell ) ) );
		const int y0 = std::max( 0, static_cast<int>( std::floor( ( miny - origin[1] ) / cell ) ) );
		const int x1 = std::min( nx - 1, static_cast<int>( std::floor( ( maxx - origin[0] ) / cell ) ) );
		const int y1 = std::min( ny - 1, static_cast<int>( std::floor( ( maxy - origin[1] ) / cell ) ) );
		for ( int y = y0; y <= y1; ++y )
			for ( int x = x0; x <= x1; ++x )
				f( y * nx + x );
	}

	void addBrush( const brush_t& b, bool sky, bool liquid = false ){
		const int index = static_cast<int>( brushes.size() );
		brushes.push_back( { &b, sky, liquid } );
		forCells( b.minmax.mins[0], b.minmax.mins[1], b.minmax.maxs[0], b.minmax.maxs[1],
		          [&]( int cellIndex ){ cellBrushes[cellIndex].push_back( index ); } );
	}

	void addTriangle( const Vector3& a, const Vector3& b, const Vector3& c ){
		const int index = static_cast<int>( triangles.size() );
		triangles.push_back( { a, b, c } );
		forCells( std::min( { a[0], b[0], c[0] } ), std::min( { a[1], b[1], c[1] } ),
		          std::max( { a[0], b[0], c[0] } ), std::max( { a[1], b[1], c[1] } ),
		          [&]( int cellIndex ){ cellTriangles[cellIndex].push_back( index ); } );
	}
};

/* z interval of a brush along the vertical line through x, y */
bool BrushSpan( const brush_t& brush, double x, double y, float& lo, float& hi ){
	if ( x < brush.minmax.mins[0] || x > brush.minmax.maxs[0] || y < brush.minmax.mins[1] || y > brush.minmax.maxs[1] ) {
		return false;
	}
	double tin = -std::numeric_limits<double>::infinity(), tout = std::numeric_limits<double>::infinity();
	for ( const side_t& side : brush.sides )
	{
		const plane_t& p = mapplanes[side.planenum];
		const double dn = p.normal()[2];
		const double rhs = p.dist() - ( p.normal()[0] * x + p.normal()[1] * y );
		if ( std::fabs( dn ) < 1e-9 ) {
			if ( rhs < -1e-3 ) {
				return false;
			}
			continue;
		}
		const double t = rhs / dn;
		if ( dn > 0 ) {
			tout = std::min( tout, t );
		}
		else{
			tin = std::max( tin, t );
		}
	}
	if ( !( tin < tout ) || std::isinf( tin ) || std::isinf( tout ) ) {
		return false;
	}
	lo = static_cast<float>( tin );
	hi = static_cast<float>( tout );
	return true;
}

bool TriangleHeight( const Triangle& t, double x, double y, float& z ){
	const double d = ( t.b[1] - t.c[1] ) * ( t.a[0] - t.c[0] ) + ( t.c[0] - t.b[0] ) * ( t.a[1] - t.c[1] );
	if ( std::fabs( d ) < 1e-6 ) {
		return false;
	}
	const double l1 = ( ( t.b[1] - t.c[1] ) * ( x - t.c[0] ) + ( t.c[0] - t.b[0] ) * ( y - t.c[1] ) ) / d;
	const double l2 = ( ( t.c[1] - t.a[1] ) * ( x - t.c[0] ) + ( t.a[0] - t.c[0] ) * ( y - t.c[1] ) ) / d;
	const double l3 = 1 - l1 - l2;
	constexpr double eps = -1e-4;
	if ( l1 < eps || l2 < eps || l3 < eps ) {
		return false;
	}
	z = static_cast<float>( l1 * t.a[2] + l2 * t.b[2] + l3 * t.c[2] );
	return true;
}

/* what the snow does at one x, y: starts under the sky, lands on the topmost solid */
Column Trace( TraceWorld& world, const SnowRegion& r, double x, double y ){
	static std::vector<Item> items;
	items.clear();

	const int cx = static_cast<int>( std::floor( ( x - world.origin[0] ) / world.cell ) );
	const int cy = static_cast<int>( std::floor( ( y - world.origin[1] ) / world.cell ) );
	if ( cx >= 0 && cy >= 0 && cx < world.nx && cy < world.ny ) {
		const int cellIndex = cy * world.nx + cx;
		for ( const int index : world.cellBrushes[cellIndex] )
		{
			Item item;
			if ( BrushSpan( *world.brushes[index].brush, x, y, item.lo, item.hi ) ) {
				item.sky = world.brushes[index].sky;
				item.surface = false;
				item.liquid = world.brushes[index].liquid;
				items.push_back( item );
			}
		}
		for ( const int index : world.cellTriangles[cellIndex] )
		{
			Item item;
			if ( TriangleHeight( world.triangles[index], x, y, item.lo ) ) {
				item.hi = item.lo;
				item.sky = false;
				item.surface = true;
				item.liquid = false;
				items.push_back( item );
			}
		}
	}

	const float zmin = r.bounds.mins[2], zmax = r.bounds.maxs[2];
	Column column{ false, 0, 0, 0 };

	float skyLo = zmax;
	if ( r.needSky ) {
		const Item *highest = nullptr;
		for ( const Item& item : items )
			if ( !highest || item.hi > highest->hi ) {
				highest = &item;
			}
		if ( !highest || !highest->sky ) {
			return column; // roof, floor or nothing at all above this point
		}
		skyLo = highest->lo;
		for ( bool changed = true; changed; )
		{
			changed = false;
			for ( const Item& item : items )
				if ( item.sky && item.lo < skyLo - 1e-3f && item.hi >= skyLo - 1 ) {
					skyLo = item.lo;
					changed = true;
				}
		}
	}

	float ground = -std::numeric_limits<float>::infinity();
	for ( const Item& item : items )
		if ( !item.sky ) {
			ground = std::max( ground, item.hi );
		}
	if ( ground >= skyLo - 1 ) {
		return column; // solid reaches up into the sky layer / region top
	}

	column.top = std::min( skyLo, zmax );
	column.bottom = std::max( ground, zmin );
	column.open = column.top - column.bottom >= r.minHeight;

	/* the solid the snow lands on: the stack of brushes touching the ground point from below; landing on a patch
	   puts no limit, as before, since a patch has no thickness and what is under it is unknown; landing on a
	   liquid allows no depth at all, since the part of a curtain under its surface would stay visible */
	column.solidLo = -std::numeric_limits<float>::infinity();
	bool onBrush = false;
	float lo = ground;
	for ( const Item& item : items )
		if ( !item.sky && !item.surface && item.hi >= ground - 0.5f ) {
			if ( item.liquid ) {
				column.solidLo = ground;
				return column;
			}
			onBrush = true;
			lo = std::min( lo, item.lo );
		}
	if ( onBrush ) {
		for ( bool changed = true; changed; )
		{
			changed = false;
			for ( const Item& item : items )
				if ( !item.sky && !item.surface && !item.liquid && item.lo < lo && item.hi >= lo - 0.5f ) {
					lo = item.lo;
					changed = true;
				}
		}
		column.solidLo = lo;
	}
	return column;
}

float Random01( unsigned seed, unsigned a, unsigned b ){
	unsigned h = seed * 2654435761u ^ ( a + 0x9e3779b9u ) * 2246822519u ^ ( b + 0x7f4a7c15u ) * 3266489917u;
	h ^= h >> 15;
	h *= 2246822519u;
	h ^= h >> 13;
	return ( h & 0xffffff ) / 16777216.0f;
}

generatedSide_t MakeSide( double nx, double ny, double nz, double dist, shaderInfo_t& si ){
	generatedSide_t side;
	side.plane = Plane3( nx, ny, nz, dist );
	side.shaderInfo = &si;
	side.vecs[0] = Vector4( 0, 0, 0, 0 );
	side.vecs[1] = Vector4( 0, 0, 0, 0 );
	return side;
}

struct CurtainStats
{
	int curtains = 0, brushes = 0;
};

void MakeCurtains( TraceWorld& world, const SnowRegion& r, shaderInfo_t& snowShader, shaderInfo_t& nodraw,
                   int& brushNum, CurtainStats& stats ){
	for ( const float degrees : r.angles )
	{
		double dx = std::cos( degrees * 3.14159265358979 / 180 ), dy = std::sin( degrees * 3.14159265358979 / 180 );
		if ( std::fabs( dx ) < 1e-9 ) dx = 0;
		if ( std::fabs( dy ) < 1e-9 ) dy = 0;
		const double nx = -dy, ny = dx;

		double cmin = std::numeric_limits<double>::infinity(), cmax = -cmin;
		for ( int corner = 0; corner < 4; ++corner )
		{
			const double c = nx * r.bounds.mins[0] + ny * r.bounds.mins[1]
			               + ( corner & 1 ? nx * ( r.bounds.maxs[0] - r.bounds.mins[0] ) : 0 )
			               + ( corner & 2 ? ny * ( r.bounds.maxs[1] - r.bounds.mins[1] ) : 0 );
			cmin = std::min( cmin, c );
			cmax = std::max( cmax, c );
		}

		int lineIndex = 0;
		for ( double c = cmin + r.spacing * 0.5; c < cmax; c += r.spacing, ++lineIndex )
		{
			/* clip the line  n * c + d * t  to the region */
			double t0 = -std::numeric_limits<double>::infinity(), t1 = -t0;
			bool empty = false;
			for ( int axis = 0; axis < 2; ++axis )
			{
				const double pos = ( axis == 0? nx : ny ) * c, dir = axis == 0? dx : dy;
				const double lo = r.bounds.mins[axis], hi = r.bounds.maxs[axis];
				if ( std::fabs( dir ) < 1e-12 ) {
					empty |= pos < lo || pos > hi;
					continue;
				}
				double ta = ( lo - pos ) / dir, tb = ( hi - pos ) / dir;
				if ( ta > tb ) std::swap( ta, tb );
				t0 = std::max( t0, ta );
				t1 = std::min( t1, tb );
			}
			if ( empty || t1 - t0 < r.minLength ) {
				continue;
			}
			++stats.curtains;

			auto trace = [&]( double t ){ return Trace( world, r, nx * c + dx * t, ny * c + dy * t ); };

			/* the ground profile along the line: a sample every step, refined by bisection where the column opens or
			   closes and where the ground is not straight between two samples, down to a 16th of a unit; roof edges,
			   steps and kinks are found exactly, straight slopes stay coarse */
			struct Sample
			{
				double t;
				Column col;
			};
			constexpr double minInterval = 1.0 / 16;
			constexpr float straightEps = 1;
			std::vector<Sample> pts;
			auto refine = [&]( auto&& self, const Sample& a, const Sample& b ) -> void {
				if ( b.t - a.t <= minInterval || ( !a.col.open && !b.col.open ) ) {
					return;
				}
				const double mid = ( a.t + b.t ) * 0.5;
				const Sample m{ mid, trace( mid ) };
				bool split = a.col.open != b.col.open || m.col.open != a.col.open;
				if ( !split && m.col.open ) {
					split = std::fabs( m.col.bottom - ( a.col.bottom + b.col.bottom ) * 0.5f ) > straightEps;
				}
				if ( split ) {
					self( self, a, m );
					pts.push_back( m );
					self( self, m, b );
				}
			};
			{
				const int segments = std::max( 1, static_cast<int>( std::ceil( ( t1 - t0 ) / r.step ) ) );
				Sample prev{ t0, trace( t0 ) };
				pts.push_back( prev );
				for ( int k = 1; k <= segments; ++k )
				{
					const double t = t0 + ( t1 - t0 ) * k / segments;
					const Sample next{ t, trace( t ) };
					refine( refine, prev, next );
					pts.push_back( next );
					prev = next;
				}
			}

			/* a step: neighbours the bisection could not separate, at different heights */
			auto isStep = [&]( size_t i ){ // between i - 1 and i
				return pts[i].t - pts[i - 1].t <= minInterval * 1.01
				    && std::fabs( pts[i].col.bottom - pts[i - 1].col.bottom ) > straightEps;
			};

			/* the brush bottom is the lower convex hull of the ground points (t, bottom): it lies on the ground where
			   the ground is convex (slopes, valleys) and cuts under it at ridges, and its region above stays convex */
			auto turn = [&]( size_t o, size_t a, size_t b ){
				return ( pts[a].t - pts[o].t ) * ( pts[b].col.bottom - pts[o].col.bottom )
				     - ( pts[a].col.bottom - pts[o].col.bottom ) * ( pts[b].t - pts[o].t );
			};
			auto hullAt = [&]( const std::vector<size_t>& hull, double t ){
				size_t s = 1;
				while ( s + 1 < hull.size() && pts[hull[s]].t < t ) {
					++s;
				}
				const Sample& a = pts[hull[s - 1]];
				const Sample& b = pts[hull[s]];
				return a.col.bottom + ( b.col.bottom - a.col.bottom ) * ( t - a.t ) / ( b.t - a.t );
			};
			/* the bottom may sink into the ground by up to tolerance, and never out of the solid below */
			auto valid = [&]( const std::vector<size_t>& hull, size_t from, size_t to ){
				for ( size_t q = from; q <= to; ++q )
				{
					const double h = hullAt( hull, pts[q].t );
					if ( pts[q].col.bottom - h > r.tolerance || h < pts[q].col.solidLo - 0.01 ) {
						return false;
					}
				}
				return true;
			};

			const float jitterS = r.jitter? Random01( r.seed, lineIndex, static_cast<unsigned>( degrees * 16 ) ) * snowShader.shaderWidth : 0;
			const float jitterT = r.jitter? Random01( r.seed + 1, lineIndex, static_cast<unsigned>( degrees * 16 ) ) * snowShader.shaderHeight : 0;

			bool splitStart = false; // the brush starts where the previous one was split: no margin
			for ( size_t i = 0; i < pts.size(); )
			{
				if ( !pts[i].col.open ) {
					++i;
					splitStart = false;
					continue;
				}
				const size_t first = i;
				const bool edgeStart = first > 0 && !splitStart;
				splitStart = false;

				std::vector<size_t> hull{ first };
				size_t last = first, next = pts.size();
				bool edgeEnd = false;
				for ( size_t j = first + 1; j < pts.size(); ++j )
				{
					/* closed column or a cliff: the brush ends, a margin away from it */
					if ( !pts[j].col.open || ( isStep( j ) && std::fabs( pts[j].col.bottom - pts[j - 1].col.bottom ) > r.tolerance ) ) {
						edgeEnd = true;
						next = j;
						break;
					}
					std::vector<size_t> grown = hull;
					while ( grown.size() >= 2 && turn( grown[grown.size() - 2], grown.back(), j ) <= 0 ) {
						grown.pop_back();
					}
					grown.push_back( j );
					if ( !valid( grown, grown[grown.size() - 2], j ) ) {
						/* split: across a step between its two points (a thin roof edge), else at the crest, the point
						   the bottom sinks deepest under, or at the last point; both brushes share a crest or last point */
						size_t crest = last;
						double deepest = straightEps;
						for ( size_t q = first + 1; q < last; ++q )
						{
							const double depth = pts[q].col.bottom - hullAt( hull, pts[q].t );
							if ( depth > deepest ) {
								deepest = depth;
								crest = q;
							}
						}
						if ( isStep( j ) ) {
							next = j;
						}
						else if ( last > first && isStep( last ) ) {
							next = last--;
						}
						else{
							next = last = crest;
						}
						splitStart = true;
						break;
					}
					hull = std::move( grown );
					last = j;
				}
				i = next;

				const double startT = pts[first].t + ( edgeStart? r.margin : 0 );
				const double endT = pts[last].t - ( edgeEnd? r.margin : 0 );
				if ( endT - startT < std::max( r.minLength, 1.0f ) ) {
					continue;
				}

				/* the final hull, with corners dropped while the bottom stays within straightEps of the ground */
				hull.clear();
				for ( size_t q = first; q <= last; ++q )
				{
					while ( hull.size() >= 2 && turn( hull[hull.size() - 2], hull.back(), q ) <= 0 ) {
						hull.pop_back();
					}
					hull.push_back( q );
				}
				for ( size_t v = 1; v + 1 < hull.size(); )
				{
					const Sample& a = pts[hull[v - 1]];
					const Sample& b = pts[hull[v + 1]];
					double gap = 0;
					for ( size_t q = hull[v - 1] + 1; q < hull[v + 1]; ++q )
					{
						const double chord = a.col.bottom + ( b.col.bottom - a.col.bottom ) * ( pts[q].t - a.t ) / ( b.t - a.t );
						gap = std::max( gap, chord - pts[q].col.bottom );
					}
					if ( gap <= straightEps ) {
						hull.erase( hull.begin() + v );
					}
					else{
						++v;
					}
				}

				float top = pts[first].col.top, zlo = std::numeric_limits<float>::infinity();
				for ( size_t q = first; q <= last; ++q )
				{
					top = std::max( top, pts[q].col.top );
				}

				/* nodraw brush, one snowfall face on the +n side */
				const double half = r.thickness * 0.5;
				std::vector<generatedSide_t> sides;
				sides.push_back( MakeSide( nx, ny, 0, c + half, snowShader ) );
				/* projected straight onto the face and anchored to the world, not to the brush: s is the distance along
				   the curtain direction from the world origin, t runs down from z = 0, both in texels (a vec is texels per
				   unit, so scaling the texture up divides it); every curtain at the same angle and texscale, in any region,
				   continues the same pattern, so brushes meeting end to end have no seam; jitter offsets whole lines */
				sides.back().vecs[0] = Vector4( dx / r.texScale, dy / r.texScale, 0, jitterS );
				sides.back().vecs[1] = Vector4( 0, 0, -1 / r.texScale, jitterT );
				sides.push_back( MakeSide( -nx, -ny, 0, -( c - half ), nodraw ) );
				sides.push_back( MakeSide( -dx, -dy, 0, -startT, nodraw ) );
				sides.push_back( MakeSide( dx, dy, 0, endT, nodraw ) );
				sides.push_back( MakeSide( 0, 0, 1, top, nodraw ) );
				/* one bottom face per hull segment under the brush, facing down and out along the slope */
				for ( size_t v = 0; v + 1 < hull.size(); ++v )
				{
					const Sample& a = pts[hull[v]];
					const Sample& b = pts[hull[v + 1]];
					if ( b.t <= startT + 1e-3 || a.t >= endT - 1e-3 ) {
						continue;
					}
					const double dt = b.t - a.t, dz = b.col.bottom - a.col.bottom, len = std::sqrt( dt * dt + dz * dz );
					sides.push_back( MakeSide( dx * dz / len, dy * dz / len, -dt / len, ( dz * a.t - dt * a.col.bottom ) / len, nodraw ) );
					zlo = std::min( { zlo, a.col.bottom, b.col.bottom } );
				}
				Sys_FPrintf( SYS_VRB, "snowfall %6.1f %6.1f -> %6.1f %6.1f  z %6.1f to %6.1f, %zu bottom faces\n",
				             nx * c + dx * startT, ny * c + dy * startT, nx * c + dx * endT, ny * c + dy * endT, zlo, top,
				             sides.size() - 5 );
				AddGeneratedBrush( entities[0], sides, brushNum++ );
				++stats.brushes;
			}
		}
	}
}

} // namespace


/*
   SnowfallAddRegion()
   remembers a snowfall_region entity; the caller discards the entity
 */

void SnowfallAddRegion( const entity_t& e ){
	SnowRegion r;
	bool any = false;
	for ( const brush_t& b : e.brushes )
	{
		r.bounds.extend( b.minmax );
		any = true;
	}
	if ( !any ) {
		Sys_Warning( "snowfall_region entity %i has no brushes, ignored\n", e.mapEntityNum );
		return;
	}

	const char *shader = e.valueForKey( "shader" );
	r.shader = strEmpty( shader )? "textures/huwi_sfx/snowfall" : shader;
	r.spacing = std::max( 16.0f, KeyFloat( e, "spacing", 256 ) );
	r.step = std::max( 8.0f, KeyFloat( e, "step", 64 ) );
	r.tolerance = KeyFloat( e, "tolerance", 64 );
	r.thickness = std::max( 1.0f, KeyFloat( e, "thickness", 8 ) );
	r.margin = KeyFloat( e, "margin", 8 );
	r.minLength = KeyFloat( e, "minlength", 32 );
	r.minHeight = KeyFloat( e, "minheight", 64 );
	r.needSky = KeyFloat( e, "skyless", 0 ) == 0;
	r.usePatches = KeyFloat( e, "patches", 1 ) != 0;
	r.texScale = std::max( 0.01f, KeyFloat( e, "texscale", 2 ) );
	r.jitter = KeyFloat( e, "jitter", 0 ) != 0;
	r.seed = static_cast<unsigned>( KeyFloat( e, "seed", 0 ) );

	const char *angles = e.valueForKey( "angles" );
	for ( const char *p = strEmpty( angles )? "0 90" : angles; *p; )
	{
		char *end;
		const float angle = strtof( p, &end );
		if ( end == p ) {
			++p;
			continue;
		}
		r.angles.push_back( angle );
		p = end;
	}
	g_regions.push_back( std::move( r ) );
}


/*
   SnowfallGenerate()
   traces every region and adds the curtain brushes to the world
 */

void SnowfallGenerate(){
	if ( g_regions.empty() ) {
		return;
	}
	if ( noSnowfall ) {
		Sys_Printf( "Snowfall generation disabled, %zu region(s) skipped\n", g_regions.size() );
		g_regions.clear();
		return;
	}
	Sys_Printf( "--- Snowfall ---\n" );

	MinMax all;
	bool usePatches = false;
	for ( const SnowRegion& r : g_regions )
	{
		all.extend( r.bounds );
		usePatches |= r.usePatches;
	}

	/* sort what a falling flake can meet */
	TraceWorld world;
	world.setupGrid( all );
	int numSky = 0, numSolid = 0, numLiquid = 0, numPatches = 0;
	for ( const brush_t& b : entities[0].brushes )
	{
		if ( b.compileFlags & C_SKY ) {
			world.addBrush( b, true );
			++numSky;
		}
		else if ( b.compileFlags & C_LIQUID ) {
			world.addBrush( b, false, true );
			++numLiquid;
		}
		else if ( ( b.compileFlags & C_SOLID ) && !( b.compileFlags & C_ALPHASHADOW ) ) {
			world.addBrush( b, false );
			++numSolid;
		}
	}
	if ( usePatches ) {
		for ( const parseMesh_t& p : entities[0].patches )
		{
			const int flags = p.shaderInfo->compileFlags;
			if ( !( flags & C_SOLID ) || ( flags & ( C_SKY | C_ALPHASHADOW ) ) ) {
				continue;
			}
			const mesh_t mesh = TessellatedMesh( p.mesh, 3 );
			for ( int y = 0; y + 1 < mesh.height; ++y )
				for ( int x = 0; x + 1 < mesh.width; ++x )
				{
					const Vector3& a = mesh[y][x].xyz;
					const Vector3& b = mesh[y][x + 1].xyz;
					const Vector3& c = mesh[y + 1][x + 1].xyz;
					const Vector3& d = mesh[y + 1][x].xyz;
					world.addTriangle( a, b, c );
					world.addTriangle( a, c, d );
				}
			++numPatches;
		}
	}
	Sys_Printf( "%9d sky brushes, %d solid brushes, %d liquid brushes, %d patches traced\n", numSky, numSolid, numLiquid, numPatches );

	int brushNum = 1000000;
	CurtainStats stats;
	for ( const SnowRegion& r : g_regions )
	{
		shaderInfo_t& snowShader = ShaderInfoForShader( r.shader.c_str() );
		shaderInfo_t& nodraw = ShaderInfoForShader( "textures/common/nodraw" );
		const int before = stats.brushes;
		MakeCurtains( world, r, snowShader, nodraw, brushNum, stats );
		Sys_Printf( "%9d snowfall brushes in region %.0f %.0f %.0f to %.0f %.0f %.0f\n", stats.brushes - before,
		            r.bounds.mins[0], r.bounds.mins[1], r.bounds.mins[2], r.bounds.maxs[0], r.bounds.maxs[1], r.bounds.maxs[2] );
	}
	Sys_Printf( "%9d curtain lines, %d snowfall brushes added\n", stats.curtains, stats.brushes );

	g_regions.clear();
}
