// Scene / brush helpers shared by the Voronoi fracture plugins.
#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#include "generic/callback.h"
#include "ibrush.h"
#include "qerplugin.h"
#include "scenelib.h"
#include "string/string.h"

#include "fracture.h"

namespace voronoi_common
{

static const unsigned int BRUSH_DETAIL_MASK = 1u << 27;

struct SourceFace
{
	fracture::Plane plane;
	std::string shader;
	texdef_t texdef;
	int contents = 0;
};

inline fracture::Vec3 toVec( const DoubleVector3& v ){
	return fracture::Vec3( v[0], v[1], v[2] );
}

inline std::vector<SourceFace> readFaces( scene::Node& brush ){
	std::vector<SourceFace> faces;
	auto collect = [&]( const _QERFaceData& data ) mutable {
		SourceFace face;
		face.plane = fracture::planeFromPoints( toVec( data.m_p0 ), toVec( data.m_p1 ), toVec( data.m_p2 ) );
		face.shader = data.m_shader;
		face.texdef = data.m_texdef;
		face.contents = data.contents;
		faces.push_back( face );
	};
	GlobalBrushCreator().Brush_forEachFace( brush, makeCallback( collect ) );
	return faces;
}

inline void setPoint( DoubleVector3& out, const fracture::Vec3& in ){
	out[0] = in[0];
	out[1] = in[1];
	out[2] = in[2];
}

inline bool addFace( scene::Node& brush, const fracture::CellFace& face, const std::string& shader,
                     const texdef_t& texdef, int contents ){
	fracture::Vec3 p0, p1, p2;
	if ( !fracture::polygonPlanePoints( face.poly, p0, p1, p2 ) )
		return false;
	_QERFaceData data;
	setPoint( data.m_p0, p0 );
	setPoint( data.m_p1, p1 );
	setPoint( data.m_p2, p2 );
	data.m_shader = shader.c_str();
	data.m_texdef = texdef;
	data.contents = contents;
	return GlobalBrushCreator().Brush_addFace( brush, data );
}

inline float defaultTexdefScale(){
	const char* value = GlobalRadiant().getGameDescriptionKeyValue( "default_scale" );
	const float scale = string_empty( value ) ? 0.f : float( std::atof( value ) );
	return scale != 0.f ? scale : 0.5f;
}

/// Checks the current brush format can be written through the plugin interface. \p note gets a warning to show the user.
inline bool checkBrushFormat( std::string& note, std::string& error ){
	switch ( GlobalBrushCreator().getFormat() )
	{
	case eBrushTypeQuake:
	case eBrushTypeQuake2:
	case eBrushTypeQuake3:
		return true;
	case eBrushTypeQuake2BP:
	case eBrushTypeQuake3BP:
		// The plugin interface exchanges plain texdefs only, so brush primitive mappings can't be carried over.
		note = "Brush primitives: the original texture alignment can't be preserved.";
		return true;
	default:
		error = "This brush format is not supported (Valve 220, Doom 3 and Quake 4 brushes).";
		return false;
	}
}

/// Selects the chunk nodes, which were inserted next to \p original (same parent).
inline void selectChunks( const scene::Path& original, const std::vector<scene::Node*>& chunks ){
	scene::Path chunkPath( original );
	chunkPath.pop();
	for ( scene::Node* chunk : chunks ) {
		chunkPath.push( makeReference( *chunk ) );
		selectPath( chunkPath, true );
		chunkPath.pop();
	}
}

} // namespace voronoi_common
