// Scene / brush helpers shared by the Voronoi fracture plugins.
#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#include "generic/callback.h"
#include "ibrush.h"
#include "ieclass.h"
#include "ientity.h"
#include "iscenegraph.h"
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

/// Texture used for the faces the fracture creates unless the dialog says otherwise.
static const char* const DEFAULT_CUT_TEXTURE = "textures/common/caulk";

/// Where the chunks go: the parent of the original brush, or a new func_group when \p group is set.
/// A brush that already belongs to an entity other than worldspawn keeps its chunks there, since groups can't nest.
/// Must be called inside the undoable command. Returns the path of the node to insert into.
inline scene::Path chunkParent( const scene::Path& original, bool group, std::string& note ){
	scene::Path parent( original );
	parent.pop();
	if ( !group )
		return parent;

	Entity* entity = Node_getEntity( parent.top() );
	if ( entity != nullptr && !string_equal( entity->getClassName(), "worldspawn" ) ) {
		if ( !note.empty() )
			note += " ";
		note += std::string( "The brush already belongs to a " ) + entity->getClassName() + ", so no func_group was made.";
		return parent;
	}

	EntityClass* eclass = GlobalEntityClassManager().findOrInsert( "func_group", true );
	NodeSmartReference groupNode( GlobalEntityCreator().createEntity( eclass ) );
	Node_getTraversable( GlobalSceneGraph().root() )->insert( groupNode );
	scene::Path path( makeReference( GlobalSceneGraph().root() ) );
	path.push( makeReference( groupNode.get() ) );
	return path;
}

/// Selects the chunk nodes, which were inserted into the node at the top of \p parent.
inline void selectChunks( const scene::Path& parent, const std::vector<scene::Node*>& chunks ){
	scene::Path chunkPath( parent );
	for ( scene::Node* chunk : chunks ) {
		chunkPath.push( makeReference( *chunk ) );
		selectPath( chunkPath, true );
		chunkPath.pop();
	}
}

} // namespace voronoi_common
