// Scene / brush helpers shared by the Voronoi fracture plugins.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "generic/callback.h"
#include "ibrush.h"
#include "ieclass.h"
#include "ientity.h"
#include "iscenegraph.h"
#include "iselection.h"
#include "iundo.h"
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

/// The selected brush, if the selection is exactly one brush.
inline bool selectedBrush( scene::Path& path, const char*& error ){
	if ( GlobalSelectionSystem().countSelected() != 1 ) {
		error = "Select exactly one convex brush first.";
		return false;
	}
	path = GlobalSelectionSystem().ultimateSelected().path();
	if ( !Node_isBrush( path.top() ) ) {
		error = "The selection is not a brush.\nSelect a single convex brush.";
		return false;
	}
	if ( path.size() < 2 || Node_getTraversable( path.parent() ) == nullptr ) {
		error = "The selected brush has no parent to put the chunks into.";
		return false;
	}
	return true;
}

inline int thinnestAxis( const AABB& bounds ){
	int axis = 0;
	for ( int i = 1; i < 3; ++i )
		if ( bounds.extents[i] < bounds.extents[axis] )
			axis = i;
	return axis;
}

struct ChunkOptions
{
	bool group = true;       ///< put the chunks into a new func_group
	bool detail = false;     ///< mark the chunks as detail
	bool selectAfter = true;
};

struct ChunkSummary
{
	int chunks = 0;
	int faces = 0;
	std::string note;
};

/// Picks the shader for the faces of a cell that the fracture created.
using CutShaderFn = std::function<std::string( const fracture::Cell& )>;

/// Replaces the brush at \p path with one brush per cell, as a single undo step. Faces that came from the original
/// brush keep its shader, texdef and contents; new faces get \p cutShader.
inline void replaceWithChunks( const char* undoName, const scene::Path& path, const std::vector<SourceFace>& source,
                               const fracture::Result& result, const ChunkOptions& options,
                               const CutShaderFn& cutShader, ChunkSummary& summary ){
	bool sourceIsDetail = false;
	for ( const SourceFace& face : source )
		sourceIsDetail |= ( face.contents & BRUSH_DETAIL_MASK ) != 0;
	const int detail = ( sourceIsDetail || options.detail ) ? int( BRUSH_DETAIL_MASK ) : 0;

	UndoableCommand undo( undoName );

	texdef_t cutTexdef;
	cutTexdef.scale[0] = cutTexdef.scale[1] = defaultTexdefScale();

	const scene::Path parentPath = chunkParent( path, options.group, summary.note );
	scene::Node& parent = parentPath.top();
	std::vector<scene::Node*> chunks;
	for ( const fracture::Cell& cell : result.cells ) {
		NodeSmartReference brush( GlobalBrushCreator().createBrush() );
		const std::string shader = cutShader( cell );
		for ( const fracture::CellFace& face : cell.faces ) {
			bool added;
			if ( face.source >= 0 ) {
				const SourceFace& original = source[face.source];
				added = addFace( brush, face, original.shader, original.texdef, original.contents | detail );
			}
			else
				added = addFace( brush, face, shader, cutTexdef, detail );
			if ( added )
				++summary.faces;
			else
				globalErrorStream() << "SplitBrush: skipped a degenerate face\n";
		}
		Node_getTraversable( parent )->insert( brush );
		chunks.push_back( &brush.get() );
		++summary.chunks;
	}

	GlobalSelectionSystem().setSelectedAll( false );
	Path_deleteTop( path );
	if ( options.selectAfter )
		selectChunks( parentPath, chunks );
	SceneChangeNotify();
}

/// The most common shader on the brush, ties going to the first one.
inline std::string mostCommonShader( const std::vector<SourceFace>& faces ){
	std::vector<std::pair<std::string, int>> counts;
	for ( const SourceFace& face : faces ) {
		auto it = std::find_if( counts.begin(), counts.end(), [&]( const auto& c ){ return c.first == face.shader; } );
		if ( it == counts.end() )
			counts.push_back( { face.shader, 1 } );
		else
			++it->second;
	}
	std::string best;
	int bestCount = 0;
	for ( const auto& c : counts )
		if ( c.second > bestCount ) {
			bestCount = c.second;
			best = c.first;
		}
	return best;
}

} // namespace voronoi_common
