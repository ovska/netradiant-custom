// Plugins > Split Brush: 2D Fracture, 3D Fracture, 2D Subdivide.
#include "split_brush.h"

#include "debugging/debugging.h"
#include "iplugin.h"
#include "string/string.h"
#include "modulesystem/singletonmodule.h"
#include "typesystem.h"

#include "ibrush.h"
#include "ieclass.h"
#include "ientity.h"
#include "iscenegraph.h"
#include "iselection.h"
#include "iundo.h"
#include "qerplugin.h"
#include "modulesystem/moduleregistry.h"

namespace split_brush
{

QWidget* main_window;

const char* init( void* hApp, void* pMainWidget ){
	main_window = static_cast<QWidget*>( pMainWidget );
	return "";
}

const char* getName(){
	return "Split Brush";
}

const char* getCommandList(){
	return "2D Fracture;3D Fracture;2D Subdivide;-;About";
}

const char* getCommandTitleList(){
	return "";
}

void dispatch( const char* command, float* vMin, float* vMax, bool bSingleBrush ){
	if ( string_equal( command, "2D Fracture" ) )
		showFracture2D();
	else if ( string_equal( command, "3D Fracture" ) )
		showFracture3D();
	else if ( string_equal( command, "2D Subdivide" ) )
		showSubdivide2D();
	else if ( string_equal( command, "About" ) )
		GlobalRadiant().m_pfnMessageBox( main_window,
			"Split Brush\n\n"
			"2D Fracture: Voronoi chunks in the plane of a wall, with optional crater / bulge on the front face.\n"
			"3D Fracture: Voronoi shards through the whole volume, optionally around an entity's origin.\n"
			"2D Subdivide: an even grid of cells across a wall.\n\n"
			"All of them work on one convex brush and can leave a gap between the pieces.",
			"About Split Brush", EMessageBoxType::Info, 0 );
}

} // namespace split_brush

class SplitBrushDependencies :
	public GlobalRadiantModuleRef,
	public GlobalUndoModuleRef,
	public GlobalSceneGraphModuleRef,
	public GlobalSelectionModuleRef,
	public GlobalEntityModuleRef,
	public GlobalEntityClassManagerModuleRef,
	public GlobalBrushModuleRef
{
public:
	SplitBrushDependencies() :
		GlobalEntityModuleRef( GlobalRadiant().getRequiredGameDescriptionKeyValue( "entities" ) ),
		GlobalEntityClassManagerModuleRef( GlobalRadiant().getRequiredGameDescriptionKeyValue( "entityclass" ) ),
		GlobalBrushModuleRef( GlobalRadiant().getRequiredGameDescriptionKeyValue( "brushtypes" ) ){
	}
};

class SplitBrushModule : public TypeSystemRef
{
	_QERPluginTable m_plugin;
public:
	typedef _QERPluginTable Type;
	STRING_CONSTANT( Name, "SplitBrush" );

	SplitBrushModule(){
		m_plugin.m_pfnQERPlug_Init                = &split_brush::init;
		m_plugin.m_pfnQERPlug_GetName             = &split_brush::getName;
		m_plugin.m_pfnQERPlug_GetCommandList      = &split_brush::getCommandList;
		m_plugin.m_pfnQERPlug_GetCommandTitleList = &split_brush::getCommandTitleList;
		m_plugin.m_pfnQERPlug_Dispatch            = &split_brush::dispatch;
	}

	_QERPluginTable* getTable(){
		return &m_plugin;
	}
};

typedef SingletonModule<SplitBrushModule, SplitBrushDependencies> SingletonSplitBrushModule;
SingletonSplitBrushModule g_SplitBrushModule;

extern "C" void RADIANT_DLLEXPORT Radiant_RegisterModules( ModuleServer& server ){
	initialiseModule( server );
	g_SplitBrushModule.selfRegister();
}
