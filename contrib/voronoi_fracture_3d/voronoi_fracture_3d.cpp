#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "debugging/debugging.h"
#include "iplugin.h"
#include "string/string.h"
#include "modulesystem/singletonmodule.h"
#include "typesystem.h"

#include <QWidget>
#include <QDialog>
#include <QEventLoop>
#include <QTimer>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QCheckBox>
#include <QLineEdit>
#include <QPushButton>
#include "gtkutil/spinbox.h"
#include "gtkutil/combobox.h"

#include "scenelib.h"

#include "ibrush.h"
#include "ientity.h"
#include "iscenegraph.h"
#include "iundo.h"
#include "iselection.h"
#include "qerplugin.h"
#include "modulesystem/moduleregistry.h"

#include "../voronoi_fracture/fracture.h"
#include "../voronoi_fracture/plugin_common.h"

namespace voronoi_fracture_3d
{

using namespace voronoi_common;

QWidget* main_window;

const char* init( void* hApp, void* pMainWidget ){
	main_window = static_cast<QWidget*>( pMainWidget );
	return "";
}

const char* getName(){
	return "Voronoi Fracture 3D";
}

const char* getCommandList(){
	return "Fracture Selected Brush;-;About";
}

const char* getCommandTitleList(){
	return "";
}

// Everything the dialog edits. Static so the values survive closing and reopening the dialog.
struct Settings
{
	int distributionIndex = 0;   // 0 = dense around the origin, 1 = uniform
	int count = 30;
	int randomSeed = 1;
	double centerOffset[3] = { 0, 0, 0 };   // only used when no entity is selected
	double spacingCenter = 1.0;
	double spacingEdge = 3.0;
	double radius = 0;
	int lloyd = 1;
	double gap = 0;
	std::string texture = DEFAULT_CUT_TEXTURE;   // empty = most common texture of the brush
	bool group = true;
	bool detail = false;
	bool selectAfter = true;
};

static Settings g_settings;

static void message( const char* text, const char* title, EMessageBoxType type ){
	GlobalRadiant().m_pfnMessageBox( main_window, text, title, type, 0 );
}

// What is selected: one brush, and optionally one entity whose origin becomes the fracture origin.
struct Target
{
	scene::Instance* brush = nullptr;
	bool hasEntity = false;
	std::string entityClass;
	fracture::Vec3 entityOrigin;
	bool hasFace = false;
	fracture::Vec3 faceCenter;
};

static bool parseOrigin( const char* value, fracture::Vec3& out ){
	double x, y, z;
	if ( value == nullptr || std::sscanf( value, "%lf %lf %lf", &x, &y, &z ) != 3 )
		return false;
	out = fracture::Vec3( x, y, z );
	return true;
}

// Mean of the distinct vertices of the selected faces, in world space.
static bool selectedFaceCenter( scene::Instance& brush, fracture::Vec3& out ){
	if ( GlobalSelectionSystem().Mode() != SelectionSystem::eComponent
	     || GlobalSelectionSystem().ComponentMode() != SelectionSystem::eFace
	     || GlobalSelectionSystem().countSelectedComponents() == 0 )
		return false;
	ComponentEditable* editable = Instance_getComponentEditable( brush );
	if ( editable == nullptr )
		return false;
	std::vector<fracture::Vec3> points;
	const Matrix4 localToWorld = brush.localToWorld();
	auto gather = [&]( const DoubleVector3& local ) mutable {
		const Vector3 world = matrix4_transformed_point( localToWorld, Vector3( local ) );
		const fracture::Vec3 p( world[0], world[1], world[2] );
		for ( const fracture::Vec3& q : points )
			if ( std::fabs( p[0] - q[0] ) + std::fabs( p[1] - q[1] ) + std::fabs( p[2] - q[2] ) < 0.05 )
				return;
		points.push_back( p );
	};
	editable->gatherSelectedComponents( makeCallback( gather ) );
	if ( points.empty() )
		return false;
	fracture::Vec3 sum;
	for ( const fracture::Vec3& p : points )
		sum = sum + p;
	out = sum * ( 1.0 / points.size() );
	return true;
}

static bool gatherTarget( Target& target, std::string& error ){
	struct Collector : public SelectionSystem::Visitor {
		mutable std::vector<scene::Instance*> instances;
		void visit( scene::Instance& instance ) const override {
			instances.push_back( &instance );
		}
	} collector;
	GlobalSelectionSystem().foreachSelected( collector );

	int brushes = 0, entities = 0, others = 0;
	for ( scene::Instance* instance : collector.instances ) {
		scene::Node& node = instance->path().top();
		if ( Node_isBrush( node ) ) {
			++brushes;
			target.brush = instance;
		}
		else if ( Entity* entity = Node_getEntity( node ) ) {
			++entities;
			target.hasEntity = true;
			target.entityClass = entity->getClassName();
			if ( !parseOrigin( entity->getKeyValue( "origin" ), target.entityOrigin ) ) {
				error = "The selected entity (" + target.entityClass + ") has no \"origin\" key.\n"
				        "Select a point entity, or deselect it to fracture around the brush / face centre.";
				return false;
			}
		}
		else
			++others;
	}
	if ( brushes != 1 ) {
		error = "Select exactly one convex brush, and optionally one point entity whose origin is the fracture origin.";
		return false;
	}
	if ( entities > 1 ) {
		error = "More than one entity is selected. Select at most one, its origin is used as the fracture origin.";
		return false;
	}
	if ( others > 0 ) {
		error = "Only one brush and optionally one entity may be selected.";
		return false;
	}
	const scene::Path& path = target.brush->path();
	if ( path.size() < 2 || Node_getTraversable( path.parent() ) == nullptr ) {
		error = "The selected brush has no parent to put the chunks into.";
		return false;
	}
	target.hasFace = selectedFaceCenter( *target.brush, target.faceCenter );
	return true;
}

static std::string mostCommonShader( const std::vector<SourceFace>& faces ){
	std::map<std::string, int> counts;
	std::string best;
	int bestCount = 0;
	for ( const SourceFace& face : faces ) {
		const int n = ++counts[face.shader];
		if ( n > bestCount ) {
			bestCount = n;
			best = face.shader;
		}
	}
	return best;
}

struct FractureSummary
{
	int chunks = 0;
	int faces = 0;
	int empty = 0;
	std::string note;
};

// Replaces the selected brush with its Voronoi shards in one undo step. Returns false and sets \p error on failure.
static bool fractureSelection( const Settings& s, FractureSummary& summary, std::string& error ){
	Target target;
	if ( !gatherTarget( target, error ) )
		return false;
	if ( !checkBrushFormat( summary.note, error ) )
		return false;

	scene::Path path( target.brush->path() );
	const std::vector<SourceFace> source = readFaces( path.top() );
	if ( source.size() < 4 ) {
		error = "The selected brush has fewer than four faces.";
		return false;
	}
	bool sourceIsDetail = false;
	std::vector<fracture::Plane> planes;
	for ( const SourceFace& face : source ) {
		planes.push_back( face.plane );
		sourceIsDetail |= ( face.contents & BRUSH_DETAIL_MASK ) != 0;
	}

	// Origin: the entity's origin as is, otherwise the selected face's centre, otherwise the brush centre, plus the offset.
	fracture::Vec3 origin;
	if ( target.hasEntity )
		origin = target.entityOrigin;
	else {
		if ( target.hasFace )
			origin = target.faceCenter;
		else {
			const AABB& b = target.brush->worldAABB();
			origin = fracture::Vec3( b.origin[0], b.origin[1], b.origin[2] );
		}
		for ( int i = 0; i < 3; ++i )
			origin[i] += s.centerOffset[i];
	}

	fracture::Params3D params;
	params.count = s.count;
	params.distribution = s.distributionIndex == 0 ? fracture::Distribution::OriginWeighted : fracture::Distribution::Uniform;
	params.origin = origin;
	params.spacingCenter = s.spacingCenter;
	params.spacingEdge = s.spacingEdge;
	params.radius = s.radius;
	params.lloyd = s.lloyd;
	params.randomSeed = uint32_t( s.randomSeed );
	params.gap = s.gap;

	fracture::Result result;
	const char* fractureError = nullptr;
	if ( !fracture::fractureBrush3D( planes, params, result, fractureError ) ) {
		error = fractureError != nullptr ? fractureError : "Fracturing failed.";
		return false;
	}
	summary.empty = result.skippedEmpty;

	UndoableCommand undo( "voronoiFracture3D.fracture" );

	texdef_t cutTexdef;
	cutTexdef.scale[0] = cutTexdef.scale[1] = defaultTexdefScale();
	const std::string cutShader = s.texture.empty() ? mostCommonShader( source ) : s.texture;
	const int detail = ( sourceIsDetail || s.detail ) ? int( BRUSH_DETAIL_MASK ) : 0;

	const scene::Path parentPath = chunkParent( path, s.group, summary.note );
	scene::Node& parent = parentPath.top();
	std::vector<scene::Node*> chunks;
	for ( const fracture::Cell& cell : result.cells ) {
		NodeSmartReference brush( GlobalBrushCreator().createBrush() );
		for ( const fracture::CellFace& face : cell.faces ) {
			bool added;
			if ( face.source >= 0 ) {
				const SourceFace& original = source[face.source];
				added = addFace( brush, face, original.shader, original.texdef, original.contents | detail );
			}
			else
				added = addFace( brush, face, cutShader, cutTexdef, detail );
			if ( added )
				++summary.faces;
			else
				globalErrorStream() << "VoronoiFracture3D: skipped a degenerate face\n";
		}
		Node_getTraversable( parent )->insert( brush );
		chunks.push_back( &brush.get() );
		++summary.chunks;
	}

	GlobalSelectionSystem().setSelectedAll( false );
	Path_deleteTop( path );
	if ( s.selectAfter )
		selectChunks( parentPath, chunks );
	SceneChangeNotify();

	globalOutputStream() << "VoronoiFracture3D: " << summary.chunks << " chunks, " << summary.faces << " faces"
	                     << " (origin " << origin[0] << " " << origin[1] << " " << origin[2]
	                     << ( target.hasEntity ? " from entity " : target.hasFace ? " from selected face" : " from brush centre" )
	                     << ( target.hasEntity ? target.entityClass.c_str() : "" )
	                     << ", " << result.seedsPlaced << "/" << result.seedsRequested << " seeds placed, "
	                     << result.skippedEmpty << " empty)\n";
	if ( !summary.note.empty() )
		globalOutputStream() << "VoronoiFracture3D: " << summary.note.c_str() << "\n";
	return true;
}

static void showDialog(){
	// Only one dialog at a time; running the command again just raises the open one.
	static QDialog* s_active_dialog = nullptr;
	if ( s_active_dialog ) {
		s_active_dialog->raise();
		s_active_dialog->activateWindow();
		return;
	}

	QDialog dialog( main_window, Qt::Dialog | Qt::WindowCloseButtonHint );
	dialog.setWindowTitle( "Voronoi Fracture 3D" );
	s_active_dialog = &dialog;
	dialog.setMinimumWidth( 420 );
	auto *form = new QFormLayout( &dialog );

	const Settings& g = g_settings;

	auto *selection_label = new QLabel;
	selection_label->setWordWrap( true );
	form->addRow( "Selection:", selection_label );
	auto *origin_label = new QLabel;
	origin_label->setWordWrap( true );
	form->addRow( "Origin:", origin_label );

	auto *distribution_combo = new ComboBox;
	distribution_combo->addItem( "Dense around the origin", 0 );
	distribution_combo->addItem( "Uniform", 1 );
	distribution_combo->setCurrentIndex( g.distributionIndex );
	form->addRow( "Seed distribution:", distribution_combo );

	auto *count_spin = new SpinBox( 2, 400, g.count, 0, 1 );
	form->addRow( "Chunks:", count_spin );
	auto *estimate_label = new QLabel;
	form->addRow( "", estimate_label );

	auto *seed_widget = new QWidget;
	auto *seed_hbox = new QHBoxLayout( seed_widget );
	seed_hbox->setContentsMargins( 0, 0, 0, 0 );
	auto *seed_spin = new SpinBox( 0, 999999, g.randomSeed, 0, 1 );
	auto *seed_random = new QPushButton( "Randomize" );
	seed_hbox->addWidget( seed_spin );
	seed_hbox->addWidget( seed_random );
	form->addRow( "Random seed:", seed_widget );
	QObject::connect( seed_random, &QPushButton::clicked, [=](){
		seed_spin->setValue( int( std::random_device{}() % 1000000 ) );
	} );

	auto *center_x = new DoubleSpinBox( -65536, 65536, g.centerOffset[0], 1, 8 );
	auto *center_y = new DoubleSpinBox( -65536, 65536, g.centerOffset[1], 1, 8 );
	auto *center_z = new DoubleSpinBox( -65536, 65536, g.centerOffset[2], 1, 8 );
	const char* center_tip = "Moves the origin away from the brush centre (or the selected face's centre).\n"
	                         "Not applied when an entity is selected: its origin is used exactly.";
	center_x->setToolTip( center_tip );
	center_y->setToolTip( center_tip );
	center_z->setToolTip( center_tip );
	auto *center_widget = new QWidget;
	auto *center_hbox = new QHBoxLayout( center_widget );
	center_hbox->setContentsMargins( 0, 0, 0, 0 );
	center_hbox->addWidget( center_x );
	center_hbox->addWidget( center_y );
	center_hbox->addWidget( center_z );
	form->addRow( "Origin offset X Y Z:", center_widget );

	auto *spacing_center = new DoubleSpinBox( 0.05, 100, g.spacingCenter, 2, 0.25 );
	auto *spacing_edge = new DoubleSpinBox( 0.05, 100, g.spacingEdge, 2, 0.25 );
	spacing_center->setToolTip( "Relative minimum distance between chunk centres near the origin.\n"
	                            "Only the ratio of origin to edge matters: the chunk count is always honoured." );
	spacing_edge->setToolTip( "Relative minimum distance between chunk centres at the effect radius.\n"
	                          "Larger than the origin value gives small shards near the origin and big ones further out." );
	form->addRow( "Spacing at origin:", spacing_center );
	form->addRow( "Spacing at edge:", spacing_edge );

	auto *radius_spin = new DoubleSpinBox( 0, 65536, g.radius, 1, 8 );
	radius_spin->setToolTip( "Distance from the origin at which the spacing reaches its edge value.\n"
	                         "0 = out to the farthest corner of the brush." );
	form->addRow( "Effect radius (0 = auto):", radius_spin );

	auto *lloyd_spin = new SpinBox( 0, 2, g.lloyd, 0, 1 );
	lloyd_spin->setToolTip( "Relaxation passes that even out shard shapes." );
	form->addRow( "Relaxation passes:", lloyd_spin );

	auto *gap_spin = new DoubleSpinBox( 0, 1024, g.gap, 2, 0.5 );
	gap_spin->setToolTip( "Every shard is pulled in by this much from each neighbouring shard, so neighbours end up\n"
	                      "twice this far apart. The brush's own outer faces don't move. 0 = shards touch." );
	form->addRow( "Gap:", gap_spin );

	// Texture for the new cut faces. Same picking behaviour as the terrain generator.
	auto *tex_widget = new QWidget;
	auto *tex_hbox = new QHBoxLayout( tex_widget );
	tex_hbox->setContentsMargins( 0, 0, 0, 0 );
	auto *texture_edit = new QLineEdit( QString::fromStdString( g.texture ) );
	texture_edit->setPlaceholderText( "empty = most common texture of the brush" );
	texture_edit->setToolTip( "Texture of the new faces between chunks. Defaults to caulk." );
	auto *tex_pick = new QPushButton( "Pick" );
	tex_pick->setFixedWidth( 48 );
	tex_hbox->addWidget( texture_edit );
	tex_hbox->addWidget( tex_pick );
	form->addRow( "Cut face texture:", tex_widget );

	QString last_polled_shader = GlobalRadiant().TextureBrowser_getSelectedShader();
	auto *pick_timer = new QTimer( &dialog );
	pick_timer->setInterval( 100 );
	QObject::connect( pick_timer, &QTimer::timeout, [&](){
		const QString current = GlobalRadiant().TextureBrowser_getSelectedShader();
		if ( current != last_polled_shader ) {
			last_polled_shader = current;
			texture_edit->setText( current );
		}
	} );
	pick_timer->start();
	QObject::connect( tex_pick, &QPushButton::clicked, [](){
		GlobalRadiant().TextureBrowser_show();
	} );

	auto *group_check = new QCheckBox( "Put chunks in a func_group" );
	group_check->setChecked( g.group );
	group_check->setToolTip( "Makes one func_group holding all chunks. Not done when the brush already belongs to another entity." );
	form->addRow( "", group_check );
	auto *detail_check = new QCheckBox( "Make chunks detail" );
	detail_check->setChecked( g.detail );
	form->addRow( "", detail_check );
	auto *select_check = new QCheckBox( "Select chunks afterwards" );
	select_check->setChecked( g.selectAfter );
	form->addRow( "", select_check );

	auto *status_label = new QLabel;
	status_label->setWordWrap( true );
	form->addRow( status_label );

	auto *btn_widget = new QWidget;
	auto *btn_layout = new QHBoxLayout( btn_widget );
	btn_layout->setContentsMargins( 0, 12, 0, 0 );
	auto *fracture_btn = new QPushButton( "Fracture" );
	auto *close_btn = new QPushButton( "Close" );
	btn_layout->addStretch();
	btn_layout->addWidget( fracture_btn );
	btn_layout->addSpacing( 8 );
	btn_layout->addWidget( close_btn );
	btn_layout->addStretch();
	form->addRow( btn_widget );

	auto readSettings = [&]() -> Settings {
		Settings s;
		s.distributionIndex = distribution_combo->currentIndex();
		s.count = count_spin->value();
		s.randomSeed = seed_spin->value();
		s.centerOffset[0] = center_x->value();
		s.centerOffset[1] = center_y->value();
		s.centerOffset[2] = center_z->value();
		s.spacingCenter = spacing_center->value();
		s.spacingEdge = spacing_edge->value();
		s.radius = radius_spin->value();
		s.lloyd = lloyd_spin->value();
		s.gap = gap_spin->value();
		s.texture = texture_edit->text().trimmed().toStdString();
		s.group = group_check->isChecked();
		s.detail = detail_check->isChecked();
		s.selectAfter = select_check->isChecked();
		return s;
	};

	// 3D Voronoi cells have about 15 faces in the open; those cut by the brush's own faces have fewer.
	auto refresh_estimate = [&](){
		const int n = count_spin->value();
		estimate_label->setText( QString( "%1 chunks, ~%2 faces" ).arg( n ).arg( n * 11 ) );
	};
	refresh_estimate();
	QObject::connect( count_spin, QOverload<int>::of( &QSpinBox::valueChanged ), refresh_estimate );

	// Density settings only matter when seeds are dense around the origin.
	auto refresh_enabled = [&](){
		const bool weighted = distribution_combo->currentIndex() == 0;
		spacing_center->setEnabled( weighted );
		spacing_edge->setEnabled( weighted );
		radius_spin->setEnabled( weighted );
	};
	refresh_enabled();
	QObject::connect( distribution_combo, QOverload<int>::of( &QComboBox::currentIndexChanged ), refresh_enabled );

	auto refresh_selection = [&](){
		Target target;
		std::string error;
		if ( !gatherTarget( target, error ) ) {
			selection_label->setText( "select one convex brush (and optionally one point entity)" );
			origin_label->setText( "-" );
			return;
		}
		const AABB& b = target.brush->worldAABB();
		selection_label->setText( QString( "brush %1 x %2 x %3%4" )
		                              .arg( int( b.extents[0] * 2 ) ).arg( int( b.extents[1] * 2 ) ).arg( int( b.extents[2] * 2 ) )
		                              .arg( target.hasEntity ? QString( " + entity %1" ).arg( QString::fromStdString( target.entityClass ) ) : QString() ) );
		if ( target.hasEntity )
			origin_label->setText( QString( "entity origin (%1 %2 %3)" )
			                           .arg( target.entityOrigin[0] ).arg( target.entityOrigin[1] ).arg( target.entityOrigin[2] ) );
		else if ( target.hasFace )
			origin_label->setText( QString( "selected face centre (%1 %2 %3) + offset" )
			                           .arg( target.faceCenter[0] ).arg( target.faceCenter[1] ).arg( target.faceCenter[2] ) );
		else
			origin_label->setText( QString( "brush centre (%1 %2 %3) + offset" )
			                           .arg( b.origin[0] ).arg( b.origin[1] ).arg( b.origin[2] ) );
	};
	refresh_selection();
	auto *selection_timer = new QTimer( &dialog );
	selection_timer->setInterval( 250 );
	QObject::connect( selection_timer, &QTimer::timeout, refresh_selection );
	selection_timer->start();

	QObject::connect( fracture_btn, &QPushButton::clicked, [&](){
		FractureSummary summary;
		std::string error;
		if ( fractureSelection( readSettings(), summary, error ) ) {
			QString text = QString( "Created %1 chunks, %2 faces." ).arg( summary.chunks ).arg( summary.faces );
			if ( summary.empty > 0 )
				text += QString( " %1 chunks were too small and dropped." ).arg( summary.empty );
			if ( !summary.note.empty() )
				text += " " + QString::fromStdString( summary.note );
			status_label->setText( text );
		}
		else {
			status_label->setText( QString() );
			message( error.c_str(), "Voronoi Fracture 3D", EMessageBoxType::Error );
		}
	} );
	QObject::connect( close_btn, &QPushButton::clicked, &dialog, &QDialog::reject );

	// Non-modal so the viewports and texture browser stay usable while the dialog is open.
	dialog.show();
	dialog.raise();
	{
		QEventLoop loop;
		QObject::connect( &dialog, &QDialog::finished, &loop, &QEventLoop::quit );
		loop.exec();
	}
	g_settings = readSettings();
	s_active_dialog = nullptr;
}

void dispatch( const char* command, float* vMin, float* vMax, bool bSingleBrush ){
	if ( string_equal( command, "About" ) ) {
		message( "Voronoi Fracture 3D\n\n"
		         "Breaks a convex brush into convex shards using a full 3D Voronoi diagram.\n"
		         "Select one brush, and optionally one point entity whose origin is the centre of the fracture.",
		         "About Voronoi Fracture 3D", EMessageBoxType::Info );
	}
	else if ( string_equal( command, "Fracture Selected Brush" ) ) {
		showDialog();
	}
}

} // namespace voronoi_fracture_3d

class VoronoiFracture3DDependencies :
	public GlobalRadiantModuleRef,
	public GlobalUndoModuleRef,
	public GlobalSceneGraphModuleRef,
	public GlobalSelectionModuleRef,
	public GlobalEntityModuleRef,
	public GlobalEntityClassManagerModuleRef,
	public GlobalBrushModuleRef
{
public:
	VoronoiFracture3DDependencies() :
		GlobalEntityModuleRef( GlobalRadiant().getRequiredGameDescriptionKeyValue( "entities" ) ),
		GlobalEntityClassManagerModuleRef( GlobalRadiant().getRequiredGameDescriptionKeyValue( "entityclass" ) ),
		GlobalBrushModuleRef( GlobalRadiant().getRequiredGameDescriptionKeyValue( "brushtypes" ) ){
	}
};

class VoronoiFracture3DModule : public TypeSystemRef
{
	_QERPluginTable m_plugin;
public:
	typedef _QERPluginTable Type;
	STRING_CONSTANT( Name, "VoronoiFracture3D" );

	VoronoiFracture3DModule(){
		m_plugin.m_pfnQERPlug_Init                = &voronoi_fracture_3d::init;
		m_plugin.m_pfnQERPlug_GetName             = &voronoi_fracture_3d::getName;
		m_plugin.m_pfnQERPlug_GetCommandList      = &voronoi_fracture_3d::getCommandList;
		m_plugin.m_pfnQERPlug_GetCommandTitleList = &voronoi_fracture_3d::getCommandTitleList;
		m_plugin.m_pfnQERPlug_Dispatch            = &voronoi_fracture_3d::dispatch;
	}

	_QERPluginTable* getTable(){
		return &m_plugin;
	}
};

typedef SingletonModule<VoronoiFracture3DModule, VoronoiFracture3DDependencies> SingletonVoronoiFracture3DModule;
SingletonVoronoiFracture3DModule g_VoronoiFracture3DModule;

extern "C" void RADIANT_DLLEXPORT Radiant_RegisterModules( ModuleServer& server ){
	initialiseModule( server );
	g_VoronoiFracture3DModule.selfRegister();
}
