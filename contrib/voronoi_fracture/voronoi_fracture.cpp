#include "voronoi_fracture.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
#include "iscenegraph.h"
#include "iundo.h"
#include "iselection.h"
#include "qerplugin.h"
#include "modulesystem/moduleregistry.h"

#include "fracture.h"

namespace voronoi_fracture
{

QWidget* main_window;

const char* init( void* hApp, void* pMainWidget ){
	main_window = static_cast<QWidget*>( pMainWidget );
	return "";
}

const char* getName(){
	return "Voronoi Fracture";
}

const char* getCommandList(){
	return "Fracture Selected Brush;-;About";
}

const char* getCommandTitleList(){
	return "";
}

static const unsigned int BRUSH_DETAIL_MASK = 1u << 27;

// Everything the dialog edits. Static so the values survive closing and reopening the dialog.
struct Settings
{
	int axisIndex = 0;          // 0 = thinnest axis of the selection, 1..3 = X, Y, Z
	int sideIndex = 0;          // 0 = positive side along the axis is the front, 1 = negative
	int count = 30;
	double centerOffset[3] = { 0, 0, 0 };
	double spacingCenter = 1.0;
	double spacingEdge = 3.0;
	double radius = 0;
	int lloyd = 1;
	int modeIndex = 0;          // 0 = crater, 1 = bulge
	double amplitude = 8;
	double jitter = 0.3;
	int falloffIndex = 1;       // smooth
	double tilt = 3;
	double minThickness = 8;
	bool hole = false;
	double holeRadius = 64;
	std::string texture;        // empty = inherit from the brush's front face
	bool detail = false;
	bool selectAfter = true;
	int randomSeed = 1;
};

static Settings g_settings;

static void message( const char* text, const char* title, EMessageBoxType type ){
	GlobalRadiant().m_pfnMessageBox( main_window, text, title, type, 0 );
}

// The selected brush, if the selection is exactly one brush.
static bool selectedBrush( scene::Path& path, const char*& error ){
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

static int thinnestAxis( const AABB& bounds ){
	int axis = 0;
	for ( int i = 1; i < 3; ++i )
		if ( bounds.extents[i] < bounds.extents[axis] )
			axis = i;
	return axis;
}

struct SourceFace
{
	fracture::Plane plane;
	std::string shader;
	texdef_t texdef;
	int contents = 0;
};

static fracture::Vec3 toVec( const DoubleVector3& v ){
	return fracture::Vec3( v[0], v[1], v[2] );
}

static std::vector<SourceFace> readFaces( scene::Node& brush ){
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

static void setPoint( DoubleVector3& out, const fracture::Vec3& in ){
	out[0] = in[0];
	out[1] = in[1];
	out[2] = in[2];
}

static bool addFace( scene::Node& brush, const fracture::CellFace& face, const std::string& shader,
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

static float defaultTexdefScale(){
	const char* value = GlobalRadiant().getGameDescriptionKeyValue( "default_scale" );
	const float scale = string_empty( value ) ? 0.f : float( std::atof( value ) );
	return scale != 0.f ? scale : 0.5f;
}

struct FractureSummary
{
	int chunks = 0;
	int faces = 0;
	int removed = 0;
	std::string note;
};

// Replaces the selected brush with its Voronoi chunks in one undo step. Returns false and sets \p error on failure.
static bool fractureSelection( const Settings& s, FractureSummary& summary, std::string& error ){
	const char* selectionError = nullptr;
	scene::Path path( makeReference( GlobalSceneGraph().root() ) );
	if ( !selectedBrush( path, selectionError ) ) {
		error = selectionError;
		return false;
	}

	switch ( GlobalBrushCreator().getFormat() )
	{
	case eBrushTypeQuake:
	case eBrushTypeQuake2:
	case eBrushTypeQuake3:
		break;
	case eBrushTypeQuake2BP:
	case eBrushTypeQuake3BP:
		// The plugin interface exchanges plain texdefs only, so brush primitive mappings can't be carried over.
		summary.note = "Brush primitives: the original texture alignment can't be preserved.";
		break;
	default:
		error = "This brush format is not supported (Valve 220, Doom 3 and Quake 4 brushes).";
		return false;
	}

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

	const AABB& bounds = GlobalSelectionSystem().getBoundsSelected();

	fracture::Params params;
	params.axis = s.axisIndex == 0 ? thinnestAxis( bounds ) : s.axisIndex - 1;
	params.side = s.sideIndex == 0 ? 1 : -1;
	params.count = s.count;
	for ( int i = 0; i < 3; ++i )
		params.center[i] = bounds.origin[i] + s.centerOffset[i];
	params.spacingCenter = s.spacingCenter;
	params.spacingEdge = s.spacingEdge;
	params.radius = s.radius;
	params.lloyd = s.lloyd;
	params.randomSeed = uint32_t( s.randomSeed );
	params.amplitude = s.amplitude;
	params.bulge = s.modeIndex == 1;
	params.jitter = s.jitter;
	params.falloff = s.falloffIndex == 0 ? fracture::Falloff::Linear
	               : s.falloffIndex == 1 ? fracture::Falloff::Smooth
	                                     : fracture::Falloff::Sqrt;
	params.tiltDegrees = s.tilt;
	params.minThickness = s.minThickness;
	params.holeRadius = s.hole ? s.holeRadius : 0;

	fracture::Result result;
	const char* fractureError = nullptr;
	if ( !fracture::fractureBrush( planes, params, result, fractureError ) ) {
		error = fractureError != nullptr ? fractureError : "Fracturing failed.";
		return false;
	}

	UndoableCommand undo( "voronoiFracture.fracture" );

	texdef_t sideTexdef;
	sideTexdef.scale[0] = sideTexdef.scale[1] = defaultTexdefScale();

	scene::Node& parent = path.parent();
	std::vector<scene::Node*> chunks;
	for ( const fracture::Cell& cell : result.cells ) {
		NodeSmartReference brush( GlobalBrushCreator().createBrush() );

		// New side faces use the dialog's texture, or the shader of the face they were cut from when it is empty.
		std::string sideShader = s.texture;
		if ( sideShader.empty() ) {
			int from = cell.frontFace >= 0 ? cell.faces[cell.frontFace].source : -1;
			for ( size_t i = 0; from < 0 && i < cell.faces.size(); ++i )
				from = cell.faces[i].source;
			sideShader = source[std::max( from, 0 )].shader;
		}
		const int detail = ( sourceIsDetail || s.detail ) ? int( BRUSH_DETAIL_MASK ) : 0;

		for ( const fracture::CellFace& face : cell.faces ) {
			bool added;
			if ( face.source >= 0 ) {
				const SourceFace& original = source[face.source];
				added = addFace( brush, face, original.shader, original.texdef, original.contents | detail );
			}
			else
				added = addFace( brush, face, sideShader, sideTexdef, detail );
			if ( added )
				++summary.faces;
			else
				globalErrorStream() << "VoronoiFracture: skipped a degenerate face\n";
		}
		Node_getTraversable( parent )->insert( brush );
		chunks.push_back( &brush.get() );
		++summary.chunks;
	}
	summary.removed = result.skippedHole;

	GlobalSelectionSystem().setSelectedAll( false );
	Path_deleteTop( path );

	if ( s.selectAfter ) {
		scene::Path chunkPath( path );
		chunkPath.pop();
		for ( scene::Node* chunk : chunks ) {
			chunkPath.push( makeReference( *chunk ) );
			selectPath( chunkPath, true );
			chunkPath.pop();
		}
	}
	SceneChangeNotify();

	globalOutputStream() << "VoronoiFracture: " << summary.chunks << " chunks, " << summary.faces << " faces"
	                     << " (wall axis " << "XYZ"[params.axis] << ( params.side > 0 ? "+" : "-" )
	                     << ", " << result.seedsPlaced << "/" << result.seedsRequested << " seeds placed, "
	                     << result.skippedHole << " removed for the hole, " << result.skippedEmpty << " empty)\n";
	if ( !summary.note.empty() )
		globalOutputStream() << "VoronoiFracture: " << summary.note.c_str() << "\n";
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
	dialog.setWindowTitle( "Voronoi Fracture" );
	s_active_dialog = &dialog;
	dialog.setMinimumWidth( 420 );
	auto *form = new QFormLayout( &dialog );

	const Settings& g = g_settings;

	auto *selection_label = new QLabel;
	form->addRow( "Selection:", selection_label );

	auto *axis_combo = new ComboBox;
	axis_combo->addItem( "Thinnest axis of selection", 0 );
	axis_combo->addItem( "X", 1 );
	axis_combo->addItem( "Y", 2 );
	axis_combo->addItem( "Z", 3 );
	axis_combo->setCurrentIndex( g.axisIndex );
	axis_combo->setToolTip( "Axis of the wall's thickness. Chunks are prisms along this axis." );
	form->addRow( "Wall axis:", axis_combo );

	auto *side_combo = new ComboBox;
	side_combo->addItem( "Positive side", 0 );
	side_combo->addItem( "Negative side", 1 );
	side_combo->setCurrentIndex( g.sideIndex );
	side_combo->setToolTip( "Which face along the wall axis gets the height offsets. The opposite face stays flat." );
	form->addRow( "Front face:", side_combo );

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
	const char* center_tip = "Offset of the density / effect centre from the centre of the selection.\n"
	                         "The component along the wall axis is ignored.";
	center_x->setToolTip( center_tip );
	center_y->setToolTip( center_tip );
	center_z->setToolTip( center_tip );
	auto *center_widget = new QWidget;
	auto *center_hbox = new QHBoxLayout( center_widget );
	center_hbox->setContentsMargins( 0, 0, 0, 0 );
	center_hbox->addWidget( center_x );
	center_hbox->addWidget( center_y );
	center_hbox->addWidget( center_z );
	form->addRow( "Centre offset X Y Z:", center_widget );

	auto *spacing_center = new DoubleSpinBox( 0.05, 100, g.spacingCenter, 2, 0.25 );
	auto *spacing_edge = new DoubleSpinBox( 0.05, 100, g.spacingEdge, 2, 0.25 );
	spacing_center->setToolTip( "Relative minimum distance between chunk centres near the centre point.\n"
	                            "Only the ratio of centre to edge matters: the chunk count is always honoured." );
	spacing_edge->setToolTip( "Relative minimum distance between chunk centres at the effect radius.\n"
	                          "Larger than the centre value gives small chunks in the middle and big ones outside." );
	form->addRow( "Spacing at centre:", spacing_center );
	form->addRow( "Spacing at edge:", spacing_edge );

	auto *radius_spin = new DoubleSpinBox( 0, 65536, g.radius, 1, 8 );
	radius_spin->setToolTip( "Distance from the centre at which density and offsets reach their edge values.\n"
	                         "0 = out to the farthest corner of the brush." );
	form->addRow( "Effect radius (0 = auto):", radius_spin );

	auto *lloyd_spin = new SpinBox( 0, 2, g.lloyd, 0, 1 );
	lloyd_spin->setToolTip( "Relaxation passes that even out chunk shapes." );
	form->addRow( "Relaxation passes:", lloyd_spin );

	auto *mode_combo = new ComboBox;
	mode_combo->addItem( "Crater (inwards)", 0 );
	mode_combo->addItem( "Bulge (outwards)", 1 );
	mode_combo->setCurrentIndex( g.modeIndex );
	form->addRow( "Height offset:", mode_combo );

	auto *amplitude_spin = new DoubleSpinBox( 0, 4096, g.amplitude, 1, 1 );
	amplitude_spin->setToolTip( "Offset of the front face at the centre. 0 disables height offsets." );
	form->addRow( "Amplitude:", amplitude_spin );

	auto *jitter_spin = new DoubleSpinBox( 0, 1, g.jitter, 2, 0.05 );
	jitter_spin->setToolTip( "Random variation of each chunk's offset, as a fraction of it." );
	form->addRow( "Jitter:", jitter_spin );

	auto *falloff_combo = new ComboBox;
	falloff_combo->addItem( "Linear", 0 );
	falloff_combo->addItem( "Smooth", 1 );
	falloff_combo->addItem( "Square root", 2 );
	falloff_combo->setCurrentIndex( g.falloffIndex );
	form->addRow( "Falloff:", falloff_combo );

	auto *tilt_spin = new DoubleSpinBox( 0, 45, g.tilt, 1, 1 );
	tilt_spin->setToolTip( "Maximum random tilt of the front face of each chunk, in degrees." );
	form->addRow( "Tilt:", tilt_spin );

	auto *thickness_spin = new DoubleSpinBox( 1, 4096, g.minThickness, 1, 1 );
	thickness_spin->setToolTip( "Offsets are reduced so no chunk gets thinner than this." );
	form->addRow( "Minimum thickness:", thickness_spin );

	auto *hole_widget = new QWidget;
	auto *hole_hbox = new QHBoxLayout( hole_widget );
	hole_hbox->setContentsMargins( 0, 0, 0, 0 );
	auto *hole_check = new QCheckBox( "Remove chunks within" );
	hole_check->setChecked( g.hole );
	auto *hole_spin = new DoubleSpinBox( 1, 65536, g.holeRadius, 1, 8 );
	hole_hbox->addWidget( hole_check );
	hole_hbox->addWidget( hole_spin );
	form->addRow( "Hole:", hole_widget );

	// Texture for the new side faces. Same picking behaviour as the terrain generator.
	auto *tex_widget = new QWidget;
	auto *tex_hbox = new QHBoxLayout( tex_widget );
	tex_hbox->setContentsMargins( 0, 0, 0, 0 );
	auto *texture_edit = new QLineEdit( QString::fromStdString( g.texture ) );
	texture_edit->setPlaceholderText( "empty = texture of the brush's front face" );
	auto *tex_pick = new QPushButton( "Pick" );
	tex_pick->setFixedWidth( 48 );
	tex_hbox->addWidget( texture_edit );
	tex_hbox->addWidget( tex_pick );
	form->addRow( "Side texture:", tex_widget );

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
		s.axisIndex = axis_combo->currentIndex();
		s.sideIndex = side_combo->currentIndex();
		s.count = count_spin->value();
		s.centerOffset[0] = center_x->value();
		s.centerOffset[1] = center_y->value();
		s.centerOffset[2] = center_z->value();
		s.spacingCenter = spacing_center->value();
		s.spacingEdge = spacing_edge->value();
		s.radius = radius_spin->value();
		s.lloyd = lloyd_spin->value();
		s.modeIndex = mode_combo->currentIndex();
		s.amplitude = amplitude_spin->value();
		s.jitter = jitter_spin->value();
		s.falloffIndex = falloff_combo->currentIndex();
		s.tilt = tilt_spin->value();
		s.minThickness = thickness_spin->value();
		s.hole = hole_check->isChecked();
		s.holeRadius = hole_spin->value();
		s.texture = texture_edit->text().trimmed().toStdString();
		s.detail = detail_check->isChecked();
		s.selectAfter = select_check->isChecked();
		s.randomSeed = seed_spin->value();
		return s;
	};

	// Cells of a Voronoi diagram in a plane average six sides, plus the two caps; cells on the border have fewer.
	auto refresh_estimate = [&](){
		const int n = count_spin->value();
		estimate_label->setText( QString( "%1 chunks, ~%2 faces" ).arg( n ).arg( int( n * 7.5 ) ) );
	};
	refresh_estimate();
	QObject::connect( count_spin, QOverload<int>::of( &QSpinBox::valueChanged ), refresh_estimate );

	auto refresh_selection = [&](){
		scene::Path path( makeReference( GlobalSceneGraph().root() ) );
		const char* error = nullptr;
		if ( !selectedBrush( path, error ) ) {
			selection_label->setText( "none (select one convex brush)" );
			return;
		}
		const AABB& b = GlobalSelectionSystem().getBoundsSelected();
		const int axis = axis_combo->currentIndex() == 0 ? thinnestAxis( b ) : axis_combo->currentIndex() - 1;
		selection_label->setText( QString( "brush %1 x %2 x %3, wall axis %4" )
		                              .arg( int( b.extents[0] * 2 ) ).arg( int( b.extents[1] * 2 ) ).arg( int( b.extents[2] * 2 ) )
		                              .arg( "XYZ"[axis] ) );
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
			if ( !summary.note.empty() )
				text += " " + QString::fromStdString( summary.note );
			status_label->setText( text );
		}
		else {
			status_label->setText( QString() );
			message( error.c_str(), "Voronoi Fracture", EMessageBoxType::Error );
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
		message( "Voronoi Fracture\n\n"
		         "Breaks a convex brush into irregular chunks using a Voronoi diagram,\n"
		         "optionally with crater / bulge height offsets on the front face.",
		         "About Voronoi Fracture", EMessageBoxType::Info );
	}
	else if ( string_equal( command, "Fracture Selected Brush" ) ) {
		showDialog();
	}
}

} // namespace voronoi_fracture

class VoronoiFractureDependencies :
	public GlobalRadiantModuleRef,
	public GlobalUndoModuleRef,
	public GlobalSceneGraphModuleRef,
	public GlobalSelectionModuleRef,
	public GlobalBrushModuleRef
{
public:
	VoronoiFractureDependencies() :
		GlobalBrushModuleRef( GlobalRadiant().getRequiredGameDescriptionKeyValue( "brushtypes" ) ){
	}
};

class VoronoiFractureModule : public TypeSystemRef
{
	_QERPluginTable m_plugin;
public:
	typedef _QERPluginTable Type;
	STRING_CONSTANT( Name, "VoronoiFracture" );

	VoronoiFractureModule(){
		m_plugin.m_pfnQERPlug_Init                = &voronoi_fracture::init;
		m_plugin.m_pfnQERPlug_GetName             = &voronoi_fracture::getName;
		m_plugin.m_pfnQERPlug_GetCommandList      = &voronoi_fracture::getCommandList;
		m_plugin.m_pfnQERPlug_GetCommandTitleList = &voronoi_fracture::getCommandTitleList;
		m_plugin.m_pfnQERPlug_Dispatch            = &voronoi_fracture::dispatch;
	}

	_QERPluginTable* getTable(){
		return &m_plugin;
	}
};

typedef SingletonModule<VoronoiFractureModule, VoronoiFractureDependencies> SingletonVoronoiFractureModule;
SingletonVoronoiFractureModule g_VoronoiFractureModule;

extern "C" void RADIANT_DLLEXPORT Radiant_RegisterModules( ModuleServer& server ){
	initialiseModule( server );
	g_VoronoiFractureModule.selfRegister();
}
