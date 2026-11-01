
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
#include "plugin_common.h"
#include "split_brush.h"

namespace voronoi_fracture
{

using split_brush::main_window;

using namespace voronoi_common;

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
	std::string texture = DEFAULT_CUT_TEXTURE;   // empty = inherit from the brush's front face
	bool group = true;
	bool detail = false;
	bool selectAfter = true;
	int randomSeed = 1;
};

static Settings g_settings;

static void message( const char* text, const char* title, EMessageBoxType type ){
	GlobalRadiant().m_pfnMessageBox( main_window, text, title, type, 0 );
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

	if ( !checkBrushFormat( summary.note, error ) )
		return false;

	const std::vector<SourceFace> source = readFaces( path.top() );
	if ( source.size() < 4 ) {
		error = "The selected brush has fewer than four faces.";
		return false;
	}
	std::vector<fracture::Plane> planes;
	for ( const SourceFace& face : source ) {
		planes.push_back( face.plane );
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

	ChunkOptions options;
	options.group = s.group;
	options.detail = s.detail;
	options.selectAfter = s.selectAfter;
	ChunkSummary built;
	built.note = summary.note;
	// New side faces use the dialog's texture, or the shader of the face they were cut from when it is empty.
	replaceWithChunks( "voronoiFracture.fracture", path, source, result, options, [&]( const fracture::Cell& cell ){
		if ( !s.texture.empty() )
			return s.texture;
		int from = cell.frontFace >= 0 ? cell.faces[cell.frontFace].source : -1;
		for ( size_t i = 0; from < 0 && i < cell.faces.size(); ++i )
			from = cell.faces[i].source;
		return source[std::max( from, 0 )].shader;
	}, built );
	summary.chunks = built.chunks;
	summary.faces = built.faces;
	summary.note = built.note;
	summary.removed = result.skippedHole;

	globalOutputStream() << "SplitBrush 2D fracture: " << summary.chunks << " chunks, " << summary.faces << " faces"
	                     << " (wall axis " << "XYZ"[params.axis] << ( params.side > 0 ? "+" : "-" )
	                     << ", " << result.seedsPlaced << "/" << result.seedsRequested << " seeds placed, "
	                     << result.skippedHole << " removed for the hole, " << result.skippedEmpty << " empty)\n";
	if ( !summary.note.empty() )
		globalOutputStream() << "SplitBrush 2D fracture: " << summary.note.c_str() << "\n";
	return true;
}

void showDialog(){
	// Only one dialog at a time; running the command again just raises the open one.
	static QDialog* s_active_dialog = nullptr;
	if ( s_active_dialog ) {
		s_active_dialog->raise();
		s_active_dialog->activateWindow();
		return;
	}

	QDialog dialog( main_window, Qt::Dialog | Qt::WindowCloseButtonHint );
	dialog.setWindowTitle( "Split Brush: 2D Fracture" );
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
	texture_edit->setToolTip( "Texture of the new faces between chunks. Defaults to caulk." );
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
		s.group = group_check->isChecked();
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
			message( error.c_str(), "Split Brush: 2D Fracture", EMessageBoxType::Error );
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

} // namespace voronoi_fracture

void split_brush::showFracture2D(){
	voronoi_fracture::showDialog();
}
