#include <string>
#include <vector>

#include "debugging/debugging.h"
#include "string/string.h"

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

#include "fracture.h"
#include "plugin_common.h"
#include "split_brush.h"

namespace subdivide_2d
{

using namespace voronoi_common;
using split_brush::main_window;

// Everything the dialog edits. Static so the values survive closing and reopening the dialog.
struct Settings
{
	int axisIndex = 0;          // 0 = thinnest axis of the selection, 1..3 = X, Y, Z
	int divisions[3] = { 4, 4, 4 };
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

// Wall axis of the current selection for a given combo index.
static int wallAxis( int axisIndex ){
	return axisIndex == 0 ? thinnestAxis( GlobalSelectionSystem().getBoundsSelected() ) : axisIndex - 1;
}

static int cellCount( const Settings& s, int axis ){
	int count = 1;
	for ( int i = 0; i < 3; ++i )
		if ( i != axis )
			count *= s.divisions[i];
	return count;
}

struct Summary
{
	int chunks = 0;
	int faces = 0;
	int empty = 0;
	std::string note;
};

static bool subdivideSelection( const Settings& s, Summary& summary, std::string& error ){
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
	for ( const SourceFace& face : source )
		planes.push_back( face.plane );

	fracture::SubdivideParams params;
	params.axis = wallAxis( s.axisIndex );
	for ( int i = 0; i < 3; ++i )
		params.divisions[i] = s.divisions[i];
	params.gap = s.gap;

	fracture::Result result;
	const char* subdivideError = nullptr;
	if ( !fracture::subdivideBrush( planes, params, result, subdivideError ) ) {
		error = subdivideError != nullptr ? subdivideError : "Subdividing failed.";
		return false;
	}
	summary.empty = result.skippedEmpty;

	ChunkOptions options;
	options.group = s.group;
	options.detail = s.detail;
	options.selectAfter = s.selectAfter;
	ChunkSummary built;
	built.note = summary.note;
	const std::string cutShader = s.texture.empty() ? mostCommonShader( source ) : s.texture;
	replaceWithChunks( "splitBrush.subdivide2D", path, source, result, options,
	                   [&]( const fracture::Cell& ){ return cutShader; }, built );
	summary.chunks = built.chunks;
	summary.faces = built.faces;
	summary.note = built.note;

	globalOutputStream() << "SplitBrush 2D subdivide: " << summary.chunks << " chunks, " << summary.faces << " faces"
	                     << " (wall axis " << "XYZ"[params.axis] << ", " << result.skippedEmpty << " empty)\n";
	if ( !summary.note.empty() )
		globalOutputStream() << "SplitBrush 2D subdivide: " << summary.note.c_str() << "\n";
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
	dialog.setWindowTitle( "Split Brush: 2D Subdivide" );
	s_active_dialog = &dialog;
	dialog.setMinimumWidth( 380 );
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
	axis_combo->setToolTip( "Axis of the wall's thickness. Cells are prisms along this axis, so it isn't divided." );
	form->addRow( "Wall axis:", axis_combo );

	SpinBox* division_spin[3];
	for ( int i = 0; i < 3; ++i ) {
		division_spin[i] = new SpinBox( 1, 64, g.divisions[i], 0, 1 );
		form->addRow( QString( "Divisions along %1:" ).arg( "XYZ"[i] ), division_spin[i] );
	}
	auto *count_label = new QLabel;
	form->addRow( "", count_label );

	auto *gap_spin = new DoubleSpinBox( 0, 1024, g.gap, 2, 0.5 );
	gap_spin->setToolTip( "Every cell is pulled in by this much from each neighbouring cell, so neighbours end up\n"
	                      "twice this far apart. The brush's own outer faces don't move. 0 = cells touch." );
	form->addRow( "Gap:", gap_spin );

	// Texture for the new cut faces. Same picking behaviour as the terrain generator.
	auto *tex_widget = new QWidget;
	auto *tex_hbox = new QHBoxLayout( tex_widget );
	tex_hbox->setContentsMargins( 0, 0, 0, 0 );
	auto *texture_edit = new QLineEdit( QString::fromStdString( g.texture ) );
	texture_edit->setPlaceholderText( "empty = most common texture of the brush" );
	texture_edit->setToolTip( "Texture of the new faces between cells. Defaults to caulk." );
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
	auto *subdivide_btn = new QPushButton( "Subdivide" );
	auto *close_btn = new QPushButton( "Close" );
	btn_layout->addStretch();
	btn_layout->addWidget( subdivide_btn );
	btn_layout->addSpacing( 8 );
	btn_layout->addWidget( close_btn );
	btn_layout->addStretch();
	form->addRow( btn_widget );

	auto readSettings = [&]() -> Settings {
		Settings s;
		s.axisIndex = axis_combo->currentIndex();
		for ( int i = 0; i < 3; ++i )
			s.divisions[i] = division_spin[i]->value();
		s.gap = gap_spin->value();
		s.texture = texture_edit->text().trimmed().toStdString();
		s.group = group_check->isChecked();
		s.detail = detail_check->isChecked();
		s.selectAfter = select_check->isChecked();
		return s;
	};

	// The wall axis isn't divided; with "thinnest axis" it follows the selection.
	auto refresh = [&](){
		scene::Path path( makeReference( GlobalSceneGraph().root() ) );
		const char* error = nullptr;
		const bool valid = selectedBrush( path, error );
		int axis = axis_combo->currentIndex() - 1;
		if ( valid ) {
			const AABB& b = GlobalSelectionSystem().getBoundsSelected();
			axis = wallAxis( axis_combo->currentIndex() );
			selection_label->setText( QString( "brush %1 x %2 x %3, wall axis %4" )
			                              .arg( int( b.extents[0] * 2 ) ).arg( int( b.extents[1] * 2 ) ).arg( int( b.extents[2] * 2 ) )
			                              .arg( "XYZ"[axis] ) );
		}
		else
			selection_label->setText( "none (select one convex brush)" );
		for ( int i = 0; i < 3; ++i )
			division_spin[i]->setEnabled( i != axis );
		const Settings s = readSettings();
		count_label->setText( QString( "%1 cells" ).arg( axis >= 0 ? cellCount( s, axis ) : s.divisions[0] * s.divisions[1] * s.divisions[2] ) );
	};
	refresh();
	auto *refresh_timer = new QTimer( &dialog );
	refresh_timer->setInterval( 250 );
	QObject::connect( refresh_timer, &QTimer::timeout, refresh );
	refresh_timer->start();
	QObject::connect( axis_combo, QOverload<int>::of( &QComboBox::currentIndexChanged ), refresh );
	for ( int i = 0; i < 3; ++i )
		QObject::connect( division_spin[i], QOverload<int>::of( &QSpinBox::valueChanged ), refresh );

	QObject::connect( subdivide_btn, &QPushButton::clicked, [&](){
		Summary summary;
		std::string error;
		if ( subdivideSelection( readSettings(), summary, error ) ) {
			QString text = QString( "Created %1 chunks, %2 faces." ).arg( summary.chunks ).arg( summary.faces );
			if ( summary.empty > 0 )
				text += QString( " %1 cells missed the brush." ).arg( summary.empty );
			if ( !summary.note.empty() )
				text += " " + QString::fromStdString( summary.note );
			status_label->setText( text );
		}
		else {
			status_label->setText( QString() );
			message( error.c_str(), "Split Brush: 2D Subdivide", EMessageBoxType::Error );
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

} // namespace subdivide_2d

void split_brush::showSubdivide2D(){
	subdivide_2d::showDialog();
}
