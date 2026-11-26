/*
   Copyright (C) 1999-2006 Id Software, Inc. and contributors.
   For a list of contributors, see the accompanying CONTRIBUTORS file.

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
 */

#include "console.h"

#include <ctime>

#include "gtkutil/accelerator.h"
#include "gtkutil/messagebox.h"
#include "stream/stringstream.h"

#include "version.h"
#include "aboutmsg.h"
#include "mainframe.h"

#include <QPlainTextEdit>
#include <QContextMenuEvent>
#include <QMenu>
#include <QApplication>
#include <QClipboard>
#include <QThread>
#include <QTimer>

#include <string>
#include "timer.h"

#ifndef WIN32
#include <unistd.h> // write()
#endif

// handle to the console log file
namespace
{
FILE* g_hLogFile;
}

// called whenever we need to open/close/check the console log file
void Sys_LogFile( bool enable ){
	if ( enable && !g_hLogFile ) {
		// we should be logging and we don't have a log file .. so create it
		if ( string_empty( SettingsPath_get() ) ) {
			return; // cannot open a log file yet
		}
		// open a file to log the console
		// the file handle is g_hLogFile
		// the log file is erased
		const auto name = StringStream( SettingsPath_get(), "radiant.log" );
		g_hLogFile = fopen( name, "w" );
		if ( g_hLogFile != 0 ) {
			globalOutputStream() << "Started logging to " << name << '\n';
			time_t localtime;
			time( &localtime );
			globalOutputStream() << "Today is: " << ctime( &localtime )
			                     << "This is NetRadiant '" RADIANT_VERSION "' compiled " __DATE__ "\n" RADIANT_ABOUTMSG "\n";
		}
		else{
			qt_MessageBox( 0, "Failed to create log file, check write permissions in Radiant directory.\n",
			                "Console logging", EMessageBoxType::Error );
		}
	}
	else if ( !enable && g_hLogFile != 0 ) {
		// we should not be logging but still we have an active logfile .. close it
		time_t localtime;
		time( &localtime );
		globalOutputStream() << "Closing log file at " << ctime( &localtime ) << '\n';
		fclose( g_hLogFile );
		g_hLogFile = 0;
	}
}

QPlainTextEdit* g_console = 0;

class QPlainTextEdit_console : public QPlainTextEdit
{
protected:
	void contextMenuEvent( QContextMenuEvent *event ) override {
		QMenu *menu = createStandardContextMenu();
		connect( menu->addAction( "Copy All" ), &QAction::triggered, [this](){ QApplication::clipboard()->setText( toPlainText() ); } );
		connect( menu->addAction( "Clear" ), &QAction::triggered, this, &QPlainTextEdit::clear );
		menu->exec( event->globalPos() );
		delete menu;
	}
};


QWidget* Console_constructWindow(){
	QPlainTextEdit *text = new QPlainTextEdit_console();
	text->setReadOnly( true );
	text->setUndoRedoEnabled( false );
	text->setMaximumBlockCount( 50000 ); // bound memory and layout cost in long sessions; radiant.log keeps everything
	text->setMinimumHeight( 10 );
	text->setFocusPolicy( Qt::FocusPolicy::NoFocus );

	{
		g_console = text;

		//globalExtendedASCIICharacterSet().print();

		text->connect( text, &QObject::destroyed, [](){ g_console = nullptr; } );
	}

	return text;
}

namespace
{
// console output is coalesced until a newline, so `globalOutputStream() << a << b << '\n'`
// results in a single terminal write and a single widget insertion instead of one per <<
struct PendingConsoleText
{
	std::string text;
	int level = SYS_STD;
	bool flushScheduled = false;
};
PendingConsoleText g_pendingConsole;

// limits event processing while screen updates are disabled (long operations printing a lot)
Timer g_consoleProcessTimer;

void Console_setLevelFormat( int level ){
	QTextCharFormat format = g_console->currentCharFormat();
	switch ( level )
	{
	case SYS_WRN:
	case SYS_ERR:
		{
			const QColor color = level == SYS_WRN? QColor( 255, 127, 0 ) : QColor( 255, 0, 0 );
			if ( !format.hasProperty( QTextFormat::ForegroundBrush ) || format.foreground().color() != color ) {
				format.setForeground( color );
				g_console->setCurrentCharFormat( format );
			}
		}
		break;
	case SYS_STD:
	case SYS_VRB:
	default:
		if ( format.hasProperty( QTextFormat::ForegroundBrush ) ) {
			format.clearForeground();
			g_console->setCurrentCharFormat( format );
		}
		break;
	}
}

void Console_flushPending(){
	if ( g_pendingConsole.text.empty() ) {
		return;
	}
	// take the text out first: processing gui events below may print again
	std::string text;
	text.swap( g_pendingConsole.text );
	const int level = g_pendingConsole.level;
	const bool contains_newline = text.find( '\n' ) != std::string::npos;

#ifndef WIN32
	{  // on linux/macos log also to terminal
		switch ( level )
		{
		case SYS_WRN:
		case SYS_ERR:
			write( 2, text.data(), text.size() );
			break;
		case SYS_STD:
		case SYS_VRB:
		default:
			write( 1, text.data(), text.size() );
			break;
		}
	}
#endif

	if ( g_console != 0 ) {
		g_console->moveCursor( QTextCursor::End ); // must go before setCurrentCharFormat() & insertPlainText()
		Console_setLevelFormat( level );
		g_console->insertPlainText( QString::fromLatin1( text.data(), text.size() ) );

		if ( contains_newline ) {
			g_console->ensureCursorVisible();

			// update console widget if we're doing something time-consuming
			// throttled: pumping the event loop for every printed line makes chatty operations very slow
			if ( !ScreenUpdates_Enabled() && g_console->isVisible() && g_consoleProcessTimer.elapsed_msec() >= 50 ) {
				ScreenUpdates_process();
				g_consoleProcessTimer.start();
			}
		}
	}
}
}

std::size_t Sys_Print( int level, const char* buf, std::size_t length ){
	const bool contains_newline = std::find( buf, buf + length, '\n' ) != buf + length;

	if ( level == SYS_ERR ) {
		Sys_LogFile( true );
	}

	if ( g_hLogFile != 0 ) {
		fwrite( buf, 1, length, g_hLogFile );
		if ( contains_newline ) {
			fflush( g_hLogFile );
		}
	}

	if ( level != SYS_NOCON ) {
		if ( g_pendingConsole.level != level ) {
			Console_flushPending();
			g_pendingConsole.level = level;
		}
		g_pendingConsole.text.append( buf, length );

		if ( contains_newline ) {
			Console_flushPending();
		}
		else if ( !g_pendingConsole.flushScheduled ) {
			// incomplete line: show it once control returns to the event loop, unless completed sooner
			if ( QCoreApplication::instance() != nullptr && QThread::currentThread() == QCoreApplication::instance()->thread() ) {
				g_pendingConsole.flushScheduled = true;
				QTimer::singleShot( 0, [](){
					g_pendingConsole.flushScheduled = false;
					Console_flushPending();
				} );
			}
			else{
				Console_flushPending();
			}
		}
	}
	return length;
}


template<int level>
class SysPrintStream : public TextOutputStream
{
public:
	std::size_t write( const char* buffer, std::size_t length ) override {
		return Sys_Print( level, buffer, length );
	}
};

TextOutputStream& getSysPrintOutputStream(){
	static SysPrintStream<SYS_STD> stream;
	return stream;
}

TextOutputStream& getSysPrintWarningStream(){
	static SysPrintStream<SYS_WRN> stream;
	return stream;
}

TextOutputStream& getSysPrintErrorStream(){
	static SysPrintStream<SYS_ERR> stream;
	return stream;
}
