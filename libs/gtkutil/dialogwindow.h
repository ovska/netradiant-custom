#pragma once

#include <QDialog>
#include <QEvent>
#include <QWindow>

// Apply one stacking policy to editor dialogs, including dialogs from plugins.
class DialogWindowEventFilter : public QObject
{
protected:
	bool eventFilter( QObject *object, QEvent *event ) override {
		// Polish runs before the first show. Changing window flags after showing
		// a window hides it and can reset its position or interrupt a modal loop.
		if( event->type() == QEvent::Polish ){
			if( auto *window = qobject_cast<QWidget*>( object ); window && window->isWindow()
			 && ( window->windowType() == Qt::Dialog || qobject_cast<QDialog*>( window ) ) ){
				window->setWindowFlag( Qt::WindowStaysOnTopHint );
				if( auto *handle = window->windowHandle() )
					handle->setFlag( Qt::WindowStaysOnTopHint );
			}
		}
		return QObject::eventFilter( object, event );
	}
};
