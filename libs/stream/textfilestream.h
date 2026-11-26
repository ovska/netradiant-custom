/*
   Copyright (C) 2001-2006, William Joseph.
   All Rights Reserved.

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

#pragma once

#include "itextstream.h"
#include <cstdio>
#include <cstring>
#include <memory>

/// \brief A wrapper around a file input stream opened for reading in text mode. Similar to std::ifstream.
class TextFileInputStream : public TextInputStream
{
	FILE* m_file;
public:
	TextFileInputStream( const char* name ){
		m_file = name[0] == '\0' ? 0 : fopen( name, "rt" );
	}
	~TextFileInputStream(){
		if ( !failed() ) {
			fclose( m_file );
		}
	}

	bool failed() const {
		return m_file == 0;
	}

	std::size_t read( char* buffer, std::size_t length ) override {
		return fread( buffer, 1, length, m_file );
	}
};

/// \brief A wrapper around a file input stream opened for writing in text mode. Similar to std::ofstream.
/// Writes are collected in a buffer and passed to the file in large chunks:
/// writers like SimpleTokenWriter emit many tiny pieces, and a locked fwrite() per piece dominates the cost.
class TextFileOutputStream : public TextOutputStream
{
	static constexpr std::size_t c_bufferSize = 1 << 16;
	FILE* m_file;
	std::unique_ptr<char[]> m_buffer;
	std::size_t m_used = 0;

	void flush(){
		if ( m_used != 0 ) {
			fwrite( m_buffer.get(), 1, m_used, m_file );
			m_used = 0;
		}
	}
public:
	TextFileOutputStream( const char* name ){
		m_file = name[0] == '\0' ? 0 : fopen( name, "wt" );
		if ( m_file != 0 ) {
			m_buffer.reset( new char[c_bufferSize] );
		}
	}
	~TextFileOutputStream(){
		if ( !failed() ) {
			flush();
			fclose( m_file );
		}
	}

	bool failed() const {
		return m_file == 0;
	}

	std::size_t write( const char* buffer, std::size_t length ) override {
		if ( length > c_bufferSize - m_used ) {
			flush();
			if ( length >= c_bufferSize ) {
				return fwrite( buffer, 1, length, m_file );
			}
		}
		std::memcpy( m_buffer.get() + m_used, buffer, length );
		m_used += length;
		return length;
	}
};

template<typename T>
inline TextFileOutputStream& operator<<( TextFileOutputStream& ostream, const T& t ){
	return ostream_write( ostream, t );
}
