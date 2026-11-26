#pragma once

#include "terrain_math.h"

#include <map>
#include <utility>
#include <tuple>

using HeightMap   = std::map<std::pair<double, double>, double>;
using WallMap     = std::map<std::pair<double, double>, double>;

// A standard-terrain grid vertex. x/y may be jittered away from the grid's
// exact (rounded) key position when jitter_grid is enabled — z is the height.
struct GridPoint
{
	double x, y, z;
};
using TerrainMap = std::map<std::pair<double, double>, GridPoint>;

struct TunnelMaps
{
	HeightMap floor_map;
	HeightMap ceiling_map;
	WallMap   left_wall_map;
	WallMap   right_wall_map;
	double    step_z;
};

enum class ShapeType {
	Flat    = 0,
	Hill    = 1,
	Crater  = 2,
	Ridge   = 3,
	Volcano = 4,
	Valley  = 5,
	Tunnel  = 6,
	Mesa    = 7,
	Island  = 8,
	Canyon  = 9
};

enum class NoiseType {
	Perlin  = 0,
	Simplex = 1,
	Random  = 2
};

// Direction Ridge / Valley / Canyon / Tunnel run along. Ignored by radially symmetric shapes (Hill, Crater,
// Volcano, Mesa, Island). Canyon follows Valley: the axis is the one the cross-section varies along, so the
// channel itself runs along the other axis. A slope is independent of the axis: standard terrain takes a free
// angle, a tunnel slopes along its own axis.
enum class Axis {
	X = 0,
	Y = 1
};

BrushData make_manual_brush_data( double width, double length, double height );

void adjust_bounds_to_fit_grid( BrushData& target, double step_x, double step_y );

TerrainMap generate_height_map( const BrushData& target, double step_x, double step_y,
                                ShapeType shape_type, double shape_height,
                                double variance, double frequency,
                                NoiseType noise_type, double terrace_step,
                                Axis axis, bool jitter_grid, double grid_step,
                                double slope_height = 0.0, double slope_angle = 0.0 );
// slope_height is the total rise of an optional tilted plane added to any shape, measured across the footprint
// along slope_angle (degrees, 0 = +X, 90 = +Y); 0 disables it.

TunnelMaps generate_tunnel_height_maps( const BrushData& target, double step_x, double step_y,
                                        double cave_height, double slope_height,
                                        double variance, double frequency,
                                        NoiseType noise_type, double terrace_step,
                                        Axis axis, double grid_step );
