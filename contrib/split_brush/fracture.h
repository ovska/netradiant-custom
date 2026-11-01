// Pure geometry for the Voronoi fracture plugin. No Radiant dependencies, so it
// can be unit-tested standalone.
#pragma once

#include <cstdint>
#include <vector>

namespace fracture
{

struct Vec3 {
	double v[3] = { 0, 0, 0 };
	Vec3() = default;
	Vec3( double x, double y, double z ) : v{ x, y, z } {}
	double& operator[]( int i ){ return v[i]; }
	double operator[]( int i ) const { return v[i]; }
};

inline Vec3 operator+( const Vec3& a, const Vec3& b ){ return { a[0] + b[0], a[1] + b[1], a[2] + b[2] }; }
inline Vec3 operator-( const Vec3& a, const Vec3& b ){ return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
inline Vec3 operator*( const Vec3& a, double s ){ return { a[0] * s, a[1] * s, a[2] * s }; }
inline double dot( const Vec3& a, const Vec3& b ){ return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross( const Vec3& a, const Vec3& b ){
	return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

/// Points inside the brush satisfy dot( n, p ) <= d (Radiant's outward-normal convention).
struct Plane {
	Vec3 n;
	double d = 0;
};

using Polygon = std::vector<Vec3>;   ///< counter-clockwise when viewed from outside (against the plane normal)

/// Builds a plane from three points the way Radiant does: n = norm( ( p2 - p0 ) x ( p1 - p0 ) ).
Plane planeFromPoints( const Vec3& p0, const Vec3& p1, const Vec3& p2 );

/// Picks three well separated vertices of \p poly (counter-clockwise, outward normal) and returns them
/// in the order Radiant's plane-from-points expects, so the plane normal points outward.
bool polygonPlanePoints( const Polygon& poly, Vec3& p0, Vec3& p1, Vec3& p2 );

enum class Falloff { Linear, Smooth, Sqrt };

struct Params {
	int axis = 1;               ///< wall normal axis, 0..2
	int side = 1;               ///< +1 / -1: which side along the axis is the front
	int count = 30;             ///< number of seeds (chunks)
	Vec3 center;                ///< density / offset centre; only the two in-wall-plane components are used
	double spacingCenter = 1.0; ///< relative minimum seed spacing at the centre
	double spacingEdge = 3.0;   ///< relative minimum seed spacing at the effect radius
	double radius = 0;          ///< effect radius, 0 = reach the farthest corner of the brush
	int lloyd = 0;              ///< relaxation passes
	uint32_t randomSeed = 1;

	double amplitude = 0;       ///< front face offset at the centre, always >= 0
	bool bulge = false;         ///< true: front face moves outwards, false: inwards (crater)
	double jitter = 0;          ///< 0..1, random +-fraction of the offset
	Falloff falloff = Falloff::Smooth;
	double tiltDegrees = 0;     ///< max random tilt of the front face
	double minThickness = 8;    ///< offsets are reduced so the chunk stays at least this thick

	double holeRadius = 0;      ///< > 0: drop chunks whose seed lies within this radius of the centre
};

struct CellFace {
	int source;      ///< index into the input planes, or -1 for a Voronoi bisector face
	Plane plane;
	Polygon poly;
};

struct Cell {
	int seed = -1;
	std::vector<CellFace> faces;
	bool offset = false;   ///< front face was moved or tilted
	int frontFace = -1;    ///< index into faces of the front face if there is one
};

struct Result {
	std::vector<Cell> cells;
	double radius = 0;       ///< effective effect radius used
	int seedsRequested = 0;
	int seedsPlaced = 0;
	int skippedEmpty = 0;
	int skippedHole = 0;
};

/// Convex polyhedron faces for a plane set (redundant planes get no face). Returns false for an unbounded / empty set.
struct Face3 {
	int plane;
	Polygon poly;
};
bool buildFaces( const std::vector<Plane>& planes, std::vector<Face3>& out );

/// Fractures the convex brush bounded by \p planes. Returns false (with \p error set) if the input is unusable.
bool fractureBrush( const std::vector<Plane>& planes, const Params& params, Result& result, const char*& error );

// ---------------------------------------------------------------------------
// Full 3D Voronoi: seeds fill the volume of the brush, cells are arbitrary convex shards.
// ---------------------------------------------------------------------------

enum class Distribution { Uniform, OriginWeighted };

struct Params3D {
	int count = 30;
	Distribution distribution = Distribution::OriginWeighted;
	Vec3 origin;                ///< centre of the density gradient (OriginWeighted only)
	double spacingCenter = 1.0; ///< relative minimum seed spacing at the origin
	double spacingEdge = 3.0;   ///< relative minimum seed spacing at the effect radius
	double radius = 0;          ///< effect radius, 0 = reach the farthest corner of the brush
	int lloyd = 0;              ///< relaxation passes (Uniform and OriginWeighted)
	uint32_t randomSeed = 1;
	double gap = 0;             ///< every cell is pulled in by this much from each neighbouring cell; outer faces stay put
};

/// Cell faces come back with source = index into \p planes, or -1 for the new cut faces. Cell::offset / frontFace are unused.
bool fractureBrush3D( const std::vector<Plane>& planes, const Params3D& params, Result& result, const char*& error );

// ---------------------------------------------------------------------------
// Regular subdivision into a grid of prisms along a wall axis.
// ---------------------------------------------------------------------------

struct SubdivideParams {
	int axis = 1;               ///< wall axis: cells are prisms along it, so it is never divided
	int divisions[3] = { 1, 1, 1 };   ///< cells along each axis (the wall axis entry is ignored)
	double gap = 0;             ///< every cell is pulled in by this much from each neighbouring cell; outer faces stay put
};

/// Splits the convex brush into an even grid over the bounds of its footprint. Cells that miss the brush are dropped.
/// Face sources / labels are the same as for the other fracture calls.
bool subdivideBrush( const std::vector<Plane>& planes, const SubdivideParams& params, Result& result, const char*& error );

} // namespace fracture
