#include "fracture.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace fracture
{

namespace
{

constexpr double kEps = 1e-3;          // distance tolerance in map units
constexpr double kBig = 1e6;           // half size of the quad a plane is clipped from
constexpr double kMinFaceArea = 0.05;  // faces smaller than this are slivers and get dropped
constexpr double kMinVolume = 0.5;
constexpr double kPi = 3.14159265358979323846;

double length( const Vec3& a ){
	return std::sqrt( dot( a, a ) );
}

Vec3 normalised( const Vec3& a ){
	const double l = length( a );
	return l > 0 ? a * ( 1.0 / l ) : a;
}

// std::uniform_real_distribution is implementation defined; this keeps results identical across platforms.
struct Rng
{
	std::mt19937_64 engine;
	explicit Rng( uint64_t seed ) : engine( seed ){}
	double next(){
		return double( engine() >> 11 ) * ( 1.0 / 9007199254740992.0 );
	}
	double range( double lo, double hi ){
		return lo + ( hi - lo ) * next();
	}
};

double clamp01( double x ){
	return x < 0 ? 0 : x > 1 ? 1 : x;
}

double smoothstep( double t ){
	t = clamp01( t );
	return t * t * ( 3 - 2 * t );
}

double falloffValue( Falloff type, double t ){
	t = clamp01( t );
	switch ( type )
	{
	case Falloff::Linear: return 1 - t;
	case Falloff::Smooth: return 1 - smoothstep( t );
	case Falloff::Sqrt:   return std::sqrt( 1 - t );
	}
	return 0;
}

double polygonArea( const Polygon& poly ){
	Vec3 sum;
	for ( size_t i = 1; i + 1 < poly.size(); ++i )
		sum = sum + cross( poly[i] - poly[0], poly[i + 1] - poly[0] );
	return 0.5 * length( sum );
}

Polygon baseQuad( const Plane& plane ){
	const Vec3 helper = std::fabs( plane.n[0] ) < 0.7 ? Vec3( 1, 0, 0 ) : Vec3( 0, 1, 0 );
	const Vec3 u = normalised( cross( plane.n, helper ) );
	const Vec3 v = cross( plane.n, u );   // u x v == n, so the quad is counter-clockwise seen from outside
	const Vec3 c = plane.n * plane.d;
	return {
		c + u * -kBig + v * -kBig,
		c + u * kBig + v * -kBig,
		c + u * kBig + v * kBig,
		c + u * -kBig + v * kBig,
	};
}

void removeDuplicates( Polygon& poly ){
	Polygon out;
	for ( const Vec3& p : poly )
		if ( out.empty() || length( p - out.back() ) > 1e-5 )
			out.push_back( p );
	while ( out.size() > 1 && length( out.front() - out.back() ) <= 1e-5 )
		out.pop_back();
	poly.swap( out );
}

// Keeps the part of the polygon with dot( n, p ) <= d.
void clipPolygon( const Polygon& in, const Plane& plane, Polygon& out ){
	out.clear();
	const size_t n = in.size();
	if ( n == 0 )
		return;
	std::vector<double> dist( n );
	bool anyOut = false;
	for ( size_t i = 0; i < n; ++i ) {
		dist[i] = dot( plane.n, in[i] ) - plane.d;
		anyOut |= dist[i] > kEps;
	}
	if ( !anyOut ) {
		out = in;
		return;
	}
	for ( size_t i = 0; i < n; ++i ) {
		const size_t j = ( i + 1 ) % n;
		const double da = dist[i], db = dist[j];
		if ( da <= kEps )
			out.push_back( in[i] );
		if ( ( da < -kEps && db > kEps ) || ( da > kEps && db < -kEps ) )
			out.push_back( in[i] + ( in[j] - in[i] ) * ( da / ( da - db ) ) );
	}
	removeDuplicates( out );
}

bool samePlane( const Plane& a, const Plane& b ){
	return dot( a.n, b.n ) > 1 - 1e-9 && std::fabs( a.d - b.d ) < kEps;
}

double volume( const std::vector<Face3>& faces ){
	// Divergence theorem: V = 1/3 * sum( dot( p, vectorArea ) ), vector area from a fan around the first vertex.
	double v = 0;
	for ( const Face3& f : faces ) {
		Vec3 vectorArea;
		for ( size_t i = 1; i + 1 < f.poly.size(); ++i )
			vectorArea = vectorArea + cross( f.poly[i] - f.poly[0], f.poly[i + 1] - f.poly[0] ) * 0.5;
		v += dot( f.poly[0], vectorArea );
	}
	return v / 3.0;
}

// ---------------------------------------------------------------------------
// 2D seed placement. The wall plane is spanned by axes ( a, b ).
// ---------------------------------------------------------------------------

struct P2 {
	double x, y;
};

double dist2( const P2& p, const P2& q ){
	return std::hypot( p.x - q.x, p.y - q.y );
}

struct Footprint {
	std::vector<P2> hull;   // counter-clockwise
	double minX, maxX, minY, maxY, area;
};

double cross2( const P2& o, const P2& p, const P2& q ){
	return ( p.x - o.x ) * ( q.y - o.y ) - ( p.y - o.y ) * ( q.x - o.x );
}

bool makeFootprint( std::vector<P2> pts, Footprint& fp ){
	std::sort( pts.begin(), pts.end(), []( const P2& p, const P2& q ){ return p.x < q.x || ( p.x == q.x && p.y < q.y ); } );
	std::vector<P2> h( 2 * pts.size() );
	size_t k = 0;
	for ( size_t i = 0; i < pts.size(); ++i ) {
		while ( k >= 2 && cross2( h[k - 2], h[k - 1], pts[i] ) <= 1e-9 ) --k;
		h[k++] = pts[i];
	}
	for ( size_t i = pts.size() - 1, t = k + 1; i > 0; --i ) {
		while ( k >= t && cross2( h[k - 2], h[k - 1], pts[i - 1] ) <= 1e-9 ) --k;
		h[k++] = pts[i - 1];
	}
	h.resize( k > 1 ? k - 1 : k );
	if ( h.size() < 3 )
		return false;
	fp.hull = h;
	fp.minX = fp.maxX = h[0].x;
	fp.minY = fp.maxY = h[0].y;
	fp.area = 0;
	for ( size_t i = 0; i < h.size(); ++i ) {
		const P2& p = h[i];
		const P2& q = h[( i + 1 ) % h.size()];
		fp.minX = std::min( fp.minX, p.x ); fp.maxX = std::max( fp.maxX, p.x );
		fp.minY = std::min( fp.minY, p.y ); fp.maxY = std::max( fp.maxY, p.y );
		fp.area += 0.5 * ( p.x * q.y - q.x * p.y );
	}
	return fp.area > 1e-6;
}

bool insideFootprint( const Footprint& fp, const P2& p ){
	for ( size_t i = 0; i < fp.hull.size(); ++i )
		if ( cross2( fp.hull[i], fp.hull[( i + 1 ) % fp.hull.size()], p ) < 0 )
			return false;
	return true;
}

struct Density {
	P2 center;
	double radius, atCenter, atEdge;
	double spacing( const P2& p ) const {
		const double s = smoothstep( dist2( p, center ) / radius );
		return atCenter + ( atEdge - atCenter ) * s;
	}
};

// Dart throwing with a position dependent minimum spacing, scaled by \p k.
std::vector<P2> dartThrow( const Footprint& fp, const Density& density, double k, int count, uint32_t seed ){
	Rng rng( seed );
	std::vector<P2> pts;
	std::vector<double> spacing;
	const int maxAttempts = 40 * count + 400;
	for ( int attempt = 0; attempt < maxAttempts && int( pts.size() ) < count; ++attempt ) {
		const P2 p{ rng.range( fp.minX, fp.maxX ), rng.range( fp.minY, fp.maxY ) };
		if ( !insideFootprint( fp, p ) )
			continue;
		const double sp = density.spacing( p ) * k;
		bool ok = true;
		for ( size_t i = 0; i < pts.size() && ok; ++i )
			ok = dist2( p, pts[i] ) >= 0.5 * ( sp + spacing[i] );
		if ( ok ) {
			pts.push_back( p );
			spacing.push_back( sp );
		}
	}
	return pts;
}

// Finds the largest spacing scale that still places \p count seeds, so the requested chunk count is
// honoured while the density gradient is kept.
std::vector<P2> placeSeeds( const Footprint& fp, const Density& density, int count, uint32_t seed ){
	const double base = std::sqrt( fp.area / count );
	const double minRel = std::min( density.atCenter, density.atEdge );
	double lo = 0, hi = 4 * base / minRel;
	if ( int( dartThrow( fp, density, hi, count, seed ).size() ) == count )
		return dartThrow( fp, density, hi, count, seed );
	for ( int i = 0; i < 14; ++i ) {
		const double mid = 0.5 * ( lo + hi );
		if ( int( dartThrow( fp, density, mid, count, seed ).size() ) == count )
			lo = mid;
		else
			hi = mid;
	}
	return dartThrow( fp, density, lo, count, seed );
}

// One Lloyd pass: every seed moves to the centroid of its Voronoi cell inside the footprint.
void lloydPass( const Footprint& fp, std::vector<P2>& seeds ){
	Polygon footprint;
	for ( const P2& p : fp.hull )
		footprint.push_back( Vec3( p.x, p.y, 0 ) );
	std::vector<P2> moved = seeds;
	Polygon poly, tmp;
	for ( size_t i = 0; i < seeds.size(); ++i ) {
		poly = footprint;
		for ( size_t j = 0; j < seeds.size() && poly.size() >= 3; ++j ) {
			if ( j == i )
				continue;
			const double dx = seeds[j].x - seeds[i].x, dy = seeds[j].y - seeds[i].y;
			const double len = std::hypot( dx, dy );
			if ( len < 1e-9 )
				continue;
			Plane bisector;
			bisector.n = Vec3( dx / len, dy / len, 0 );
			bisector.d = bisector.n[0] * ( seeds[i].x + seeds[j].x ) * 0.5 + bisector.n[1] * ( seeds[i].y + seeds[j].y ) * 0.5;
			clipPolygon( poly, bisector, tmp );
			poly.swap( tmp );
		}
		if ( poly.size() < 3 )
			continue;
		double area = 0, cx = 0, cy = 0;
		for ( size_t k = 0; k < poly.size(); ++k ) {
			const Vec3& p = poly[k];
			const Vec3& q = poly[( k + 1 ) % poly.size()];
			const double c = p[0] * q[1] - q[0] * p[1];
			area += c;
			cx += ( p[0] + q[0] ) * c;
			cy += ( p[1] + q[1] ) * c;
		}
		if ( std::fabs( area ) < 1e-9 )
			continue;
		moved[i] = P2{ cx / ( 3 * area ), cy / ( 3 * area ) };
	}
	seeds = moved;
}

// ---------------------------------------------------------------------------
// 3D cells
// ---------------------------------------------------------------------------

struct BuiltCell {
	std::vector<Plane> planes;
	std::vector<int> labels;   // per plane: index into the input planes, -1 for bisectors
	std::vector<Face3> faces;
};

// Drops the planes that have no face, remapping face plane indices.
void compact( BuiltCell& c ){
	std::vector<int> remap( c.planes.size(), -1 );
	std::vector<Plane> planes;
	std::vector<int> labels;
	for ( Face3& f : c.faces ) {
		if ( remap[f.plane] < 0 ) {
			remap[f.plane] = int( planes.size() );
			planes.push_back( c.planes[f.plane] );
			labels.push_back( c.labels[f.plane] );
		}
		f.plane = remap[f.plane];
	}
	c.planes.swap( planes );
	c.labels.swap( labels );
}

struct CellContext {
	int axis, a, b;   // axis is -1 when the seeds are fully three dimensional; a, b span the wall plane otherwise
	std::vector<Vec3> seeds;
	std::vector<std::vector<int>> neighbours;   // per seed, nearest first
};

// Distance between two seeds. For wall (2D) fracturing the wall axis is ignored, since bisectors are parallel to it.
double separation( const CellContext& ctx, const Vec3& p, const Vec3& q ){
	Vec3 d = q - p;
	if ( ctx.axis >= 0 )
		d[ctx.axis] = 0;
	return length( d );
}

void sortNeighbours( CellContext& ctx ){
	const int n = int( ctx.seeds.size() );
	ctx.neighbours.assign( n, {} );
	for ( int i = 0; i < n; ++i ) {
		std::vector<std::pair<double, int>> sorted;
		for ( int j = 0; j < n; ++j )
			if ( j != i )
				sorted.push_back( { separation( ctx, ctx.seeds[i], ctx.seeds[j] ), j } );
		std::sort( sorted.begin(), sorted.end() );
		for ( const auto& entry : sorted )
			ctx.neighbours[i].push_back( entry.second );
	}
}

bool buildCell( const CellContext& ctx, int seed, const std::vector<Plane>& base, BuiltCell& cell ){
	cell.planes = base;
	cell.labels.resize( base.size() );
	for ( size_t i = 0; i < base.size(); ++i )
		cell.labels[i] = int( i );
	if ( !buildFaces( cell.planes, cell.faces ) )
		return false;
	compact( cell );

	const Vec3 s = ctx.seeds[seed];
	for ( int other : ctx.neighbours[seed] ) {
		Vec3 delta = ctx.seeds[other] - s;
		if ( ctx.axis >= 0 )
			delta[ctx.axis] = 0;
		const double len = length( delta );
		if ( len < 1e-6 )
			continue;

		double reach = 0;
		for ( const Face3& f : cell.faces )
			for ( const Vec3& v : f.poly )
				reach = std::max( reach, separation( ctx, s, v ) );
		if ( 0.5 * len > reach + kEps )
			break;   // neighbours are sorted by distance: none of the remaining ones can cut the cell

		Plane bisector;
		bisector.n = delta * ( 1.0 / len );
		bisector.d = dot( bisector.n, ( s + ctx.seeds[other] ) * 0.5 );

		bool cuts = false;
		for ( const Face3& f : cell.faces )
			for ( const Vec3& v : f.poly )
				cuts |= dot( bisector.n, v ) - bisector.d > kEps;
		if ( !cuts )
			continue;

		cell.planes.push_back( bisector );
		cell.labels.push_back( -1 );
		if ( !buildFaces( cell.planes, cell.faces ) )
			return false;
		compact( cell );
	}
	return volume( cell.faces ) > kMinVolume;
}

double extentAlong( const BuiltCell& cell, const Vec3& dir ){
	double lo = 1e300, hi = -1e300;
	for ( const Face3& f : cell.faces )
		for ( const Vec3& v : f.poly ) {
			const double x = dot( v, dir );
			lo = std::min( lo, x );
			hi = std::max( hi, x );
		}
	return hi - lo;
}

// The original face best facing \p dir, or -1 if none faces it closely enough.
int findFront( const BuiltCell& cell, const Vec3& dir ){
	int best = -1;
	double bestDot = 0.5;
	for ( size_t i = 0; i < cell.faces.size(); ++i ) {
		if ( cell.labels[cell.faces[i].plane] < 0 )
			continue;
		const double d = dot( cell.planes[cell.faces[i].plane].n, dir );
		if ( d > bestDot ) {
			bestDot = d;
			best = int( i );
		}
	}
	return best;
}

Cell toCell( const BuiltCell& built, int seed, int frontLabel, bool offset ){
	Cell cell;
	cell.seed = seed;
	cell.offset = offset;
	for ( const Face3& f : built.faces ) {
		cell.faces.push_back( { built.labels[f.plane], built.planes[f.plane], f.poly } );
		if ( frontLabel >= 0 && built.labels[f.plane] == frontLabel )
			cell.frontFace = int( cell.faces.size() ) - 1;
	}
	return cell;
}

} // namespace

Plane planeFromPoints( const Vec3& p0, const Vec3& p1, const Vec3& p2 ){
	Plane plane;
	plane.n = normalised( cross( p2 - p0, p1 - p0 ) );
	plane.d = dot( p0, plane.n );
	return plane;
}

bool polygonPlanePoints( const Polygon& poly, Vec3& p0, Vec3& p1, Vec3& p2 ){
	const size_t n = poly.size();
	if ( n < 3 )
		return false;
	// Largest triangle spans the face best, which keeps the plane well conditioned after Radiant's own rounding.
	double best = -1;
	size_t bi = 0, bj = 1, bk = 2;
	for ( size_t i = 0; i < n; ++i )
		for ( size_t j = i + 1; j < n; ++j )
			for ( size_t k = j + 1; k < n; ++k ) {
				const double area = length( cross( poly[j] - poly[i], poly[k] - poly[i] ) );
				if ( area > best ) {
					best = area;
					bi = i; bj = j; bk = k;
				}
			}
	if ( best < 1e-6 )
		return false;
	// poly is counter-clockwise about the outward normal; Radiant wants the reverse order.
	p0 = poly[bi];
	p1 = poly[bk];
	p2 = poly[bj];
	return true;
}

bool buildFaces( const std::vector<Plane>& planes, std::vector<Face3>& out ){
	out.clear();
	Polygon tmp;
	for ( size_t i = 0; i < planes.size(); ++i ) {
		Polygon poly = baseQuad( planes[i] );
		bool dropped = false;
		for ( size_t j = 0; j < planes.size() && !dropped; ++j ) {
			if ( j == i )
				continue;
			if ( samePlane( planes[i], planes[j] ) ) {
				dropped = j < i;   // keep a single face for duplicated planes
				continue;
			}
			clipPolygon( poly, planes[j], tmp );
			poly.swap( tmp );
			dropped = poly.size() < 3;
		}
		if ( !dropped && poly.size() >= 3 && polygonArea( poly ) >= kMinFaceArea )
			out.push_back( { int( i ), poly } );
	}
	return out.size() >= 4;
}

bool fractureBrush( const std::vector<Plane>& planes, const Params& params, Result& result, const char*& error ){
	result = Result();
	error = nullptr;
	if ( params.axis < 0 || params.axis > 2 || params.count < 1 ) {
		error = "Invalid fracture parameters.";
		return false;
	}

	std::vector<Face3> brushFaces;
	if ( !buildFaces( planes, brushFaces ) ) {
		error = "The selected brush has no valid volume.";
		return false;
	}

	CellContext ctx;
	ctx.axis = params.axis;
	ctx.a = ( params.axis + 1 ) % 3;
	ctx.b = ( params.axis + 2 ) % 3;

	std::vector<P2> projected;
	for ( const Face3& f : brushFaces )
		for ( const Vec3& v : f.poly )
			projected.push_back( P2{ v[ctx.a], v[ctx.b] } );
	Footprint footprint;
	if ( !makeFootprint( projected, footprint ) ) {
		error = "The brush is degenerate when seen along the wall axis.";
		return false;
	}

	const P2 center{ params.center[ctx.a], params.center[ctx.b] };
	double radius = params.radius;
	if ( radius <= 0 )
		for ( const P2& p : footprint.hull )
			radius = std::max( radius, dist2( p, center ) );
	if ( radius < 1e-3 )
		radius = 1;
	result.radius = radius;

	Density density;
	density.center = center;
	density.radius = radius;
	density.atCenter = std::max( params.spacingCenter, 0.01 );
	density.atEdge = std::max( params.spacingEdge, 0.01 );

	std::vector<P2> seeds2d = placeSeeds( footprint, density, params.count, params.randomSeed );
	for ( int i = 0; i < params.lloyd; ++i )
		lloydPass( footprint, seeds2d );
	result.seedsRequested = params.count;
	result.seedsPlaced = int( seeds2d.size() );
	if ( seeds2d.empty() ) {
		error = "Could not place any seed points.";
		return false;
	}

	const int n = int( seeds2d.size() );
	for ( const P2& p : seeds2d ) {
		Vec3 seed;
		seed[ctx.a] = p.x;
		seed[ctx.b] = p.y;
		seed[ctx.axis] = params.center[ctx.axis];
		ctx.seeds.push_back( seed );
	}
	sortNeighbours( ctx );

	Vec3 sideDir;
	sideDir[ctx.axis] = params.side < 0 ? -1 : 1;
	const double jitterAmount = clamp01( params.jitter );
	const bool wantsOffset = params.amplitude > 0 || params.tiltDegrees > 0;
	Rng offsetRng( uint64_t( params.randomSeed ) * 2654435761u + 12345u );

	for ( int i = 0; i < n; ++i ) {
		// Drawn for every seed, whether or not it is skipped, so one chunk's result doesn't depend on its neighbours.
		const double jitterDraw = offsetRng.range( -1, 1 );
		const double tiltDraw = offsetRng.next();
		const double tiltAngle = offsetRng.next() * 2 * kPi;

		const P2& s = seeds2d[i];
		const double distToCenter = dist2( s, center );
		if ( params.holeRadius > 0 && distToCenter < params.holeRadius ) {
			++result.skippedHole;
			continue;
		}

		BuiltCell base;
		if ( !buildCell( ctx, i, planes, base ) ) {
			++result.skippedEmpty;
			continue;
		}
		const int frontIndex = findFront( base, sideDir );
		const int frontLabel = frontIndex < 0 ? -1 : base.labels[base.faces[frontIndex].plane];

		if ( !wantsOffset || frontLabel < 0 ) {
			result.cells.push_back( toCell( base, i, frontLabel, false ) );
			continue;
		}

		const double amount = params.amplitude * falloffValue( params.falloff, distToCenter / radius )
		                    * ( 1 + jitterAmount * jitterDraw ) * ( params.bulge ? 1 : -1 );
		const double tilt = params.tiltDegrees * kPi / 180.0 * tiltDraw;
		const double required = std::min( params.minThickness, extentAlong( base, sideDir ) );

		// The front plane is moved along its own normal at the seed position, then tilted about that point.
		const Plane& front = planes[frontLabel];
		Vec3 onSeedLine;
		onSeedLine[ctx.a] = s.x;
		onSeedLine[ctx.b] = s.y;
		onSeedLine[ctx.axis] = params.center[ctx.axis];
		const double along = ( front.d - dot( front.n, onSeedLine ) ) / dot( front.n, sideDir );
		const Vec3 anchor = onSeedLine + sideDir * along;

		Vec3 tiltDir;
		tiltDir[ctx.a] = std::cos( tiltAngle );
		tiltDir[ctx.b] = std::sin( tiltAngle );
		tiltDir = normalised( tiltDir - front.n * dot( tiltDir, front.n ) );

		BuiltCell moved;
		auto attempt = [&]( double k ) -> bool {
			Plane p;
			const Vec3 q = anchor + front.n * ( amount * k );
			p.n = normalised( front.n + tiltDir * std::tan( tilt * k ) );
			p.d = dot( p.n, q );
			std::vector<Plane> modified = planes;
			modified[frontLabel] = p;
			return buildCell( ctx, i, modified, moved ) && extentAlong( moved, sideDir ) >= required - 1e-6;
		};

		double k = 1;
		if ( !attempt( 1 ) ) {
			// Largest scale of the offset that still leaves the chunk thick enough.
			double lo = 0, hi = 1;
			for ( int it = 0; it < 12; ++it ) {
				const double mid = 0.5 * ( lo + hi );
				( attempt( mid ) ? lo : hi ) = mid;
			}
			k = lo;
			if ( k > 0 && !attempt( k ) )
				k = 0;
		}
		if ( k > 0 ) {
			const int idx = findFront( moved, sideDir );
			result.cells.push_back( toCell( moved, i, idx < 0 ? -1 : moved.labels[moved.faces[idx].plane], true ) );
		}
		else
			result.cells.push_back( toCell( base, i, frontLabel, false ) );
	}

	if ( result.cells.empty() ) {
		error = "Every chunk was empty or removed.";
		return false;
	}
	return true;
}

// ---------------------------------------------------------------------------
// Full 3D
// ---------------------------------------------------------------------------

namespace
{

bool insideBrush( const std::vector<Plane>& planes, const Vec3& p ){
	for ( const Plane& plane : planes )
		if ( dot( plane.n, p ) - plane.d > 0 )
			return false;
	return true;
}

struct Density3 {
	Vec3 center;
	double radius, atCenter, atEdge;
	double spacing( const Vec3& p ) const {
		const double s = smoothstep( length( p - center ) / radius );
		return atCenter + ( atEdge - atCenter ) * s;
	}
};

struct Box {
	Vec3 lo, hi;
};

std::vector<Vec3> dartThrow3D( const std::vector<Plane>& planes, const Box& box, const Density3& density,
                               double k, int count, uint32_t seed ){
	Rng rng( seed );
	std::vector<Vec3> pts;
	std::vector<double> spacing;
	const int maxAttempts = 60 * count + 600;
	for ( int attempt = 0; attempt < maxAttempts && int( pts.size() ) < count; ++attempt ) {
		const Vec3 p( rng.range( box.lo[0], box.hi[0] ), rng.range( box.lo[1], box.hi[1] ), rng.range( box.lo[2], box.hi[2] ) );
		if ( !insideBrush( planes, p ) )
			continue;
		const double sp = density.spacing( p ) * k;
		bool ok = true;
		for ( size_t i = 0; i < pts.size() && ok; ++i )
			ok = length( p - pts[i] ) >= 0.5 * ( sp + spacing[i] );
		if ( ok ) {
			pts.push_back( p );
			spacing.push_back( sp );
		}
	}
	return pts;
}

std::vector<Vec3> placeSeeds3D( const std::vector<Plane>& planes, const Box& box, double brushVolume,
                                const Density3& density, int count, uint32_t seed ){
	const double base = std::cbrt( brushVolume / count );
	const double minRel = std::min( density.atCenter, density.atEdge );
	double lo = 0, hi = 3 * base / minRel;
	std::vector<Vec3> top = dartThrow3D( planes, box, density, hi, count, seed );
	if ( int( top.size() ) == count )
		return top;
	for ( int i = 0; i < 14; ++i ) {
		const double mid = 0.5 * ( lo + hi );
		if ( int( dartThrow3D( planes, box, density, mid, count, seed ).size() ) == count )
			lo = mid;
		else
			hi = mid;
	}
	return dartThrow3D( planes, box, density, lo, count, seed );
}

// Volume weighted centroid of a convex cell, from tetrahedra against \p ref.
bool centroid( const BuiltCell& cell, const Vec3& ref, Vec3& out ){
	double total = 0;
	Vec3 sum;
	for ( const Face3& f : cell.faces )
		for ( size_t i = 1; i + 1 < f.poly.size(); ++i ) {
			const Vec3 a = f.poly[0] - ref, b = f.poly[i] - ref, c = f.poly[i + 1] - ref;
			const double v = dot( a, cross( b, c ) ) / 6.0;
			total += v;
			sum = sum + ( a + b + c ) * ( v / 4.0 );
		}
	if ( total < kMinVolume )
		return false;
	out = ref + sum * ( 1.0 / total );
	return true;
}

} // namespace

bool fractureBrush3D( const std::vector<Plane>& planes, const Params3D& params, Result& result, const char*& error ){
	result = Result();
	error = nullptr;
	if ( params.count < 1 ) {
		error = "Invalid fracture parameters.";
		return false;
	}

	std::vector<Face3> brushFaces;
	if ( !buildFaces( planes, brushFaces ) ) {
		error = "The selected brush has no valid volume.";
		return false;
	}
	Box box{ brushFaces[0].poly[0], brushFaces[0].poly[0] };
	for ( const Face3& f : brushFaces )
		for ( const Vec3& v : f.poly )
			for ( int i = 0; i < 3; ++i ) {
				box.lo[i] = std::min( box.lo[i], v[i] );
				box.hi[i] = std::max( box.hi[i], v[i] );
			}
	const double brushVolume = volume( brushFaces );

	Density3 density;
	density.center = params.origin;
	density.radius = params.radius;
	if ( density.radius <= 0 )
		for ( const Face3& f : brushFaces )
			for ( const Vec3& v : f.poly )
				density.radius = std::max( density.radius, length( v - params.origin ) );
	if ( density.radius < 1e-3 )
		density.radius = 1;
	result.radius = density.radius;
	if ( params.distribution == Distribution::Uniform ) {
		density.atCenter = density.atEdge = 1;
	}
	else {
		density.atCenter = std::max( params.spacingCenter, 0.01 );
		density.atEdge = std::max( params.spacingEdge, 0.01 );
	}

	CellContext ctx;
	ctx.axis = -1;
	ctx.a = ctx.b = 0;
	ctx.seeds = placeSeeds3D( planes, box, brushVolume, density, params.count, params.randomSeed );
	result.seedsRequested = params.count;
	result.seedsPlaced = int( ctx.seeds.size() );
	if ( ctx.seeds.empty() ) {
		error = "Could not place any seed points.";
		return false;
	}

	// Lloyd: every seed moves to the centroid of its own cell. The cell is part of the brush, so the centroid is too.
	for ( int pass = 0; pass < params.lloyd; ++pass ) {
		sortNeighbours( ctx );
		std::vector<Vec3> moved = ctx.seeds;
		BuiltCell cell;
		for ( size_t i = 0; i < ctx.seeds.size(); ++i ) {
			Vec3 c;
			if ( buildCell( ctx, int( i ), planes, cell ) && centroid( cell, ctx.seeds[i], c ) )
				moved[i] = c;
		}
		ctx.seeds = moved;
	}
	sortNeighbours( ctx );

	for ( int i = 0; i < int( ctx.seeds.size() ); ++i ) {
		BuiltCell cell;
		if ( !buildCell( ctx, i, planes, cell ) ) {
			++result.skippedEmpty;
			continue;
		}
		if ( params.gap > 0 ) {
			// Inset only the planes shared with neighbouring cells; the brush's own faces stay where they are.
			for ( size_t k = 0; k < cell.planes.size(); ++k )
				if ( cell.labels[k] < 0 )
					cell.planes[k].d -= params.gap;
			if ( !buildFaces( cell.planes, cell.faces ) ) {
				++result.skippedEmpty;
				continue;
			}
			compact( cell );
			if ( volume( cell.faces ) <= kMinVolume ) {
				++result.skippedEmpty;
				continue;
			}
		}
		result.cells.push_back( toCell( cell, i, -1, false ) );
	}

	if ( result.cells.empty() ) {
		error = "Every chunk was empty (is the gap larger than the chunks?).";
		return false;
	}
	return true;
}

// ---------------------------------------------------------------------------
// Subdivide
// ---------------------------------------------------------------------------

bool subdivideBrush( const std::vector<Plane>& planes, const SubdivideParams& params, Result& result, const char*& error ){
	result = Result();
	error = nullptr;
	if ( params.axis < 0 || params.axis > 2 ) {
		error = "Invalid wall axis.";
		return false;
	}

	std::vector<Face3> brushFaces;
	if ( !buildFaces( planes, brushFaces ) ) {
		error = "The selected brush has no valid volume.";
		return false;
	}
	double lo[3], hi[3];
	for ( int i = 0; i < 3; ++i )
		lo[i] = hi[i] = brushFaces[0].poly[0][i];
	for ( const Face3& f : brushFaces )
		for ( const Vec3& v : f.poly )
			for ( int i = 0; i < 3; ++i ) {
				lo[i] = std::min( lo[i], v[i] );
				hi[i] = std::max( hi[i], v[i] );
			}

	const int a = ( params.axis + 1 ) % 3, b = ( params.axis + 2 ) % 3;
	const int na = std::max( params.divisions[a], 1 ), nb = std::max( params.divisions[b], 1 );
	if ( na * nb > 4096 ) {
		error = "Too many cells (the limit is 4096).";
		return false;
	}
	result.seedsRequested = na * nb;

	auto cut = [&]( int axis, double position, bool keepBelow ){
		Plane plane;
		plane.n[axis] = keepBelow ? 1 : -1;
		plane.d = keepBelow ? position : -position;
		return plane;
	};

	for ( int i = 0; i < na; ++i )
		for ( int j = 0; j < nb; ++j ) {
			BuiltCell cell;
			cell.planes = planes;
			for ( size_t k = 0; k < planes.size(); ++k )
				cell.labels.push_back( int( k ) );
			// Only the cuts between neighbouring cells are added; the outermost cells run out to the brush's own faces.
			auto addCut = [&]( int axis, int index, int count, double min, double max ){
				if ( index > 0 ) {
					cell.planes.push_back( cut( axis, min + ( max - min ) * index / count, false ) );
					cell.labels.push_back( -1 );
				}
				if ( index < count - 1 ) {
					cell.planes.push_back( cut( axis, min + ( max - min ) * ( index + 1 ) / count, true ) );
					cell.labels.push_back( -1 );
				}
			};
			addCut( a, i, na, lo[a], hi[a] );
			addCut( b, j, nb, lo[b], hi[b] );

			if ( !buildFaces( cell.planes, cell.faces ) ) {
				++result.skippedEmpty;
				continue;
			}
			compact( cell );
			if ( params.gap > 0 ) {
				for ( size_t k = 0; k < cell.planes.size(); ++k )
					if ( cell.labels[k] < 0 )
						cell.planes[k].d -= params.gap;
				if ( !buildFaces( cell.planes, cell.faces ) ) {
					++result.skippedEmpty;
					continue;
				}
				compact( cell );
			}
			if ( volume( cell.faces ) <= kMinVolume ) {
				++result.skippedEmpty;
				continue;
			}
			result.cells.push_back( toCell( cell, i * nb + j, -1, false ) );
		}

	result.seedsPlaced = int( result.cells.size() );
	if ( result.cells.empty() ) {
		error = "Every cell was empty.";
		return false;
	}
	return true;
}

} // namespace fracture
