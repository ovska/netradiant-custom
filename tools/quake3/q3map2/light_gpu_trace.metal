/* -------------------------------------------------------------------------------

   q3map2 -gpu on Metal: light_gpu_trace.comp (the Vulkan shader) in the Metal shading language

   the same kernels and tests as the Vulkan shader; the differences: Apple GPUs have no doubles,
   so the CPU's double sqrt / division / plane distances are float ones here, and the shader's
   globals (the ray, the push constants) live in a context passed to every function (cx).
   compiled at run time by light_gpu_metal.mm. the structs here match light_gpu.h.

   ------------------------------------------------------------------------------- */

#include <metal_stdlib>
#pragma METAL fp contract(off)              /* the CPU's float math, without fused multiply-adds */
using namespace metal;
using namespace raytracing;

struct Ray { float4 originInhibit; float4 endDistance; float4 directionRecv; float4 colorSky; int4 misc; };
struct Hit { float4 hitDepth; float4 color; uint4 misc; };
struct Tri { float4 v0Info; float4 edge1Path; float4 edge2PathLength; float4 st01; float4 st2Item; };
struct Info { int4 a; int4 b; };
struct Node { float4 plane; int4 misc; };

/* gathers (dirt, floodlight): the GPU makes the rays of each sample from a set of tangent space vectors */
struct Sample { float4 origin; float4 normal; float4 right; float4 up; };
struct RayValue { float value; uint flags; uint pad, pad1; };
struct GatherOut { float gather; uint flags; };
struct Params
{
	device const Sample *samples;
	device const float4 *vectors;
	device RayValue *values;
	device GatherOut *outs;
	uint numSamples;
	uint numVectors;
	uint mode;                                  /* GATHER_* */
	float rayLength;
	float inhibitRadius;
	int recvShadows;
	int numSurfaces;
	uint rayFlags;                              /* GPU_RAY_IN_GRID, GPU_RAY_NO_SURFACES */
	uint translucentFlag;                       /* C_TRANSLUCENT */
	float ooDepth;                              /* dirt: 1 / dirtDepth */
};

/* light_t */
struct Light { float4 originType; float4 normalDist; float4 colorPhotons; float4 p1; float4 p2; int4 misc; };
/* GpuJobLight */
struct JobLight { int4 a; int4 b; int4 c; int4 d; };
struct Luxel { float4 originCluster; float4 normal; };
struct BspNode { int planeNum; int child0; int child1; int pad; };
struct BspLeaf { int cluster; int firstBrush; int numBrushes; int pad; };

struct World
{
	device const BspNode *nodes;
	device const float4 *planes;
	device const BspLeaf *leafs;
	device const int *leafBrushes;
	device const int2 *brushes;                 /* firstSide, numSides */
	device const int *sides;                    /* plane numbers */
	device const uint *opaque;                  /* per brush: 1 = opaque */
	device const uint *vis;                     /* bspVisBytes, 4 per uint */
	int hasVis;
	int leafBytes;
	int numOpaque;
	int pad;
};

struct Job
{
	device const Luxel *luxels;
	device float4 *tmp;
	device float4 *sub;                         /* supersampling: luxels subsampled ahead (FLAG_CANDIDATE) */
	device uint *flags;
	device float4 *outs;
	device const JobLight *jobLights;
	device const int *lightClusters;
	device const Light *lights;
	device const float4 *windings;
	device uint *counters;                      /* see light_gpu_trace.comp */
	device const int4 *items;                   /* job light, tile x, y: the initial pass and the stamps, a workgroup each */
	device uint2 *candidates;                   /* tmp index, job light of the luxels to subsample ahead */
	device uint *dispatchArgs;                  /* the subsampling dispatch */
	int sw, sh, numJobLights, numLightClusters;
	int recvShadows, numSurfaces, twoSided, testOcclusion;
	int lightSamples, searchBoxSize, faster, lightAngleHL;
	int oneSky, totalTmp, rayFlags, numItems;
	float linearScale;
	int inlineBudget;                           /* luxels a light's walk may subsample itself per round */
	device uint *diagonals;                     /* per job light from its d.z: a bit per stamp diagonal with stamps to visit */
	int walkBudget;                             /* stamp diagonals a light's walk may visit per round, so no dispatch runs long */
	int gpuSamples;                             /* luxels subsampled to more samples than this are subsampled on the CPU (deep) */
	device uint2 *deep;                         /* tmp index, job light of the deep luxels (count: counters[ COUNTER_DEEP ]) */
};

/* the Vulkan shader's push constants */
struct Constants
{
	device const Ray *rays;
	device Hit *hits;
	device const int *surfaces;
	device const Tri *tris;
	device const Info *infos;
	device const Node *nodes;
	device const uint *paths;
	device const uint *images;
	uint count;
	int headNode;
	int numBspNodes;
	uint skyFlag;
	uint debugMode;                             /* Q3MAP2_DEBUG_GPU_MODE: DEBUG_* bits */
	uint kernelId;                              /* (unused: a Metal function per kernel) */
	device const Params *params;                /* KERNEL_GATHER_* */
	device const Job *job;                      /* KERNEL_LIGHT_* */
	device const World *world;                  /* the bsp tree, brushes and pvs */
};

/* the Vulkan shader's globals */
struct Context
{
	constant Constants *constants;
	primitive_acceleration_structure accel;
	float3 rOrigin, rEnd, rDirection;
	float rInhibit, rDistance;
	int rRecvShadows, rLightSky, rSurfacesOffset, rNumSurfaces;
	uint rFlags;
	uint3 globalId, localId, groupId, numGroups;
	threadgroup uint *walkSubsamples;
	threadgroup uint *unpredicted;
	threadgroup int *nextDiagonal;
};

#define CTX thread Context& cx
#define pc ( *cx.constants )
#define rOrigin cx.rOrigin
#define rEnd cx.rEnd
#define rDirection cx.rDirection
#define rInhibit cx.rInhibit
#define rDistance cx.rDistance
#define rRecvShadows cx.rRecvShadows
#define rLightSky cx.rLightSky
#define rSurfacesOffset cx.rSurfacesOffset
#define rNumSurfaces cx.rNumSurfaces
#define rFlags cx.rFlags
#define gl_GlobalInvocationID cx.globalId
#define gl_LocalInvocationID cx.localId
#define gl_WorkGroupID cx.groupId
#define gl_NumWorkGroups cx.numGroups
#define walkSubsamplesShared ( *cx.walkSubsamples )
#define unpredictedShared ( *cx.unpredicted )
#define nextDiagonalShared ( *cx.nextDiagonal )

/* GLSL's atomics on buffer and shared memory */
uint atomicAdd( device uint& p, uint v ){
	return atomic_fetch_add_explicit( reinterpret_cast<device atomic_uint*>( &p ), v, memory_order_relaxed );
}
uint atomicOr( device uint& p, uint v ){
	return atomic_fetch_or_explicit( reinterpret_cast<device atomic_uint*>( &p ), v, memory_order_relaxed );
}
uint atomicAdd( threadgroup uint& p, uint v ){
	return atomic_fetch_add_explicit( reinterpret_cast<threadgroup atomic_uint*>( &p ), v, memory_order_relaxed );
}

/* every triangle is a candidate the shader tests (the acceleration structure holds enlarged triangles) */
intersection_params QueryParams(){
	intersection_params params;
	params.force_opacity( forced_opacity::non_opaque );
	params.assume_geometry_type( geometry_type::triangle );
	return params;
}

constant uint KERNEL_TRACE = 0;                    /* trace pc.rays into pc.hits */
constant uint KERNEL_GATHER_RAYS = 1;              /* trace the rays of the samples, a value per ray */
constant uint KERNEL_GATHER_REDUCE = 2;            /* sum the values of each sample, in the CPU's order */
constant uint KERNEL_LIGHT_INITIAL = 3;            /* one sample per luxel and light */
constant uint KERNEL_LIGHT_SUPERSAMPLE = 4;        /* (unused) */
constant uint KERNEL_LIGHT_MARK = 6;               /* supersampling: stamps that may subsample, with the initial pass values */
constant uint KERNEL_LIGHT_SUBSAMPLE = 7;          /* supersampling: their luxels subsampled ahead, in parallel */
constant uint KERNEL_LIGHT_WALK = 8;               /* supersampling: the stamps in the CPU's order, a thread per light */
constant uint KERNEL_LIGHT_ARGS = 10;              /* the subsampling dispatch size */
constant uint KERNEL_LIGHT_ACCUMULATE = 5;         /* add the lights to the lightmap, in light order */

constant uint GATHER_DIRT = 0;                     /* DirtForSample(), dirtMode 0 */
constant uint GATHER_FLOODLIGHT = 1;               /* FloodLightForSample() */

constant uint GATHER_OVERFLOW = 1;                 /* a ray needs the CPU: so does the sample */

/* light_gpu.h */
constant uint GPU_RAY_TEST_ALL = 1;
constant uint GPU_RAY_TREE_ORDER = 2;
constant uint GPU_RAY_IN_GRID = 4;
constant uint GPU_RAY_NO_SURFACES = 8;
constant uint GPU_RAY_SKIP = 16;

constant uint GPU_HIT_OPAQUE = 1;
constant uint GPU_HIT_PASS_SOLID = 2;
constant uint GPU_HIT_POINT = 4;
constant uint GPU_HIT_DEPTH = 8;
constant uint GPU_HIT_FORCE_SUBSAMPLING = 16;
constant uint GPU_HIT_OVERFLOW = 32;
constant uint GPU_HIT_SOLID_OVERFLOW = 64;          /* with GPU_HIT_OVERFLOW: the solid space stack was full */

constant int GPU_INFO_OPAQUE = 0;
constant int GPU_INFO_SKY = 1;
constant int GPU_INFO_FILTER = 2;
constant int GPU_INFO_FILTER_COLOR = 4;
constant int GPU_INFO_FILTER_SHADOW = 8;

/* light_trace.cpp */
constant float TRACE_ON_EPSILON = 0.1;
constant int TRACE_LEAF_SOLID = -2;
constant float BARY_EPSILON = 0.01;
constant float ASLF_EPSILON = 0.0001;
constant float COPLANAR_EPSILON = 0.25;
constant float SELF_SHADOW_EPSILON = 0.5;

/* TriangleTest */
constant int TEST_IGNORED = 0;
constant int TEST_FLAGS = 1;
constant int TEST_SKY = 2;
constant int TEST_FILTER = 3;
constant int TEST_OPAQUE = 4;

/* debugging aid: parts of the work to skip, to measure their cost */
constant uint DEBUG_NO_TRACE = 1;
constant uint DEBUG_NO_SOLID = 2;
constant uint DEBUG_NO_LEAF = 4;
constant uint DEBUG_NO_CLASSIFY = 8;
constant uint DEBUG_NO_SUPERSAMPLE = 16;
constant uint DEBUG_NO_SUBSAMPLE = 32;
constant uint DEBUG_NO_BSP_CLUSTER = 64;
constant uint DEBUG_FLOAT_MATH = 128;

/* triangles that don't stop the ray but count for its result; more and the CPU traces the ray */
constant int MAX_PASSED = 16;
/* TraceSolid() stack; deeper and the CPU traces the ray */
constant int SOLID_STACK = 64;

/* the CPU's float math, without fused multiply-adds */
float Dot( CTX, float3 a, float3 b ){
	float d = a.x * b.x + a.y * b.y + a.z * b.z;
	return d;
}

float3 Cross( CTX, float3 a, float3 b ){
	float3 c = float3( a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x );
	return c;
}

float PlaneDistance( CTX, Node node, float3 p ){
	const int type = node.misc.x;
	float d = type < 3 ? p[ type ] - node.plane.w : Dot( cx, p, node.plane.xyz ) - node.plane.w;
	return d;
}

float3 Split( CTX, float3 origin, float3 end, float front, float back ){
	float3 mid = origin + ( end - origin ) * ( front / ( front - back ) );
	return mid;
}

/* TraceSolid_r(): 1 = solid space at hit, 0 = none, -1 = stack overflow */
int TraceSolid( CTX, float3 origin, float3 end, thread float3& hit ){
	int stackNode[ SOLID_STACK ];
	float3 stackOrigin[ SOLID_STACK ];
	float3 stackEnd[ SOLID_STACK ];
	int sp = 0;
	const bool testAll = ( rFlags & GPU_RAY_TEST_ALL ) != 0;
	int nodeNum = pc.headNode;
	hit = origin;

	for ( ;; )
	{
		bool done = true;
		if ( nodeNum < 0 ) {
			hit = origin;
			return 1;
		}
		if ( nodeNum < pc.numBspNodes ) {
			const Node node = pc.nodes[ nodeNum ];
			const int type = node.misc.x;
			if ( type == TRACE_LEAF_SOLID ) {
				hit = origin;
				return 1;
			}
			if ( type >= 0 && !( testAll && node.misc.w == 0 ) ) {
				float front = PlaneDistance( cx, node, origin );
				float back = PlaneDistance( cx, node, end );
				if ( front >= -TRACE_ON_EPSILON && back >= -TRACE_ON_EPSILON ) {
					nodeNum = node.misc.y;
					continue;
				}
				if ( front < TRACE_ON_EPSILON && back < TRACE_ON_EPSILON ) {
					nodeNum = node.misc.z;
					continue;
				}
				const bool backFirst = front < 0;
				float3 mid = Split( cx, origin, end, front, back );
				if ( sp == SOLID_STACK ) {
					return -1;
				}
				stackNode[ sp ] = backFirst ? node.misc.y : node.misc.z;
				stackOrigin[ sp ] = mid;
				stackEnd[ sp ] = end;
				++sp;
				nodeNum = backFirst ? node.misc.z : node.misc.y;
				end = mid;
				continue;
			}
		}
		/* nothing below this node: the next segment */
		if ( sp == 0 ) {
			return 0;
		}
		--sp;
		nodeNum = stackNode[ sp ];
		origin = stackOrigin[ sp ];
		end = stackEnd[ sp ];
	}
}

/* RayPassesLeaf(): whether TraceLine_r() visits the leaf, and where the ray enters it */
bool RayPassesLeaf( CTX, int offset, int length, thread float& leafEntry ){
	float3 origin = rOrigin;
	float3 end = rEnd;
	leafEntry = 0;
	for ( int i = 0; i < length; ++i )
	{
		const uint p = pc.paths[ offset + i ];
		const Node node = pc.nodes[ int( p & 0x7fffffffu ) ];
		const int side = int( p >> 31 );
		float front = PlaneDistance( cx, node, origin );
		float back = PlaneDistance( cx, node, end );
		if ( front >= -TRACE_ON_EPSILON && back >= -TRACE_ON_EPSILON ) {
			if ( side != 0 ) {
				return false;
			}
		}
		else if ( front < TRACE_ON_EPSILON && back < TRACE_ON_EPSILON ) {
			if ( side != 1 ) {
				return false;
			}
		}
		else
		{
			const int first = front < 0 ? 1 : 0;
			float3 mid = Split( cx, origin, end, front, back );
			if ( side == first ) {
				end = mid;
			}
			else{
				origin = mid;
			}
		}
	}
	float3 d = origin - rOrigin;
	float lengthSquared = Dot( cx, d, d );
	leafEntry = sqrt( lengthSquared );
	return true;
}

struct Result
{
	int test;
	int tri;
	float depth;
	float leafEntry;
	int item;
	int kind;
	float3 filterColor;
	float filterShadow;
};

/* TestTraceTriangle() + RayPassesLeaf() = ClassifyTriangle() */
Result Classify( CTX, int tri ){
	Result r;
	r.test = TEST_IGNORED;
	r.tri = tri;
	r.depth = 0;
	r.leafEntry = 0;
	r.item = 0;
	r.kind = 0;
	r.filterColor = float3( 1 );
	r.filterShadow = 1;

	const Tri tt = pc.tris[ tri ];
	const Info ti = pc.infos[ as_type<int>( tt.v0Info.w ) ];
	const int castShadows = ti.a.x;

	/* worldspawn group only receives shadows from positive groups */
	if ( rRecvShadows == 1 ) {
		if ( castShadows <= 0 ) {
			return r;
		}
	}
	/* receive shadows from same group and worldspawn group */
	else if ( rRecvShadows > 1 ) {
		if ( castShadows != 1 && abs( castShadows ) != abs( rRecvShadows ) ) {
			return r;
		}
	}
	/* receive shadows from the same group only (< 0) */
	else
	{
		if ( abs( castShadows ) != abs( rRecvShadows ) ) {
			return r;
		}
	}

	/* skip patches when doing the grid */
	if ( ( rFlags & GPU_RAY_IN_GRID ) != 0 && ti.a.z != 0 ) {
		return r;
	}

	const float3 edge1 = tt.edge1Path.xyz;
	const float3 edge2 = tt.edge2PathLength.xyz;
	float3 pvec = Cross( cx, rDirection, edge2 );
	float det = Dot( cx, edge1, pvec );
	if ( abs( det ) < COPLANAR_EPSILON ) {
		return r;
	}
	float invDet = 1.0 / det;
	float3 tvec = rOrigin - tt.v0Info.xyz;
	float u = Dot( cx, tvec, pvec ) * invDet;
	if ( u < -BARY_EPSILON || u > ( 1.0 + BARY_EPSILON ) ) {
		return r;
	}
	float3 qvec = Cross( cx, tvec, edge1 );
	float v = Dot( cx, rDirection, qvec ) * invDet;
	if ( v < -BARY_EPSILON || ( u + v ) > ( 1.0 + BARY_EPSILON ) ) {
		return r;
	}
	float depth = Dot( cx, edge2, qvec ) * invDet;
	r.depth = depth;
	if ( depth <= rInhibit || depth >= rDistance ) {
		return r;
	}

	/* self-shadowing */
	if ( depth <= SELF_SHADOW_EPSILON ) {
		for ( int i = 0; i < rNumSurfaces; ++i )
		{
			if ( pc.surfaces[ rSurfacesOffset + i ] == ti.a.y ) {
				return r;
			}
		}
	}

	r.kind = ti.b.y;
	const int kind = r.kind & 3;
	if ( kind == GPU_INFO_SKY ) {
		r.test = TEST_SKY;
	}
	else if ( kind == GPU_INFO_OPAQUE ) {
		r.test = TEST_OPAQUE;
	}
	else{
		r.test = TEST_FLAGS;
		/* try to avoid float shadows near triangle seams */
		if ( !( u < -ASLF_EPSILON || u > ( 1.0 + ASLF_EPSILON ) ||
		        v < -ASLF_EPSILON || ( u + v ) > ( 1.0 + ASLF_EPSILON ) ) ) {
			float w = 1.0 - ( u + v );
			float s = w * tt.st01.x + u * tt.st01.z + v * tt.st2Item.x;
			float t = w * tt.st01.y + u * tt.st01.w + v * tt.st2Item.y;
			s = s - floor( s );
			t = t - floor( t );
			const int width = ti.b.w >> 16;
			const int height = ti.b.w & 0xffff;
			const int is = clamp( int( s * float( width ) ), 0, width - 1 );
			const int it = clamp( int( t * float( height ) ), 0, height - 1 );
			const uint pixel = pc.images[ ti.b.z + it * width + is ];
			r.test = TEST_FILTER;
			r.filterColor = float3( float( pixel & 0xffu ), float( ( pixel >> 8 ) & 0xffu ), float( ( pixel >> 16 ) & 0xffu ) ) * ( 1.0 / 255.0 );
			r.filterShadow = ( 1.0 / 255.0 ) * float( 255u - ( pixel >> 24 ) );
		}
	}

	/* TraceLine() only tests the triangle when the ray passes its leaf */
	if ( ( pc.debugMode & DEBUG_NO_LEAF ) == 0 && !RayPassesLeaf( cx, as_type<int>( tt.edge1Path.w ), as_type<int>( tt.edge2PathLength.w ), r.leafEntry ) ) {
		r.test = TEST_IGNORED;
	}
	r.item = as_type<int>( tt.st2Item.z );
	return r;
}

bool TreeOrderLess( CTX, float entryA, int itemA, float entryB, int itemB ){
	return entryA < entryB || ( entryA == entryB && itemA < itemB );
}

/* a ray with more passed triangles than Trace() keeps, nearest opaque triangle known: a second walk applies
   the ones TraceLine() tests before the opaque one as they come. color filters multiply, flags add up and
   only the first sky triangle counts, so the order doesn't matter, but for which filter makes the color
   opaque: the hit depth is the opaque triangle's (unused by the callers: rays with a light) */
void TraceStream( CTX, Result opaque, float segment, thread float3& color, thread uint& compileFlags, thread uint& status, thread uint& skyBits, thread float& hitDepth ){
	const bool hasOpaque = opaque.test == TEST_OPAQUE;
	Result sky;
	sky.test = TEST_IGNORED;
	float3 filtered = color;
	uint flags = 0;
	bool force = false;

	intersection_query<triangle_data> query;
	query.reset( ray( rOrigin, rDirection, 0.0f, segment ), cx.accel, QueryParams() );
	while ( query.next() )
	{
		const Result r = Classify( cx, int( query.get_candidate_primitive_id() ) );
		if ( r.test == TEST_IGNORED || r.test == TEST_OPAQUE ) {
			continue;
		}
		if ( hasOpaque && !TreeOrderLess( cx, r.leafEntry, r.item, opaque.leafEntry, opaque.item ) ) {
			continue;
		}
		if ( r.test == TEST_SKY ) {
			if ( sky.test != TEST_SKY || TreeOrderLess( cx, r.leafEntry, r.item, sky.leafEntry, sky.item ) ) {
				sky = r;
			}
			continue;
		}
		flags |= uint( pc.infos[ as_type<int>( pc.tris[ r.tri ].v0Info.w ) ].a.w );
		force = true;
		if ( r.test == TEST_FILTER ) {
			if ( ( r.kind & GPU_INFO_FILTER_COLOR ) != 0 ) {
				filtered *= r.filterColor;
			}
			if ( ( r.kind & GPU_INFO_FILTER_SHADOW ) != 0 ) {
				filtered *= r.filterShadow;
			}
		}
	}

	if ( sky.test == TEST_SKY ) {
		const Info ti = pc.infos[ as_type<int>( pc.tris[ sky.tri ].v0Info.w ) ];
		flags |= uint( ti.a.w );
		if ( rLightSky != -1 && ti.b.x != -1 ) {
			skyBits |= 1u << uint( ti.b.x );
		}
	}
	compileFlags |= flags;
	if ( force ) {
		status |= GPU_HIT_FORCE_SUBSAMPLING;
	}
	if ( filtered.x <= 0.001 && filtered.y <= 0.001 && filtered.z <= 0.001 ) {
		color = float3( 0 );
		status |= GPU_HIT_OPAQUE;
	}
	else if ( hasOpaque ) {
		compileFlags |= uint( pc.infos[ as_type<int>( pc.tris[ opaque.tri ].v0Info.w ) ].a.w );
		hitDepth = opaque.depth;
		color = float3( 0 );
		status |= GPU_HIT_DEPTH | GPU_HIT_OPAQUE;
	}
	else{
		color = filtered;
	}
}

/* TraceLineEmbree() for the ray in the r* globals */
void Trace( CTX, float3 inColor, thread float3& hitPoint, thread float& hitDepth, thread float3& outColor, thread uint& compileFlags, thread uint& status, thread uint& skyBits ){
	hitPoint = rOrigin;
	hitDepth = 0;
	float3 color = inColor;
	compileFlags = 0;
	status = 0;
	skyBits = 0;

	for ( ;; ) /* one pass, break = done */
	{
		if ( ( rFlags & GPU_RAY_SKIP ) != 0 || ( pc.debugMode & DEBUG_NO_TRACE ) != 0 ) {
			break;
		}

		/* solid space */
		float segment = rDistance;
		float3 solidHit;
		const int solid = ( pc.debugMode & DEBUG_NO_SOLID ) != 0 ? 0 : TraceSolid( cx, rOrigin, rEnd, solidHit );
		if ( solid < 0 ) {
			status = GPU_HIT_OVERFLOW | GPU_HIT_SOLID_OVERFLOW;
			break;
		}
		if ( solid > 0 ) {
			status |= GPU_HIT_PASS_SOLID | GPU_HIT_POINT;
			hitPoint = solidHit;
			if ( ( rFlags & GPU_RAY_TEST_ALL ) == 0 ) {
				status |= GPU_HIT_OPAQUE;
				break;
			}
			/* surfaces up to the edge of solid space (e.g. sky) count */
			float3 d = solidHit - rOrigin;
			float lengthSquared = Dot( cx, d, d );
			segment = min( segment, sqrt( lengthSquared ) + 1.0 );
		}

		if ( ( rFlags & GPU_RAY_NO_SURFACES ) != 0 ) {
			break;
		}

		const bool treeOrder = ( rFlags & GPU_RAY_TREE_ORDER ) != 0;
		Result opaque;
		opaque.test = TEST_IGNORED;
		Result sky;
		sky.test = TEST_IGNORED;

		int passedTri[ MAX_PASSED ];
		int passedTest[ MAX_PASSED ];
		float passedDepth[ MAX_PASSED ];
		float passedEntry[ MAX_PASSED ];
		int passedItem[ MAX_PASSED ];
		int passedKind[ MAX_PASSED ];
		float3 passedColor[ MAX_PASSED ];
		float passedShadow[ MAX_PASSED ];
		int numPassed = 0;
		bool overflow = false;

		intersection_query<triangle_data> query;
		query.reset( ray( rOrigin, rDirection, 0.0f, segment ), cx.accel, QueryParams() );
		while ( query.next() )
		{
			const int tri = int( query.get_candidate_primitive_id() );
			if ( ( pc.debugMode & DEBUG_NO_CLASSIFY ) != 0 ) {
				query.commit_triangle_intersection();
				continue;
			}
			const Result r = Classify( cx, tri );
			if ( r.test == TEST_IGNORED ) {
				continue;
			}
			if ( r.test == TEST_OPAQUE ) {
				if ( treeOrder ) {
					if ( opaque.test != TEST_OPAQUE || TreeOrderLess( cx, r.leafEntry, r.item, opaque.leafEntry, opaque.item ) ) {
						opaque = r;
					}
				}
				else if ( opaque.test != TEST_OPAQUE || r.depth < opaque.depth ) {
					/* the nearest: shortens the ray */
					opaque = r;
					query.commit_triangle_intersection();
				}
				continue;
			}
			if ( r.test == TEST_SKY ) {
				/* only the first sky triangle in tree order counts: the ones after it are skipped
				   ("don't double-trace against sky"), so keep just that one */
				if ( sky.test != TEST_SKY || TreeOrderLess( cx, r.leafEntry, r.item, sky.leafEntry, sky.item ) ) {
					sky = r;
				}
				continue;
			}
			bool seen = false;
			for ( int i = 0; i < numPassed; ++i )
			{
				if ( passedTri[ i ] == tri ) {
					seen = true;
				}
			}
			if ( seen ) {
				continue;
			}
			if ( numPassed == MAX_PASSED ) {
				overflow = true;
				if ( treeOrder ) {
					query.abort();
					break;
				}
				/* keep finding the nearest opaque triangle for TraceStream() */
				continue;
			}
			passedTri[ numPassed ] = tri;
			passedTest[ numPassed ] = r.test;
			passedDepth[ numPassed ] = r.depth;
			passedEntry[ numPassed ] = r.leafEntry;
			passedItem[ numPassed ] = r.item;
			passedKind[ numPassed ] = r.kind;
			passedColor[ numPassed ] = r.filterColor;
			passedShadow[ numPassed ] = r.filterShadow;
			++numPassed;
		}
		if ( sky.test == TEST_SKY && !overflow ) {
			if ( numPassed == MAX_PASSED ) {
				overflow = true;
			}
			else
			{
				passedTri[ numPassed ] = sky.tri;
				passedTest[ numPassed ] = sky.test;
				passedDepth[ numPassed ] = sky.depth;
				passedEntry[ numPassed ] = sky.leafEntry;
				passedItem[ numPassed ] = sky.item;
				passedKind[ numPassed ] = sky.kind;
				passedColor[ numPassed ] = sky.filterColor;
				passedShadow[ numPassed ] = sky.filterShadow;
				++numPassed;
			}
		}
		if ( overflow ) {
			if ( treeOrder ) {
				status = GPU_HIT_OVERFLOW;
			}
			else{
				TraceStream( cx, opaque, segment, color, compileFlags, status, skyBits, hitDepth );
			}
			break;
		}

		/* apply the passed triangles that TraceLine() tests before the opaque one, in its order */
		int order[ MAX_PASSED ];
		for ( int i = 0; i < numPassed; ++i )
		{
			int j = i;
			for ( ; j > 0 && TreeOrderLess( cx, passedEntry[ i ], passedItem[ i ], passedEntry[ order[ j - 1 ] ], passedItem[ order[ j - 1 ] ] ); --j )
				order[ j ] = order[ j - 1 ];
			order[ j ] = i;
		}

		bool filterOpaque = false;
		for ( int k = 0; k < numPassed; ++k )
		{
			const int i = order[ k ];
			if ( opaque.test == TEST_OPAQUE && !TreeOrderLess( cx, passedEntry[ i ], passedItem[ i ], opaque.leafEntry, opaque.item ) ) {
				break;
			}
			const Info ti = pc.infos[ as_type<int>( pc.tris[ passedTri[ i ] ].v0Info.w ) ];
			const uint siFlags = uint( ti.a.w );

			/* don't double-trace against sky */
			if ( ( compileFlags & siFlags & pc.skyFlag ) != 0 ) {
				continue;
			}

			/* stack compile flags */
			compileFlags |= siFlags;

			if ( passedTest[ i ] == TEST_SKY ) {
				if ( rLightSky != -1 && ti.b.x != -1 ) {
					skyBits |= 1u << uint( ti.b.x );
				}
				continue;
			}

			/* alphashadow / lightfilter shader */
			status |= GPU_HIT_FORCE_SUBSAMPLING;
			if ( passedTest[ i ] != TEST_FILTER ) {
				continue;
			}
			if ( ( passedKind[ i ] & GPU_INFO_FILTER_COLOR ) != 0 ) {
				color *= passedColor[ i ];
			}
			if ( ( passedKind[ i ] & GPU_INFO_FILTER_SHADOW ) != 0 ) {
				color *= passedShadow[ i ];
			}

			/* check filter for opaque */
			if ( color.x <= 0.001 && color.y <= 0.001 && color.z <= 0.001 ) {
				color = float3( 0 );
				hitDepth = passedDepth[ i ];
				status |= GPU_HIT_DEPTH | GPU_HIT_OPAQUE;
				filterOpaque = true;
				break;
			}
		}

		/* opaque triangle */
		if ( !filterOpaque && opaque.test == TEST_OPAQUE ) {
			compileFlags |= uint( pc.infos[ as_type<int>( pc.tris[ opaque.tri ].v0Info.w ) ].a.w );
			hitDepth = opaque.depth;
			color = float3( 0 );
			status |= GPU_HIT_DEPTH | GPU_HIT_OPAQUE;
		}
		break;
	}
	outColor = color;
}

void TraceRays( CTX ){
	const uint index = gl_GlobalInvocationID.x;
	if ( index >= pc.count ) {
		return;
	}

	const Ray ray = pc.rays[ index ];
	rOrigin = ray.originInhibit.xyz;
	rInhibit = ray.originInhibit.w;
	rEnd = ray.endDistance.xyz;
	rDistance = ray.endDistance.w;
	rDirection = ray.directionRecv.xyz;
	rRecvShadows = as_type<int>( ray.directionRecv.w );
	rLightSky = as_type<int>( ray.colorSky.w );
	rSurfacesOffset = ray.misc.x;
	rNumSurfaces = ray.misc.y;
	rFlags = uint( ray.misc.z );

	Hit hit;
	float3 hitPoint, color;
	float hitDepth;
	uint compileFlags, status, skyBits;
	Trace( cx, ray.colorSky.xyz, hitPoint, hitDepth, color, compileFlags, status, skyBits );
	hit.hitDepth = float4( hitPoint, hitDepth );
	hit.color = float4( color, 0 );
	hit.misc = uint4( compileFlags, status, skyBits, 0 );
	pc.hits[ index ] = hit;
}

/* no doubles on Apple GPUs: the CPU's double sqrt / division of floats become float ones, which differ
   from it by at most an ulp after rounding */
float SqrtRN( CTX, float x ){
	return sqrt( x );
}

float DivRN( CTX, float a, float b ){
	return a / b;
}

/* one ray of a sample, made like DirtForSample() / FloodLightForSample() do: the value it adds to the sample */
void GatherRays( CTX ){
	const uint index = gl_GlobalInvocationID.x;
	const uint numVectors = pc.params->numVectors;
	if ( index >= pc.params->numSamples * numVectors ) {
		return;
	}
	const Sample luxel = pc.params->samples[ index / numVectors ];
	const float3 vector = pc.params->vectors[ index % numVectors ].xyz;
	const float rayLength = pc.params->rayLength;

	/* tangent space vector; trace->end = trace->origin + direction * depth */
	float3 direction = luxel.right.xyz * vector.x + luxel.up.xyz * vector.y + luxel.normal.xyz * vector.z;
	float3 end = luxel.origin.xyz + direction * rayLength;

	/* SetupTrace(): VectorNormalize() works in float */
	float3 displacement = end - luxel.origin.xyz;
	const float3 d = float3( displacement );
	float lengthSquared = d.x * d.x + d.y * d.y + d.z * d.z;
	const float length = SqrtRN( cx, lengthSquared );

	rOrigin = luxel.origin.xyz;
	rEnd = end;
	rDirection = length == 0 ? float3( 0 ) : float3( DivRN( cx, d.x, length ), DivRN( cx, d.y, length ), DivRN( cx, d.z, length ) );
	rDistance = float( length );
	rInhibit = pc.params->inhibitRadius;
	rRecvShadows = pc.params->recvShadows;
	rLightSky = -1;
	rSurfacesOffset = 0;
	rNumSurfaces = pc.params->numSurfaces;
	rFlags = GPU_RAY_TREE_ORDER | pc.params->rayFlags;
	/* TraceLine()'s early outs */
	if ( rRecvShadows == 0 || rDistance <= 0.00001 ) {
		rFlags |= GPU_RAY_SKIP;
	}

	float3 hitPoint, color;
	float hitDepth;
	uint compileFlags, status, skyBits;
	Trace( cx, float3( 1 ), hitPoint, hitDepth, color, compileFlags, status, skyBits );

	RayValue value;
	value.value = 0;
	value.flags = ( status & GPU_HIT_OVERFLOW ) != 0 ? GATHER_OVERFLOW : 0;
	value.pad = 0;

	/* trace->hit, and its distance: vector3_length() of a float vector, in float */
	float3 hit = ( status & GPU_HIT_POINT ) != 0 ? hitPoint : rOrigin;
	if ( ( status & GPU_HIT_DEPTH ) != 0 ) {
		hit = rOrigin + rDirection * hitDepth;
	}
	float3 toHit = hit - rOrigin;
	float hitSquared = Dot( cx, toHit, toHit );
	const float hitLength = SqrtRN( cx, float( hitSquared ) );
	const bool opaque = ( status & GPU_HIT_OPAQUE ) != 0;

	if ( pc.params->mode == GATHER_DIRT ) {
		/* gatherDirt += 1.0f - ooDepth * vector3_length( trace->hit - trace->origin ) */
		if ( opaque ) {
			float contribution = 1.0 - float( pc.params->ooDepth ) * hitLength;
			value.value = contribution;
		}
	}
	else
	{
		float contribution = 1;
		if ( ( compileFlags & ( pc.skyFlag | pc.params->translucentFlag ) ) != 0 ) {
			contribution = 1;
		}
		else if ( opaque ) {
			const float distance = float( hitLength );
			/* float division, correctly rounded like the CPU's: in float */
			const float ratio = float( DivRN( cx, float( distance ), float( rayLength ) ) );
			contribution = min( 1.0, ratio );
		}
		value.value = float( contribution );
	}
	pc.params->values[ index ] = value;
}

/* the sum of a sample's ray values, in the order the CPU adds them */
void GatherReduce( CTX ){
	const uint index = gl_GlobalInvocationID.x;
	if ( index >= pc.params->numSamples ) {
		return;
	}
	const uint numVectors = pc.params->numVectors;
	float gather = 0;
	uint flags = 0;
	for ( uint i = 0; i < numVectors; ++i )
	{
		const RayValue value = pc.params->values[ index * numVectors + i ];
		flags |= value.flags;
		if ( pc.params->mode == GATHER_DIRT ) {
			/* float += float */
			float sum = float( gather ) + value.value;
			gather = float( sum );
		}
		else{
			gather += float( value.value );
		}
	}
	GatherOut out_;
	out_.gather = gather;
	out_.flags = flags;
	pc.params->outs[ index ] = out_;
}

/* -------------------------------------------------------------------------------

   direct lighting of raw lightmaps (IlluminateRawLightmap()'s light loop): for a lightmap and a list
   of lights, the initial one-sample-per-luxel pass, the adaptive 2x2 supersampling and the
   accumulation in light order, like IlluminateRawLightmapLight() / AccumulateRawLightmapLight() do

   ------------------------------------------------------------------------------- */

/* float division and square root, correctly rounded like the CPU's */
float FDiv( CTX, float a, float b ){
	if ( ( pc.debugMode & DEBUG_FLOAT_MATH ) != 0 ) {
		return a / b;
	}
	return float( DivRN( cx, float( a ), float( b ) ) );
}

float FSqrt( CTX, float a ){
	if ( ( pc.debugMode & DEBUG_FLOAT_MATH ) != 0 ) {
		return sqrt( a );
	}
	return float( SqrtRN( cx, float( a ) ) );
}

/* VectorNormalize(): in float, returns the length */
float Normalize( CTX, thread float3& v ){
	if ( ( pc.debugMode & DEBUG_FLOAT_MATH ) != 0 ) {
		const float l = sqrt( Dot( cx, v, v ) );
		if ( l == 0 ) {
			v = float3( 0 );
			return 0;
		}
		v = v / l;
		return l;
	}
	const float3 d = float3( v );
	float lengthSquared = d.x * d.x + d.y * d.y + d.z * d.z;
	const float length = SqrtRN( cx, lengthSquared );
	if ( length == 0 ) {
		v = float3( 0 );
		return 0;
	}
	v = float3( DivRN( cx, d.x, length ), DivRN( cx, d.y, length ), DivRN( cx, d.z, length ) );
	return float( length );
}

/* SetupTrace() for a light ray: the r* globals */
float SetupLightTrace( CTX, float3 origin, float3 end ){
	rOrigin = origin;
	rEnd = end;
	float3 displacement = end - origin;
	rDirection = displacement;
	rDistance = Normalize( cx, rDirection );
	return rDistance;
}

/* ELightType */
constant int LIGHT_POINT = 0;
constant int LIGHT_AREA = 1;
constant int LIGHT_SPOT = 2;
constant int LIGHT_SUN = 3;

/* LightFlags */
constant uint LF_ATTEN_LINEAR = 1u;
constant uint LF_ATTEN_ANGLE = 2u;
constant uint LF_TWOSIDED = 8u;
constant uint LF_SURFACES = 32u;
constant uint LF_FAST_ACTUAL = 128u | 256u;
constant uint LF_NEGATIVE = 512u;

constant int CLUSTER_NORMAL = 0;
constant int CLUSTER_UNMAPPED = -1;
constant int CLUSTER_OPAQUE = -1;
constant float LUXEL_EPSILON = 0.125;
constant uint FLAG_FORCE_SUBSAMPLING = 1u;
constant uint FLAG_ALREADY_SUBSAMPLED = 2u;
/* supersampling on the GPU: the stamp at this luxel may subsample (with the initial pass values),
   a luxel of it changed, the luxel is subsampled ahead, the row has stamps to visit */
constant uint FLAG_STAMP = 4u;
constant uint FLAG_STAMP_CHANGED = 8u;
constant uint FLAG_CANDIDATE = 16u;
constant uint FLAG_ROW = 32u;
constant uint FLAG_VALID = 64u;                    /* tmp holds the luxel; else it has no light (the initial pass state) */
/* deep: the luxel's subsampling goes past gpuSamples, the CPU subsamples it between rounds (done: in sub) */
constant uint FLAG_DEEP = 128u;
constant uint FLAG_DEEP_DONE = 256u;
/* counters: as in light_gpu_trace.comp, then the deep luxels; a light's resume diagonal from COUNTER_RESUME */
constant int COUNTER_DEEP = 8;
constant int COUNTER_RESUME = 16;
/* a stamp waiting for a deep luxel counts this many unpredicted luxels: more than any inline budget */
constant uint DEEP_WAIT = 1u << 16;

/* ClusterVisible() */
bool ClusterVisible( CTX, int a, int b ){
	if ( a < CLUSTER_NORMAL || b < CLUSTER_NORMAL ) {
		return false;
	}
	if ( a == b ) {
		return true;
	}
	if ( pc.world->hasVis == 0 ) {
		return true;
	}
	const int byteIndex = 8 + a * pc.world->leafBytes + ( b >> 3 );
	const uint byteValue = ( pc.world->vis[ byteIndex >> 2 ] >> ( ( byteIndex & 3 ) * 8 ) ) & 0xffu;
	return ( byteValue & ( 1u << uint( b & 7 ) ) ) != 0;
}

/* plane3_distance_to_point() of a bsp plane: float dot, in float */
float BspPlaneDistance( CTX, int planeNum, float3 p ){
	const float4 plane = pc.world->planes[ planeNum ];
	float dot = p.x * plane.x + p.y * plane.y + p.z * plane.z;
	float d = float( dot ) - float( plane.w );
	return d;
}

/* PointInLeafNum_r(): on a plane, the front side unless it ends in an opaque leaf */
int PointInLeafNum( CTX, float3 point ){
	int stack[ 64 ];
	int sp = 0;
	int nodenum = 0;
	for ( ;; )
	{
		while ( nodenum >= 0 )
		{
			const BspNode node = pc.world->nodes[ nodenum ];
			const float dist = BspPlaneDistance( cx, node.planeNum, point );
			if ( dist > 0.1 ) {
				nodenum = node.child0;
			}
			else if ( dist < -0.1 ) {
				nodenum = node.child1;
			}
			else
			{
				if ( sp < 64 ) {
					stack[ sp++ ] = node.child1;
				}
				nodenum = node.child0;
			}
		}
		const int leafnum = -nodenum - 1;
		if ( sp == 0 || pc.world->leafs[ leafnum ].cluster != CLUSTER_OPAQUE ) {
			return leafnum;
		}
		nodenum = stack[ --sp ];
	}
}

/* ClusterForPointExt(): opaque brushes in the leaf count as opaque */
int ClusterForPointExt( CTX, float3 point, float epsilon ){
	const int leafNum = PointInLeafNum( cx, point );
	if ( leafNum < 0 ) {
		return CLUSTER_OPAQUE;
	}
	const BspLeaf leaf = pc.world->leafs[ leafNum ];
	if ( leaf.cluster <= CLUSTER_OPAQUE ) {
		return CLUSTER_OPAQUE;
	}
	for ( int i = 0; i < leaf.numBrushes; ++i )
	{
		const int b = pc.world->leafBrushes[ leaf.firstBrush + i ];
		if ( b >= pc.world->numOpaque || pc.world->opaque[ b ] == 0 ) {
			continue;
		}
		const int2 brush = pc.world->brushes[ b ];
		bool inside = true;
		for ( int s = 0; s < brush.y; ++s )
		{
			if ( BspPlaneDistance( cx, pc.world->sides[ brush.x + s ], point ) > float( epsilon ) ) {
				inside = false;
				break;
			}
		}
		if ( inside ) {
			return CLUSTER_OPAQUE - b;
		}
	}
	return leaf.cluster;
}

/* ClusterForPointExtFilter() with the lightmap's clusters */
int ClusterForPointExtFilter( CTX, float3 point, float epsilon ){
	const int cluster = ClusterForPointExt( cx, point, epsilon );
	const int numClusters = pc.job->numLightClusters;
	if ( cluster <= CLUSTER_OPAQUE || numClusters <= 0 ) {
		return cluster;
	}
	for ( int i = 0; i < numClusters; ++i )
	{
		const int c = pc.job->lightClusters[ i ];
		if ( cluster == c || ClusterVisible( cx, cluster, c ) ) {
			return cluster;
		}
	}
	return CLUSTER_OPAQUE;
}

Luxel GetLuxel( CTX, int x, int y ){
	return pc.job->luxels[ y * pc.job->sw + x ];
}

int LuxelCluster( CTX, int x, int y ){
	/* the CPU code may look one luxel outside a lightmap one luxel wide or high: unmapped */
	if ( x < 0 || y < 0 || x >= pc.job->sw || y >= pc.job->sh ) {
		return CLUSTER_UNMAPPED;
	}
	return as_type<int>( pc.job->luxels[ y * pc.job->sw + x ].originCluster.w );
}

/* SubmapRawLuxel(): the cluster and origin of a sub-luxel (its normal is the luxel's) */
bool SubmapRawLuxel( CTX, int x, int y, float bx, float by, thread int& sampleCluster, thread float3& sampleOrigin ){
	const int sw = pc.job->sw, sh = pc.job->sh;
	float3 origin = float3( 0 ), origin2 = float3( 0 );

	/* x vector */
	if ( ( x < ( sw - 1 ) && bx >= 0 ) || ( x == 0 && bx <= 0 ) ) {
		origin = GetLuxel( cx, x, y ).originCluster.xyz;
		origin2 = LuxelCluster( cx, x + 1, y ) < CLUSTER_NORMAL ? origin : GetLuxel( cx, x + 1, y ).originCluster.xyz;
	}
	else if ( ( x > 0 && bx <= 0 ) || ( x == ( sw - 1 ) && bx >= 0 ) ) {
		origin2 = GetLuxel( cx, x, y ).originCluster.xyz;
		origin = LuxelCluster( cx, x - 1, y ) < CLUSTER_NORMAL ? origin2 : GetLuxel( cx, x - 1, y ).originCluster.xyz;
	}
	float3 vec0 = origin2 - origin;

	/* y vector (bx, as in the CPU code) */
	if ( ( y < ( sh - 1 ) && bx >= 0 ) || ( y == 0 && bx <= 0 ) ) {
		origin = GetLuxel( cx, x, y ).originCluster.xyz;
		origin2 = LuxelCluster( cx, x, y + 1 ) < CLUSTER_NORMAL ? origin : GetLuxel( cx, x, y + 1 ).originCluster.xyz;
	}
	else if ( ( y > 0 && bx <= 0 ) || ( y == ( sh - 1 ) && bx >= 0 ) ) {
		origin2 = GetLuxel( cx, x, y ).originCluster.xyz;
		origin = LuxelCluster( cx, x, y - 1 ) < CLUSTER_NORMAL ? origin2 : GetLuxel( cx, x, y - 1 ).originCluster.xyz;
	}
	float3 vec1 = origin2 - origin;

	float3 offset = ( vec0 * bx ) + ( vec1 * by );
	sampleOrigin = sampleOrigin + offset;

	sampleCluster = ( pc.debugMode & DEBUG_NO_BSP_CLUSTER ) != 0 ? LuxelCluster( cx, x, y ) : ClusterForPointExtFilter( cx, sampleOrigin, LUXEL_EPSILON * 2 );
	return sampleCluster > CLUSTER_OPAQUE;
}

/* PointToPolygonFormFactor() (acos in float: no double acos) */
float PointToPolygonFormFactor( CTX, float3 point, float3 normal, int offset, int count ){
	float total = 0;
	float3 first = pc.job->windings[ offset ].xyz - point;
	Normalize( cx, first );
	float3 current = first;
	for ( int i = 0; i < count; ++i )
	{
		float3 next = first;
		if ( i + 1 < count ) {
			next = pc.job->windings[ offset + i + 1 ].xyz - point;
			Normalize( cx, next );
		}
		float3 triNormal = Cross( cx, current, next );
		if ( Normalize( cx, triNormal ) < 0.0001 ) {
			current = next;
			continue;
		}
		const float dot = Dot( cx, current, next );
		const float angle = float( acos( clamp( dot, -1.0, 1.0 ) ) );
		const float facing = float( Dot( cx, normal, triNormal ) );
		float add = facing * angle;
		total += add;
		if ( total > 6.3 || total < -6.3 ) {
			return 0;
		}
		current = next;
	}
	float result = total * ( 1.0 / 6.283185307179586476925286766559 );
	return float( result );
}

/* the trace setup shared by the light rays of a lightmap */
void SetupLightRay( CTX, Light light, bool testAll ){
	rInhibit = 1.5;                             /* DEFAULT_INHIBIT_RADIUS */
	rRecvShadows = pc.job->recvShadows;
	rLightSky = pc.job->oneSky == 0 ? light.misc.y : -1;
	rSurfacesOffset = 0;
	rNumSurfaces = pc.job->numSurfaces;
	rFlags = pc.job->rayFlags | ( testAll ? GPU_RAY_TEST_ALL : 0u );
	if ( rRecvShadows == 0 || pc.job->testOcclusion == 0 || rDistance <= 0.00001 ) {
		rFlags |= GPU_RAY_SKIP;
	}
}

/* LightContributionToSample() without deluxemaps: color and forceSubsampling */
void LightContribution( CTX, Light light, float3 origin, float3 normal, int cluster, thread float3& color, thread float& forceSubsampling ){
	color = float3( 0 );
	forceSubsampling = 0;

	const uint flags = as_type<uint>( light.p2.w );
	const int type = as_type<int>( light.originType.w );
	const float3 lightOrigin = light.originType.xyz;
	const float3 lightNormal = light.normalDist.xyz;
	const float envelope = light.p2.y;
	const bool twoSided = pc.job->twoSided != 0;

	if ( ( flags & LF_SURFACES ) == 0 || envelope <= 0 ) {
		return;
	}

	if ( type != LIGHT_SUN ) {
		if ( !twoSided ) {
			if ( Dot( cx, lightOrigin, normal ) < Dot( cx, origin, normal ) ) {
				return;
			}
		}
		if ( !ClusterVisible( cx, cluster, light.misc.x ) ) {
			return;
		}
		/* surely at or beyond the envelope (the exact test is after SetupTrace()) */
		float3 toLight = lightOrigin - origin;
		if ( Dot( cx, toLight, toLight ) > envelope * envelope * 1.0001 + 1.0 ) {
			return;
		}
	}

	float add = 0;
	float dist;
	if ( type == LIGHT_AREA ) {
		float d = Dot( cx, origin, lightNormal ) - light.normalDist.w;
		if ( d < 3.0 ) {
			if ( ( flags & LF_TWOSIDED ) == 0 && d < -1 ) {
				return;
			}
			if ( d > -3.0 && Dot( cx, normal, lightNormal ) > 0.9 ) {
				return;
			}
		}
		float3 pushedOrigin = origin;
		if ( d > -8.0 && d < 8.0 ) {
			float3 pushed = origin + lightNormal * ( 8.0 - d );
			pushedOrigin = pushed;
		}

		dist = SetupLightTrace( cx, origin, lightOrigin );
		if ( dist >= envelope ) {
			return;
		}

		if ( pc.job->faster != 0 ) {
			float angle = Dot( cx, normal, rDirection );
			if ( twoSided && angle < 0 ) {
				angle = -angle;
			}
			angle *= -Dot( cx, lightNormal, rDirection );
			if ( angle == 0 ) {
				return;
			}
			else if ( angle < 0 && ( twoSided || ( flags & LF_TWOSIDED ) != 0 ) ) {
				angle = -angle;
			}
			float extra = dist * dist + light.p1.w * light.p1.w;
			dist = max( 16.0, FSqrt( cx, extra ) );
			float a = FDiv( cx, light.colorPhotons.w, dist * dist ) * angle;
			add = a;
		}
		else
		{
			float factor = PointToPolygonFormFactor( cx, pushedOrigin, normal, light.misc.z, light.misc.w );
			if ( factor == 0 ) {
				return;
			}
			else if ( factor < 0 ) {
				if ( twoSided || ( flags & LF_TWOSIDED ) != 0 ) {
					factor = -factor;
					float3 end = lightOrigin - lightNormal * 2.0;
					dist = SetupLightTrace( cx, origin, end );
					if ( dist >= envelope ) {
						return;
					}
				}
				else{
					return;
				}
			}
			float a = factor * light.p2.x;
			add = a;
		}
	}
	else if ( type == LIGHT_POINT || type == LIGHT_SPOT ) {
		dist = SetupLightTrace( cx, origin, lightOrigin );
		if ( dist >= envelope ) {
			return;
		}
		float extra = dist * dist + light.p1.w * light.p1.w;
		dist = max( 16.0, FSqrt( cx, extra ) );

		float angle = 1;
		if ( ( flags & LF_ATTEN_ANGLE ) != 0 ) {
			float dot = Dot( cx, normal, rDirection );
			if ( twoSided && dot < 0 ) {
				dot = -dot;
			}
			if ( pc.job->lightAngleHL != 0 ) {
				if ( dot > 0.001 ) {
					dot = min( dot, 1.0 );
					dot = ( dot * 0.5 ) + 0.5;
					dot *= dot;
				}
				else{
					dot = 0;
				}
			}
			angle = dot;
		}
		if ( light.p1.z != 0 ) {
			angle = FDiv( cx, angle, light.p1.z );
			angle = min( angle, 1.0 );
		}

		if ( ( flags & LF_ATTEN_LINEAR ) != 0 ) {
			float a = angle * light.colorPhotons.w * pc.job->linearScale - ( dist * light.p1.y );
			add = max( 0.0, a );
		}
		else{
			float a = FDiv( cx, light.colorPhotons.w, dist * dist ) * angle;
			add = max( 0.0, a );
		}

		if ( type == LIGHT_SPOT ) {
			float3 displacement = rEnd - rOrigin;
			const float distByNormal = -Dot( cx, displacement, lightNormal );
			if ( distByNormal < 0 ) {
				return;
			}
			float3 pointAtDist = lightOrigin + lightNormal * distByNormal;
			float radiusAtDist = light.p1.x * distByNormal;
			float3 distToSample = origin - pointAtDist;
			const float sampleRadius = FSqrt( cx, Dot( cx, distToSample, distToSample ) );
			if ( sampleRadius >= radiusAtDist ) {
				return;
			}
			if ( sampleRadius > ( radiusAtDist - 32.0 ) ) {
				add *= FDiv( cx, radiusAtDist - sampleRadius, 32.0 );
				add = max( add, 0.0 );
			}
		}
	}
	else if ( type == LIGHT_SUN ) {
		float3 end = origin + lightOrigin;
		dist = SetupLightTrace( cx, origin, end );

		float angle = 1;
		if ( ( flags & LF_ATTEN_ANGLE ) != 0 ) {
			float dot = Dot( cx, normal, rDirection );
			if ( twoSided && dot < 0 ) {
				dot = -dot;
			}
			if ( pc.job->lightAngleHL != 0 ) {
				if ( dot > 0.001 ) {
					dot = min( dot, 1.0 );
					dot = ( dot * 0.5 ) + 0.5;
					dot *= dot;
				}
				else{
					dot = 0;
				}
			}
			angle = dot;
		}
		float a = light.colorPhotons.w * angle;
		add = a;
		if ( add <= 0 ) {
			return;
		}

		float3 c = light.colorPhotons.xyz * add;
		color = c;
		if ( pc.job->testOcclusion != 0 ) {
			SetupLightRay( cx, light, true );
			float3 hitPoint, traced;
			float hitDepth;
			uint compileFlags, status, skyBits;
			Trace( cx, color, hitPoint, hitDepth, traced, compileFlags, status, skyBits );
			if ( ( status & GPU_HIT_OVERFLOW ) != 0 ) {
				atomicAdd( pc.job->counters[ ( status & GPU_HIT_SOLID_OVERFLOW ) != 0 ? 1 : 0 ], 1u );
			}
			color = traced;
			forceSubsampling = ( ( status & GPU_HIT_FORCE_SUBSAMPLING ) != 0 ? 1.0 : 0.0 ) * add;
			const int skyIndex = light.misc.y;
			if ( ( compileFlags & pc.skyFlag ) == 0 || ( status & GPU_HIT_OPAQUE ) != 0
			  || ( pc.job->oneSky == 0 && skyIndex != -1 && ( skyBits & ( 1u << uint( skyIndex ) ) ) == 0 ) ) {
				color = float3( 0 );
			}
		}
		return;
	}

	if ( add <= 0 || ( add <= light.p2.z && ( flags & LF_FAST_ACTUAL ) != 0 ) ) {
		return;
	}

	float3 c = light.colorPhotons.xyz * add;
	SetupLightRay( cx, light, false );
	float3 hitPoint, traced;
	float hitDepth;
	uint compileFlags, status, skyBits;
	Trace( cx, c, hitPoint, hitDepth, traced, compileFlags, status, skyBits );
	if ( ( status & GPU_HIT_OVERFLOW ) != 0 ) {
		atomicAdd( pc.job->counters[ ( status & GPU_HIT_SOLID_OVERFLOW ) != 0 ? 1 : 0 ], 1u );
	}
	forceSubsampling = ( ( status & GPU_HIT_FORCE_SUBSAMPLING ) != 0 ? 1.0 : 0.0 ) * add;
	color = ( status & ( GPU_HIT_PASS_SOLID | GPU_HIT_OPAQUE ) ) != 0 ? float3( 0 ) : traced;
}

/* the job light a tmp index belongs to */
int JobLightForTmp( CTX, uint index ){
	int lo = 0, hi = pc.job->numJobLights - 1;
	while ( lo < hi )
	{
		const int mid = ( lo + hi + 1 ) / 2;
		if ( uint( pc.job->jobLights[ mid ].a.y ) <= index ) {
			lo = mid;
		}
		else{
			hi = mid - 1;
		}
	}
	return lo;
}

/* GpuJobLight: a = light, tmpOffset, ax0, ay0; b = aw, ah, rx0, ry0; c = rx1, ry1, filterRadius, negative */
uint TmpIndex( CTX, JobLight jl, int x, int y ){
	return uint( jl.a.y + ( y - jl.a.w ) * jl.b.x + ( x - jl.a.z ) );
}

bool InArea( CTX, JobLight jl, int x, int y ){
	return x >= jl.a.z && y >= jl.a.w && x < jl.a.z + jl.b.x && y < jl.a.w + jl.b.y;
}

/* the per-light luxel, or the initial pass state of a luxel without light */
float4 TmpValue( CTX, uint i, int x, int y ){
	if ( ( pc.job->flags[ i ] & FLAG_VALID ) != 0 ) {
		return pc.job->tmp[ i ];
	}
	return float4( 0, 0, 0, LuxelCluster( cx, x, y ) >= CLUSTER_NORMAL ? 1 : 0 );
}

/* the work item of a workgroup: a job light and one of its region's tiles. more items than a dispatch's
   row of workgroups take several rows, the last one partly: the workgroups past the last item have none */
uint WorkItemIndex( CTX ){
	return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}
int4 WorkItem( CTX ){
	return pc.job->items[ WorkItemIndex( cx ) ];
}

/* the initial pass: one sample per luxel, a workgroup per tile of a light's region */
void LightInitial( CTX ){
	if ( WorkItemIndex( cx ) >= uint( pc.job->numItems ) ) {
		return;
	}
	const int4 item = WorkItem( cx );
	const JobLight jl = pc.job->jobLights[ item.x ];
	const Light light = pc.job->lights[ jl.a.x ];
	for ( uint k = gl_LocalInvocationID.x; k < 256; k += 256u )
	{
		const int x = item.y * 16 + int( k % 16 ), y = item.z * 16 + int( k / 16 );
		if ( x >= pc.job->sw || y >= pc.job->sh ) {
			continue;
		}
		const Luxel luxel = GetLuxel( cx, x, y );
		const int cluster = as_type<int>( luxel.originCluster.w );
		float4 value = float4( 0, 0, 0, cluster >= CLUSTER_NORMAL ? 1 : 0 );
		uint flag = FLAG_VALID;
		if ( cluster >= CLUSTER_NORMAL ) {
			float3 color;
			float forceSubsampling;
			LightContribution( cx, light, luxel.originCluster.xyz, luxel.normal.xyz, cluster, color, forceSubsampling );
			value.xyz = color;
			if ( forceSubsampling > 1 && pc.job->lightSamples > 1 ) {
				flag |= FLAG_FORCE_SUBSAMPLING;
			}
		}
		const uint index = TmpIndex( cx, jl, x, y );
		pc.job->tmp[ index ] = value;
		pc.job->flags[ index ] = flag;
	}
}

/* SubsampleRawLuxel_r() without recursion: a stack of 2x2 stamps */
constant int MAX_SUBSAMPLE_DEPTH = 4;

struct SubFrame
{
	float3 origin[ 4 ];
	float3 value[ 4 ];
	float count[ 4 ];
	int cluster[ 4 ];
	float3 sampleValue;                           /* the luxel being subsampled */
	float sampleCount;
	float bias;
	int next;                                   /* next sub-luxel to subsample further, 4 = done */
	int slot;                                   /* where the result goes in the parent frame */
};

/* makes the 2x2 stamp of a frame; false: the luxel has enough samples */
bool SubsampleStamp( CTX, thread SubFrame& f, Light light, int x, int y, float3 sampleOrigin, float3 normal ){
	const float2 biasDirs[ 4 ] = {  float2( -1, -1 ), float2( 1, -1 ), float2( -1, 1 ), float2( 1, 1 )  };
	if ( f.sampleCount >= float( pc.job->lightSamples ) ) {
		return false;
	}
	int mapped = 0, lighted = 0;
	float3 total = float3( 0 );
	for ( int b = 0; b < 4; ++b )
	{
		f.origin[ b ] = sampleOrigin;
		int cluster;
		float3 origin = sampleOrigin;
		float bx = f.bias * biasDirs[ b ].x;
		float by = f.bias * biasDirs[ b ].y;
		const bool ok = SubmapRawLuxel( cx, x, y, bx, by, cluster, origin );
		f.cluster[ b ] = cluster;
		f.origin[ b ] = origin;
		if ( !ok ) {
			f.cluster[ b ] = CLUSTER_UNMAPPED;
			continue;
		}
		mapped++;
		f.count[ b ] = f.sampleCount + 1;

		/* the CPU code uses the first sub-luxel's cluster for all of them */
		float3 color;
		float forceSubsampling;
		LightContribution( cx, light, origin, normal, f.cluster[ 0 ], color, forceSubsampling );
		if ( forceSubsampling > 1 ) {
			++lighted;
			++mapped;
			++mapped;
		}
		f.value[ b ] = color;
		total += color;
		float sum = color.x + color.y + color.z;
		if ( sum > 0 ) {
			lighted++;
		}
	}
	f.next = ( ( f.sampleCount + 1 ) < float( pc.job->lightSamples ) &&
	           ( total.x > 4.0 || total.y > 4.0 || total.z > 4.0 ) &&
	           lighted != 0 && lighted != mapped ) ? 0 : 4;
	return true;
}

/* the frame's luxel averaged with its sub-luxels */
void SubsampleAverage( CTX, thread SubFrame& f ){
	float3 color = f.sampleValue;
	int samples = 1;
	for ( int b = 0; b < 4; ++b )
	{
		if ( f.cluster[ b ] < CLUSTER_NORMAL ) {
			continue;
		}
		color += f.value[ b ];
		samples++;
	}
	f.sampleValue = float3( FDiv( cx, color.x, float( samples ) ), FDiv( cx, color.y, float( samples ) ), FDiv( cx, color.z, float( samples ) ) );
	f.sampleCount += 1;
}

/* a stamp that would subsample its luxels to more than gpuSamples */
bool SubsampleDeeper( CTX, thread const SubFrame& f ){
	return f.next == 0 && f.sampleCount + 1 >= float( pc.job->gpuSamples );
}

void SubsampleLuxel( CTX, Light light, int x, int y, float3 sampleOrigin, float bias, thread float4& lightLuxel, thread bool& deep ){
	const float3 normal = GetLuxel( cx, x, y ).normal.xyz;
	deep = false;
	SubFrame stack[ MAX_SUBSAMPLE_DEPTH ];
	int depth = 0;
	stack[ 0 ].sampleValue = lightLuxel.xyz;
	stack[ 0 ].sampleCount = lightLuxel.w;
	stack[ 0 ].bias = bias;
	stack[ 0 ].slot = 0;
	if ( !SubsampleStamp( cx, stack[ 0 ], light, x, y, sampleOrigin, normal ) ) {
		return;
	}
	if ( SubsampleDeeper( cx, stack[ 0 ] ) ) {
		deep = true;
		return;
	}
	for ( ;; )
	{
		if ( stack[ depth ].next < 4 ) {
			const int b = stack[ depth ].next++;
			if ( stack[ depth ].cluster[ b ] < CLUSTER_NORMAL || depth + 1 >= MAX_SUBSAMPLE_DEPTH ) {
				continue;
			}
			SubFrame child;
			child.sampleValue = stack[ depth ].value[ b ];
			child.sampleCount = stack[ depth ].count[ b ];
			child.bias = stack[ depth ].bias * 0.5;
			child.slot = b;
			if ( SubsampleStamp( cx, child, light, x, y, stack[ depth ].origin[ b ], normal ) ) {
				if ( SubsampleDeeper( cx, child ) ) {
					deep = true;
					return;
				}
				stack[ ++depth ] = child;
			}
			continue;
		}
		SubsampleAverage( cx, stack[ depth ] );
		if ( depth == 0 ) {
			lightLuxel = float4( stack[ 0 ].sampleValue, stack[ 0 ].sampleCount );
			return;
		}
		const int slot = stack[ depth ].slot;
		stack[ depth - 1 ].value[ slot ] = stack[ depth ].sampleValue;
		stack[ depth - 1 ].count[ slot ] = stack[ depth ].sampleCount;
		--depth;
	}
}

/* the stamp range of a light (IlluminateRawLightmapLight() with a region) */
void StampRange( CTX, JobLight jl, thread int& stampX0, thread int& stampY0, thread int& stampX1, thread int& stampY1 ){
	stampX0 = max( 0, jl.b.z - 1 );
	stampY0 = max( 0, jl.b.w - 1 );
	stampX1 = min( pc.job->sw - 1, jl.c.x );
	stampY1 = min( pc.job->sh - 1, jl.c.y );
}

/* the stamp diagonals of a light (x + 2y from its first stamp) with stamps to visit */
void SetStampDiagonal( CTX, JobLight jl, int x, int y ){
	const uint k = uint( ( x - max( 0, jl.b.z - 1 ) ) + 2 * ( y - max( 0, jl.b.w - 1 ) ) );
	atomicOr( pc.job->diagonals[ uint( jl.d.z ) + k / 32 ], 1u << ( k % 32 ) );
}

/* supersampling, step 1: the stamps that subsample with the initial pass values, and their luxels */
void MarkStamp( CTX, uint j, JobLight jl, int x, int y ){
	const int2 tests[ 4 ] = {  int2( 0, 0 ), int2( 1, 0 ), int2( 0, 1 ), int2( 1, 1 )  };
	int mapped = 0, lighted = 0;
	float3 total = float3( 0 );
	for ( int t = 0; t < 4; ++t )
	{
		const int sx = x + tests[ t ].x, sy = y + tests[ t ].y;
		if ( LuxelCluster( cx, sx, sy ) < CLUSTER_NORMAL ) {
			continue;
		}
		mapped++;
		const uint i = TmpIndex( cx, jl, sx, sy );
		if ( ( pc.job->flags[ i ] & FLAG_FORCE_SUBSAMPLING ) != 0 ) {
			++lighted;
			++mapped;
			++mapped;
		}
		const float3 value = TmpValue( cx, i, sx, sy ).xyz;
		total += value;
		float sum = value.x + value.y + value.z;
		if ( sum > 0 ) {
			lighted++;
		}
	}
	if ( ( total.x <= 4.0 && total.y <= 4.0 && total.z <= 4.0 ) || lighted == 0 || lighted == mapped ) {
		return;
	}
	atomicOr( pc.job->flags[ TmpIndex( cx, jl, x, y ) ], FLAG_STAMP );
	SetStampDiagonal( cx, jl, x, y );
	atomicOr( pc.job->flags[ TmpIndex( cx, jl, jl.a.z, y ) ], FLAG_ROW );
	/* the stamp's luxels, and those of the stamps around it, which its subsampling may make subsample */
	for ( int sy = y - 1; sy <= y + 2; ++sy )
	{
		for ( int sx = x - 1; sx <= x + 2; ++sx )
		{
			if ( InArea( cx, jl, sx, sy ) && LuxelCluster( cx, sx, sy ) >= CLUSTER_NORMAL ) {
				const uint i = TmpIndex( cx, jl, sx, sy );
				if ( ( atomicOr( pc.job->flags[ i ], FLAG_CANDIDATE ) & FLAG_CANDIDATE ) == 0 ) {
					pc.job->candidates[ atomicAdd( pc.job->counters[ 3 ], 1u ) ] = uint2( i, j );
				}
			}
		}
	}
}

/* the stamps from a luxel before a tile of the light's region to its last luxel, a workgroup per tile */
void LightMark( CTX ){
	if ( WorkItemIndex( cx ) >= uint( pc.job->numItems ) ) {
		return;
	}
	const int4 item = WorkItem( cx );
	const JobLight jl = pc.job->jobLights[ item.x ];
	int stampX0, stampY0, stampX1, stampY1;
	StampRange( cx, jl, stampX0, stampY0, stampX1, stampY1 );
	for ( uint k = gl_LocalInvocationID.x; k < 17 * 17; k += 256u )
	{
		const int x = item.y * 16 - 1 + int( k % 17 ), y = item.z * 16 - 1 + int( k / 17 );
		if ( x >= stampX0 && y >= stampY0 && x < stampX1 && y < stampY1 ) {
			MarkStamp( cx, uint( item.x ), jl, x, y );
		}
	}
}

/* the size of a round's subsampling dispatch: the candidates added since the previous round */
void LightArgs( CTX ){
	if ( gl_GlobalInvocationID.x == 0 ) {
		const uint begin = pc.job->counters[ 5 ], end = pc.job->counters[ 3 ];
		pc.job->counters[ 4 ] = begin;
		pc.job->counters[ 5 ] = end;
		pc.job->dispatchArgs[ 0 ] = ( end - begin + 255 ) / 256;
		pc.job->dispatchArgs[ 1 ] = 1;
		pc.job->dispatchArgs[ 2 ] = 1;
	}
}

/* supersampling, step 2: the candidate luxels subsampled ahead; a luxel's subsampling depends only on
   its own initial pass value, so this is what the CPU gets when it subsamples the luxel */
void LightSubsample( CTX ){
	const uint n = pc.job->counters[ 4 ] + gl_GlobalInvocationID.x;
	if ( n >= pc.job->counters[ 5 ] ) {
		return;
	}
	const uint2 candidate = pc.job->candidates[ n ];
	const uint index = candidate.x;
	const JobLight jl = pc.job->jobLights[ candidate.y ];
	const int local = int( index ) - jl.a.y;
	const int x = jl.a.z + local % jl.b.x;
	const int y = jl.a.w + local / jl.b.x;
	float4 lightLuxel = TmpValue( cx, index, x, y );
	bool deep = false;
	if ( ( pc.debugMode & DEBUG_NO_SUBSAMPLE ) == 0 ) {
		SubsampleLuxel( cx, pc.job->lights[ jl.a.x ], x, y, GetLuxel( cx, x, y ).originCluster.xyz, 0.25 * float( pc.job->searchBoxSize ), lightLuxel, deep );
	}
	if ( deep ) {
		atomicOr( pc.job->flags[ index ], FLAG_DEEP );
		pc.job->deep[ atomicAdd( pc.job->counters[ COUNTER_DEEP ], 1u ) ] = candidate;
		return;
	}
	pc.job->sub[ index ] = lightLuxel;
}

/* LightSupersample(): luxels the light's workgroup subsampled itself, and those a diagonal needs */
constant uint RESUME_DONE = 0x7fffffffu;

/* whether a 2x2 stamp subsamples its luxels, with their current values */
bool StampSubsamples( CTX, JobLight jl, int x, int y ){
	const int2 tests[ 4 ] = {  int2( 0, 0 ), int2( 1, 0 ), int2( 0, 1 ), int2( 1, 1 )  };
	int mapped = 0, lighted = 0;
	float3 total = float3( 0 );
	for ( int t = 0; t < 4; ++t )
	{
		const int sx = x + tests[ t ].x, sy = y + tests[ t ].y;
		if ( LuxelCluster( cx, sx, sy ) < CLUSTER_NORMAL ) {
			continue;
		}
		mapped++;
		const uint i = TmpIndex( cx, jl, sx, sy );
		if ( ( pc.job->flags[ i ] & FLAG_FORCE_SUBSAMPLING ) != 0 ) {
			++lighted;
			++mapped;
			++mapped;
		}
		const float3 value = TmpValue( cx, i, sx, sy ).xyz;
		total += value;
		float sum = value.x + value.y + value.z;
		if ( sum > 0 ) {
			lighted++;
		}
	}
	return !( total.x <= 4.0 && total.y <= 4.0 && total.z <= 4.0 ) && lighted != 0 && lighted != mapped;
}

/* the luxels a stamp would subsample that weren't subsampled ahead; append: they become candidates
   of the next round */
uint StampUnpredicted( CTX, uint j, JobLight jl, int x, int y, bool append ){
	const int2 tests[ 4 ] = {  int2( 0, 0 ), int2( 1, 0 ), int2( 0, 1 ), int2( 1, 1 )  };
	if ( !StampSubsamples( cx, jl, x, y ) ) {
		return 0;
	}
	uint n = 0;
	for ( int t = 0; t < 4; ++t )
	{
		const int sx = x + tests[ t ].x, sy = y + tests[ t ].y;
		if ( LuxelCluster( cx, sx, sy ) < CLUSTER_NORMAL ) {
			continue;
		}
		const uint i = TmpIndex( cx, jl, sx, sy );
		const uint flag = pc.job->flags[ i ];
		if ( ( flag & FLAG_ALREADY_SUBSAMPLED ) == 0 && ( flag & ( FLAG_DEEP | FLAG_DEEP_DONE ) ) == FLAG_DEEP ) {
			n += DEEP_WAIT;
			continue;
		}
		if ( ( flag & ( FLAG_ALREADY_SUBSAMPLED | FLAG_CANDIDATE ) ) != 0 ) {
			continue;
		}
		++n;
		if ( append ) {
			pc.job->flags[ i ] = flag | FLAG_CANDIDATE;
			pc.job->candidates[ atomicAdd( pc.job->counters[ 3 ], 1u ) ] = uint2( i, j );
		}
	}
	return n;
}

/* one 2x2 stamp of the supersampling pass */
void LightStamp( CTX, JobLight jl, Light light, int x, int y ){
	const int2 tests[ 4 ] = {  int2( 0, 0 ), int2( 1, 0 ), int2( 0, 1 ), int2( 1, 1 )  };
	int mapped = 0, lighted = 0;
	float3 total = float3( 0 );
	for ( int t = 0; t < 4; ++t )
	{
		const int sx = x + tests[ t ].x, sy = y + tests[ t ].y;
		if ( LuxelCluster( cx, sx, sy ) < CLUSTER_NORMAL ) {
			continue;
		}
		mapped++;
		const uint i = TmpIndex( cx, jl, sx, sy );
		if ( ( pc.job->flags[ i ] & FLAG_FORCE_SUBSAMPLING ) != 0 ) {
			++lighted;
			++mapped;
			++mapped;
		}
		const float3 value = TmpValue( cx, i, sx, sy ).xyz;
		total += value;
		float sum = value.x + value.y + value.z;
		if ( sum > 0 ) {
			lighted++;
		}
	}
	if ( total.x <= 4.0 && total.y <= 4.0 && total.z <= 4.0 ) {
		return;
	}
	if ( lighted != 0 && lighted != mapped ) {
		for ( int t = 0; t < 4; ++t )
		{
			const int sx = x + tests[ t ].x, sy = y + tests[ t ].y;
			if ( LuxelCluster( cx, sx, sy ) < CLUSTER_NORMAL ) {
				continue;
			}
			const uint i = TmpIndex( cx, jl, sx, sy );
			const uint flag = pc.job->flags[ i ];
			if ( ( flag & FLAG_ALREADY_SUBSAMPLED ) != 0 ) {
				continue;
			}
			float4 lightLuxel;
			if ( ( flag & FLAG_CANDIDATE ) != 0 ) {
				lightLuxel = pc.job->sub[ i ];
			}
			else
			{
				/* a stamp the initial pass values didn't predict: a few here, else the CPU does the lightmap
				   (one thread doing many would take too long) */
				lightLuxel = TmpValue( cx, i, sx, sy );
				const uint inlineCount = atomicAdd( walkSubsamplesShared, 1u ) + 1;
				if ( inlineCount > uint( pc.job->inlineBudget ) ) {
					if ( inlineCount == uint( pc.job->inlineBudget ) + 1 ) {
						atomicAdd( pc.job->counters[ 2 ], 1u );
					}
				}
				else if ( ( pc.debugMode & DEBUG_NO_SUBSAMPLE ) == 0 ) {
					bool deep;
					SubsampleLuxel( cx, light, sx, sy, GetLuxel( cx, sx, sy ).originCluster.xyz, 0.25 * float( pc.job->searchBoxSize ), lightLuxel, deep );
					if ( deep ) {
						/* (the host doesn't subsample inline when the CPU takes deep luxels): the CPU does the lightmap */
						atomicAdd( pc.job->counters[ 2 ], 1u );
					}
				}
			}
			pc.job->tmp[ i ] = lightLuxel;
			pc.job->flags[ i ] = flag | FLAG_ALREADY_SUBSAMPLED | FLAG_VALID;

			/* the later stamps with this luxel decide again */
			for ( int s = 0; s < 4; ++s )
			{
				const int ox = sx - tests[ s ].x, oy = sy - tests[ s ].y;
				if ( oy < y || ( oy == y && ox <= x ) ) {
					continue;
				}
				int stampX0, stampY0, stampX1, stampY1;
				StampRange( cx, jl, stampX0, stampY0, stampX1, stampY1 );
				if ( ox < stampX0 || oy < stampY0 || ox >= stampX1 || oy >= stampY1 ) {
					continue;
				}
				pc.job->flags[ TmpIndex( cx, jl, ox, oy ) ] |= FLAG_STAMP_CHANGED;
				pc.job->flags[ TmpIndex( cx, jl, jl.a.z, oy ) ] |= FLAG_ROW;
				SetStampDiagonal( cx, jl, ox, oy );
			}
		}
	}
}


/* the first diagonal from k on with stamps to visit (all the workgroup's threads call it) */
int NextStampDiagonal( CTX, JobLight jl, int k, int diagonals ){
	if ( gl_LocalInvocationID.x == 0 ) {
		while ( k < diagonals )
		{
			const uint bits = pc.job->diagonals[ uint( jl.d.z ) + uint( k ) / 32 ] >> ( uint( k ) % 32 );
			if ( bits != 0 ) {
				k += ctz( bits );
				break;
			}
			k = ( k / 32 + 1 ) * 32;
		}
		nextDiagonalShared = min( k, diagonals );
	}
	threadgroup_barrier( mem_flags::mem_threadgroup | mem_flags::mem_device );
	return nextDiagonalShared;
}

/* supersampling, step 3: the stamps of one light (a workgroup) in diagonals x + 2y, which keeps the
   CPU's row by row order for the stamps sharing luxels; the luxels were subsampled ahead. a diagonal
   needing more luxels than a few to subsample here pauses the light: the next round subsamples them
   ahead and the light resumes there (pc.count != 0: the last round, the CPU does the lightmap) */
void LightSupersample( CTX ){
	const uint j = gl_WorkGroupID.x;
	if ( gl_LocalInvocationID.x == 0 ) {
		walkSubsamplesShared = 0;
	}
	threadgroup_barrier( mem_flags::mem_threadgroup | mem_flags::mem_device );
	if ( ( pc.debugMode & DEBUG_NO_SUPERSAMPLE ) != 0 ) {
		return;
	}
	const uint resume = pc.job->counters[ COUNTER_RESUME + j ];
	if ( resume == RESUME_DONE ) {
		return;
	}
	const JobLight jl = pc.job->jobLights[ j ];
	const Light light = pc.job->lights[ jl.a.x ];
	const int sw = pc.job->sw, sh = pc.job->sh;
	const int stampX0 = max( 0, jl.b.z - 1 ), stampY0 = max( 0, jl.b.w - 1 );
	const int stampX1 = min( sw - 1, jl.c.x ), stampY1 = min( sh - 1, jl.c.y );
	const int columns = stampX1 - stampX0, rows = stampY1 - stampY0;
	if ( columns <= 0 || rows <= 0 ) {
		return;
	}
	const int diagonals = columns + 2 * ( rows - 1 );
	int walked = 0;
	for ( int k = NextStampDiagonal( cx, jl, int( resume ), diagonals ); k < diagonals; k = NextStampDiagonal( cx, jl, k + 1, diagonals ) )
	{
		/* the light visited its diagonals for this round: it pauses before this one and the next round
		   resumes there (the order of the stamps stays the same), so no dispatch runs long enough for the
		   driver to reset the GPU; the last round walks on */
		if ( pc.count == 0 && walked >= pc.job->walkBudget ) {
			if ( gl_LocalInvocationID.x == 0 ) {
				pc.job->counters[ COUNTER_RESUME + j ] = uint( k );
				atomicAdd( pc.job->counters[ 6 ], 1u );
				atomicAdd( pc.job->counters[ 7 ], 1u );
			}
			return;
		}
		++walked;
		const int rowMin = max( 0, ( k - ( columns - 1 ) + 1 ) / 2 );
		const int rowMax = min( rows - 1, k / 2 );

		/* the luxels the diagonal's stamps subsample that weren't subsampled ahead */
		if ( gl_LocalInvocationID.x == 0 ) {
			unpredictedShared = 0;
		}
		threadgroup_barrier( mem_flags::mem_threadgroup | mem_flags::mem_device );
		uint mine = 0;
		for ( int row = rowMin + int( gl_LocalInvocationID.x ); row <= rowMax; row += int( 256u ) )
		{
			const int x = stampX0 + k - 2 * row, y = stampY0 + row;
			if ( ( pc.job->flags[ TmpIndex( cx, jl, x, y ) ] & ( FLAG_STAMP | FLAG_STAMP_CHANGED ) ) != 0 ) {
				mine += StampUnpredicted( cx, j, jl, x, y, false );
			}
		}
		if ( mine != 0 ) {
			atomicAdd( unpredictedShared, mine );
		}
		threadgroup_barrier( mem_flags::mem_threadgroup | mem_flags::mem_device );
		const uint unpredicted = unpredictedShared;
		if ( unpredicted != 0 && walkSubsamplesShared + unpredicted > uint( pc.job->inlineBudget ) ) {
			for ( int row = rowMin + int( gl_LocalInvocationID.x ); row <= rowMax; row += int( 256u ) )
			{
				const int x = stampX0 + k - 2 * row, y = stampY0 + row;
				if ( ( pc.job->flags[ TmpIndex( cx, jl, x, y ) ] & ( FLAG_STAMP | FLAG_STAMP_CHANGED ) ) != 0 ) {
					StampUnpredicted( cx, j, jl, x, y, true );
				}
			}
			if ( gl_LocalInvocationID.x == 0 ) {
				pc.job->counters[ COUNTER_RESUME + j ] = uint( k );
				atomicAdd( pc.job->counters[ 6 ], 1u );
				atomicAdd( pc.job->counters[ 7 ], 1u );
				if ( pc.count != 0 ) {
					atomicAdd( pc.job->counters[ 2 ], 1u );
				}
			}
			return;
		}
		threadgroup_barrier( mem_flags::mem_threadgroup | mem_flags::mem_device );

		for ( int row = rowMin + int( gl_LocalInvocationID.x ); row <= rowMax; row += int( 256u ) )
		{
			/* only the stamps marked ahead, or with a luxel a previous stamp changed, may subsample */
			const int x = stampX0 + k - 2 * row, y = stampY0 + row;
			if ( ( pc.job->flags[ TmpIndex( cx, jl, x, y ) ] & ( FLAG_STAMP | FLAG_STAMP_CHANGED ) ) != 0 ) {
				LightStamp( cx, jl, light, x, y );
			}
		}
				threadgroup_barrier( mem_flags::mem_threadgroup | mem_flags::mem_device );
	}
	if ( gl_LocalInvocationID.x == 0 ) {
		pc.job->counters[ COUNTER_RESUME + j ] = RESUME_DONE;
	}
}

/* adds the lights to the lightmap in light order (AccumulateRawLightmapLight()) */
void LightAccumulate( CTX ){
	const uint index = gl_GlobalInvocationID.x;
	const int sw = pc.job->sw, sh = pc.job->sh;
	if ( index >= uint( sw * sh ) || pc.job->counters[ 7 ] != 0 ) {
		return; /* a light's walk paused: after the next round */
	}
	const int x = int( index ) % sw, y = int( index ) / sw;
	if ( LuxelCluster( cx, x, y ) < CLUSTER_NORMAL ) {
		return;
	}
	float4 luxel = pc.job->outs[ index ];
	for ( int j = 0; j < pc.job->numJobLights; ++j )
	{
		const JobLight jl = pc.job->jobLights[ j ];
		const int radius = jl.c.z;
		/* the luxels the light changed (its area), and the filter around them */
		if ( x < jl.a.z - radius || y < jl.a.w - radius || x >= jl.a.z + jl.b.x + radius || y >= jl.a.w + jl.b.y + radius ) {
			continue;
		}
		const bool negative = jl.c.w != 0;
		if ( radius != 0 ) {
			float3 averageColor = float3( 0 );
			float samples = 0;
			for ( int sy = y - radius; sy <= y + radius; ++sy )
			{
				if ( sy < 0 || sy >= sh ) {
					continue;
				}
				for ( int sx = x - radius; sx <= x + radius; ++sx )
				{
					if ( sx < 0 || sx >= sw ) {
						continue;
					}
					if ( LuxelCluster( cx, sx, sy ) < CLUSTER_NORMAL ) {
						continue;
					}
					float weight = ( abs( sx - x ) == radius ? 0.5 : 1.0 );
					weight *= ( abs( sy - y ) == radius ? 0.5 : 1.0 );
					const float3 value = InArea( cx, jl, sx, sy ) ? TmpValue( cx, TmpIndex( cx, jl, sx, sy ), sx, sy ).xyz : float3( 0 );
					averageColor += value * weight;
					samples += weight;
				}
			}
			if ( samples <= 0 ) {
				continue;
			}
			luxel.w = 1;
			const float3 average = float3( FDiv( cx, averageColor.x, samples ), FDiv( cx, averageColor.y, samples ), FDiv( cx, averageColor.z, samples ) );
			float3 sum = negative ? luxel.xyz - average : luxel.xyz + average;
			luxel.xyz = sum;
		}
		else
		{
			const float3 value = InArea( cx, jl, x, y ) ? TmpValue( cx, TmpIndex( cx, jl, x, y ), x, y ).xyz : float3( 0 );
			luxel.w = 1;
			float3 sum = negative ? luxel.xyz - value : luxel.xyz + value;
			luxel.xyz = sum;
		}
	}
	pc.job->outs[ index ] = luxel;
}


/* the kernels: KERNEL_* of the Vulkan shader */
#define KERNEL( name, body ) \
kernel void name( constant Constants& constants [[buffer( 0 )]], \
                  primitive_acceleration_structure accel [[buffer( 1 )]], \
                  uint3 globalId [[thread_position_in_grid]], uint3 localId [[thread_position_in_threadgroup]], \
                  uint3 groupId [[threadgroup_position_in_grid]], uint3 numGroups [[threadgroups_per_grid]] ){ \
	threadgroup uint walkSubsamples, unpredicted; \
	threadgroup int nextDiagonal; \
	Context cx; \
	cx.constants = &constants; \
	cx.accel = accel; \
	cx.globalId = globalId; \
	cx.localId = localId; \
	cx.groupId = groupId; \
	cx.numGroups = numGroups; \
	cx.walkSubsamples = &walkSubsamples; \
	cx.unpredicted = &unpredicted; \
	cx.nextDiagonal = &nextDiagonal; \
	body( cx ); \
}

KERNEL( kernelTrace, TraceRays )
KERNEL( kernelGatherRays, GatherRays )
KERNEL( kernelGatherReduce, GatherReduce )
KERNEL( kernelLightInitial, LightInitial )
KERNEL( kernelLightMark, LightMark )
KERNEL( kernelLightSubsample, LightSubsample )
KERNEL( kernelLightWalk, LightSupersample )
KERNEL( kernelLightArgs, LightArgs )
KERNEL( kernelLightAccumulate, LightAccumulate )
