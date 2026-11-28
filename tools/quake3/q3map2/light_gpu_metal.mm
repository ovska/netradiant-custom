/* -------------------------------------------------------------------------------

   -gpu on macOS: traces q3map2 -light rays with Metal ray tracing (build with Q3MAP2_METAL=yes)

   the Metal twin of light_gpu.cpp (Vulkan): the same API (light_gpu.h), batches and kernels. the
   shader (light_gpu_trace.metal, light_gpu_trace.comp in the Metal shading language) is embedded as
   source and compiled when -gpu starts. Apple GPUs share memory with the CPU, so the batches' buffers
   are written and read in place: no staging copies.

   ------------------------------------------------------------------------------- */

#include "light_gpu.h"

#ifdef Q3MAP2_METAL

#include "inout.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <limits>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <cstdlib>
#include <string>

#include "light_gpu_trace.metal.h"

namespace
{
struct Buffer
{
	id<MTLBuffer> buffer = nil;
	size_t size = 0;
	void *mapped = nullptr;
	uint64_t address = 0;
};

/* the shader's Constants (the Vulkan shader's push constants) */
struct Constants
{
	uint64_t rays, hits, surfaces, triangles, infos, nodes, paths, images;
	uint32_t count;
	int32_t headNode, numBspNodes;
	uint32_t skyFlag;
	uint32_t debugMode;
	uint32_t kernel;                            /* unused: a pipeline per kernel */
	uint64_t params;                            /* GatherParams */
	uint64_t job;                               /* LightJob */
	uint64_t world;                             /* WorldData */
};
static_assert( sizeof( Constants ) == 112 );

enum { KERNEL_TRACE = 0, KERNEL_GATHER_RAYS = 1, KERNEL_GATHER_REDUCE = 2, KERNEL_LIGHT_INITIAL = 3, KERNEL_LIGHT_ACCUMULATE = 5, KERNEL_LIGHT_MARK = 6, KERNEL_LIGHT_SUBSAMPLE = 7, KERNEL_LIGHT_WALK = 8, KERNEL_LIGHT_ARGS = 10, KERNEL_COUNT = 11 };
const char *const kernelNames[ KERNEL_COUNT ] = {
	"kernelTrace", "kernelGatherRays", "kernelGatherReduce", "kernelLightInitial", nullptr, "kernelLightAccumulate",
	"kernelLightMark", "kernelLightSubsample", "kernelLightWalk", nullptr, "kernelLightArgs",
};

/* World in the shader */
struct WorldData
{
	uint64_t nodes, planes, leafs, leafBrushes, brushes, sides, opaque, vis;
	int32_t hasVis, leafBytes, numOpaque, pad;
};
static_assert( sizeof( WorldData ) == 80 );

/* Job in the shader */
struct LightJob
{
	uint64_t luxels, tmp, sub, flags, outs, jobLights, lightClusters, lights, windings, counters, items, candidates, dispatchArgs;
	int32_t sw, sh, numJobLights, numLightClusters;
	int32_t recvShadows, numSurfaces, twoSided, testOcclusion;
	int32_t lightSamples, searchBoxSize, faster, lightAngleHL;
	int32_t oneSky, totalTmp, rayFlags, numItems;
	float linearScale;
	int32_t inlineBudget;
	uint64_t diagonals;
	int32_t walkBudget, gpuSamples;
	uint64_t deep;
};
static_assert( sizeof( LightJob ) == 200 );
static_assert( sizeof( GpuLight ) == 96 );
static_assert( sizeof( GpuLuxel ) == 32 );
static_assert( sizeof( GpuJobLight ) == 64 );

/* Params in the shader */
struct GatherParams
{
	uint64_t samples, vectors, values, outs;
	uint32_t numSamples, numVectors, mode;
	float rayLength, inhibitRadius;
	int32_t recvShadows, numSurfaces;
	uint32_t rayFlags, translucentFlag;
	float ooDepth;
};
static_assert( sizeof( GatherParams ) == 72 );
static_assert( sizeof( GpuGatherSample ) == 64 );
static_assert( sizeof( GpuGatherOut ) == 8 );
static_assert( sizeof( GpuRay ) == 80 );
static_assert( sizeof( GpuHit ) == 48 );
static_assert( sizeof( GpuTriangle ) == 80 );
static_assert( sizeof( GpuInfo ) == 32 );
static_assert( sizeof( GpuNode ) == 32 );

/* a set of buffers for one batch on its way through the GPU */
struct Slot
{
	uint32_t queue = 0;                         /* index in queues */
	Buffer rays, hits, surfaces;
	Buffer samples, vectors, params, outs;      /* gathers */
	Buffer values;                              /* gathers: a value per ray */
	Buffer jobLuxels, jobOuts, jobClusters, jobSurfaces, jobLights, jobTmp, jobSub, jobFlags, jobParams, jobCounters;
	Buffer jobItems, jobCandidates, jobArgs, jobDiagonals, jobDeep;
	std::array<const Buffer*, 23> all() const {
		return { &rays, &hits, &surfaces, &samples, &vectors, &params, &outs, &values,
		         &jobLuxels, &jobOuts, &jobClusters, &jobSurfaces, &jobLights, &jobTmp, &jobSub, &jobFlags, &jobParams, &jobCounters,
		         &jobItems, &jobCandidates, &jobArgs, &jobDiagonals, &jobDeep };
	}
};

id<MTLDevice> device = nil;
/* several queues: batches of different threads don't wait for each other */
const uint32_t maxQueues = 8;
id<MTLCommandQueue> queues[ maxQueues ];
uint32_t numQueues = 1;
id<MTLComputePipelineState> pipelines[ KERNEL_COUNT ];
id<MTLAccelerationStructure> accel = nil;

Buffer triangles, infos, nodes, paths, images;
Buffer worldNodes, worldPlanes, worldLeafs, worldLeafBrushes, worldBrushes, worldSides, worldOpaque, worldVis, worldData;
Buffer lightTable, lightWindings;
std::mutex sceneMutex;                          /* the scene buffers, replaced between passes */
GpuLightParams lightParams;
std::atomic<long long> statLightmaps, statLightmapFallbacks, statLightMicroseconds, statOverflowRays, statSolidOverflowRays, statUnpredictedStamps;
Constants sceneConstants;

std::mutex slotsMutex;
std::vector<std::unique_ptr<Slot>> allSlots;
std::vector<Slot*> freeSlots;

std::atomic<long long> statRays, statBatches, statMicroseconds, statShaderNanoseconds, statCopyMicroseconds;

/* the GPU stopped working during the compile (an error, out of memory, hung): the GPU isn't used any
   more and the CPU does the rest, from the work the GPU didn't finish */
std::atomic<bool> gpuFailed{ false };

void GpuFail( const char *what, const char *why ){
	if ( !gpuFailed.exchange( true ) ) {
		Sys_Warning( "-gpu: %s failed (%s), the CPU lights the rest of the map\n", what, why );
	}
}

/* the longest wait for a batch (env Q3MAP2_DEBUG_GPU_TIMEOUT, seconds) */
double BatchTimeout(){
	static const double seconds = getenv( "Q3MAP2_DEBUG_GPU_TIMEOUT" ) != nullptr ? atof( getenv( "Q3MAP2_DEBUG_GPU_TIMEOUT" ) ) : 60;
	return std::max( seconds, 0.001 );
}

/* the dispatch limits of the Vulkan path, kept so both backends split the work the same way */
const uint32_t maxGroupsX = 65535, maxGroupsY = 65535;

void DestroyBuffer( Buffer& b ){
	b = Buffer();                               /* ARC releases it */
}

/* shared memory buffers: the CPU writes and reads them in place. soft: a failure (out of memory) fails
   the GPU and returns false instead of stopping */
bool MakeBuffer( Buffer& b, size_t size, bool soft ){
	b = Buffer();
	b.size = std::max<size_t>( size, 16 );
	b.buffer = [device newBufferWithLength:b.size options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
	if ( b.buffer == nil ) {
		if ( !soft ) {
			Error( "-gpu: could not allocate %zu bytes on the GPU", b.size );
		}
		GpuFail( "a buffer allocation", "out of memory" );
		b = Buffer();
		return false;
	}
	b.mapped = [b.buffer contents];
	b.address = [b.buffer gpuAddress];
	return true;
}

/* batch buffers, grown as needed: false, the GPU failed */
bool EnsureBuffer( Buffer& b, size_t size ){
	if ( b.size < size ) {
		const size_t grown = std::max( size, b.size * 2 );
		return MakeBuffer( b, grown, true );
	}
	return true;
}

template<typename T>
Buffer Upload( const std::vector<T>& data ){
	Buffer b;
	MakeBuffer( b, data.size() * sizeof( T ), false );
	if ( !data.empty() ) {
		memcpy( b.mapped, data.data(), data.size() * sizeof( T ) );
	}
	return b;
}

/* false: the GPU failed */
bool WriteBuffer( Buffer& b, const void *source, size_t size ){
	if ( !EnsureBuffer( b, std::max<size_t>( size, 4 ) ) ) {
		return false;
	}
	const auto start = std::chrono::steady_clock::now();
	if ( size != 0 ) {
		memcpy( b.mapped, source, size );
	}
	statCopyMicroseconds += std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::steady_clock::now() - start ).count();
	return true;
}

void ReadBuffer( const Buffer& b, void *destination, size_t size, size_t offset = 0 ){
	const auto start = std::chrono::steady_clock::now();
	memcpy( destination, static_cast<const char*>( b.mapped ) + offset, size );
	statCopyMicroseconds += std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::steady_clock::now() - start ).count();
}

bool CreateDevice(){
	device = MTLCreateSystemDefaultDevice();
	if ( device == nil ) {
		Sys_Warning( "-gpu: no Metal GPU found\n" );
		return false;
	}
	if ( ![device supportsRaytracing] ) {
		Sys_Warning( "-gpu: %s has no Metal ray tracing\n", [[device name] UTF8String] );
		device = nil;
		return false;
	}
	numQueues = 4;
	/* debugging aid: env Q3MAP2_DEBUG_GPU_QUEUES sets the number of queues */
	if ( const char *forced = getenv( "Q3MAP2_DEBUG_GPU_QUEUES" ) ) {
		numQueues = std::clamp( uint32_t( atoi( forced ) ), 1u, maxQueues );
	}
	for ( uint32_t i = 0; i < numQueues; ++i )
	{
		queues[ i ] = [device newCommandQueueWithMaxCommandBufferCount:256];
		if ( queues[ i ] == nil ) {
			Sys_Warning( "-gpu: could not open %s\n", [[device name] UTF8String] );
			device = nil;
			return false;
		}
	}
	Sys_Printf( "-gpu: tracing on %s with Metal (%u queues)\n", [[device name] UTF8String], numQueues );
	return true;
}

bool CreatePipelines(){
	const auto start = std::chrono::steady_clock::now();
	NSString *source = [[NSString alloc] initWithBytes:light_gpu_trace_metal length:light_gpu_trace_metal_len encoding:NSUTF8StringEncoding];
	MTLCompileOptions *options = [MTLCompileOptions new];
	options.mathMode = MTLMathModeSafe;         /* IEEE float math, like the CPU's */
	options.languageVersion = MTLLanguageVersion3_1;
	NSError *error = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
	if ( library == nil ) {
		/* the first error (the description starts with the warnings) */
		std::string message = [[error localizedDescription] UTF8String];
		if ( const size_t e = message.find( "error:" ); e != std::string::npos ) {
			const size_t lineStart = message.rfind( '\n', e );
			message = message.substr( lineStart == std::string::npos ? 0 : lineStart + 1 );
			message = message.substr( 0, message.find( '\n' ) );
		}
		Sys_Warning( "-gpu: the Metal shader did not compile: %s\n", message.c_str() );
		return false;
	}
	for ( int k = 0; k < KERNEL_COUNT; ++k )
	{
		if ( kernelNames[ k ] == nullptr ) {
			continue;
		}
		id<MTLFunction> function = [library newFunctionWithName:@( kernelNames[ k ] )];
		pipelines[ k ] = function == nil ? nil : [device newComputePipelineStateWithFunction:function error:&error];
		if ( pipelines[ k ] == nil || [pipelines[ k ] maxTotalThreadsPerThreadgroup] < 256 ) {
			Sys_Warning( "-gpu: no Metal pipeline for %s: %s\n", kernelNames[ k ], error != nil ? [[error localizedDescription] UTF8String] : "too few threads" );
			return false;
		}
	}
	Sys_FPrintf( SYS_VRB, "-gpu: Metal shader compiled in %.2f s\n", std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count() );
	return true;
}

/* nullptr: the GPU failed */
Slot *AcquireSlot(){
	if ( gpuFailed ) {
		return nullptr;
	}
	std::lock_guard lock( slotsMutex );
	if ( !freeSlots.empty() ) {
		Slot *slot = freeSlots.back();
		freeSlots.pop_back();
		return slot;
	}
	auto slot = std::make_unique<Slot>();
	slot->queue = uint32_t( allSlots.size() % numQueues );
	allSlots.push_back( std::move( slot ) );
	return allSlots.back().get();
}

void ReleaseSlot( Slot *slot ){
	std::lock_guard lock( slotsMutex );
	freeSlots.push_back( slot );
}

/* the buffers a batch's shader may reach through pointers: the GPU needs them resident */
void UseBuffers( id<MTLComputeCommandEncoder> encoder, Slot *slot ){
	id<MTLResource> resources[ 64 ];
	NSUInteger n = 0;
	for ( const Buffer *b : { &triangles, &infos, &nodes, &paths, &images, &worldNodes, &worldPlanes, &worldLeafs, &worldLeafBrushes,
	                          &worldBrushes, &worldSides, &worldOpaque, &worldVis, &worldData, &lightTable, &lightWindings } )
	{
		if ( b->buffer != nil ) {
			resources[ n++ ] = b->buffer;
		}
	}
	for ( const Buffer *b : slot->all() )
	{
		if ( b->buffer != nil ) {
			resources[ n++ ] = b->buffer;
		}
	}
	[encoder useResources:resources count:n usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[encoder useResource:accel usage:MTLResourceUsageRead];
}

/* a batch's dispatches */
class Encoder
{
	id<MTLComputeCommandEncoder> m_encoder;
public:
	explicit Encoder( id<MTLComputeCommandEncoder> encoder ) : m_encoder( encoder ){
	}
	/* a workgroup of 256 threads per 256 threads */
	void dispatch( uint32_t kernel, const Constants& constants, size_t threads ){
		groups( kernel, constants, uint32_t( ( threads + 255 ) / 256 ), 1 );
	}
	void groups( uint32_t kernel, const Constants& constants, uint32_t x, uint32_t y ){
		if ( x == 0 || y == 0 ) {
			return;
		}
		[m_encoder setComputePipelineState:pipelines[ kernel ]];
		[m_encoder setBytes:&constants length:sizeof( constants ) atIndex:0];
		[m_encoder dispatchThreadgroups:MTLSizeMake( x, y, 1 ) threadsPerThreadgroup:MTLSizeMake( 256, 1, 1 )];
	}
	void indirect( uint32_t kernel, const Constants& constants, const Buffer& args ){
		[m_encoder setComputePipelineState:pipelines[ kernel ]];
		[m_encoder setBytes:&constants length:sizeof( constants ) atIndex:0];
		[m_encoder dispatchThreadgroupsWithIndirectBuffer:args.buffer indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake( 256, 1, 1 )];
	}
	/* a dispatch's writes are seen by the next one */
	void barrier(){
		[m_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
	}
};

/* records a batch's dispatches, runs them and waits; false: the GPU failed, the batch's results aren't there */
template<typename Record>
bool RunBatch( Slot *slot, Record&& record ){
	/* debugging aid: env Q3MAP2_DEBUG_GPU_FAIL=<n> fails the GPU at its nth batch, to test the CPU taking over */
	static const long long failAt = getenv( "Q3MAP2_DEBUG_GPU_FAIL" ) != nullptr ? atoll( getenv( "Q3MAP2_DEBUG_GPU_FAIL" ) ) : 0;
	static std::atomic<long long> batchCount;
	if ( failAt > 0 && ++batchCount == failAt ) {
		GpuFail( "a batch", "test failure, env Q3MAP2_DEBUG_GPU_FAIL" );
	}
	if ( gpuFailed ) {
		return false;
	}
	@autoreleasepool
	{
		id<MTLCommandBuffer> cmd = [queues[ slot->queue ] commandBufferWithUnretainedReferences];
		id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
		if ( cmd == nil || encoder == nil ) {
			GpuFail( "a batch", "no command buffer" );
			return false;
		}
		[encoder setAccelerationStructure:accel atBufferIndex:1];
		UseBuffers( encoder, slot );
		Encoder e( encoder );
		record( e );
		[encoder endEncoding];

		dispatch_semaphore_t done = dispatch_semaphore_create( 0 );
		[cmd addCompletedHandler:^( id<MTLCommandBuffer> ){
			dispatch_semaphore_signal( done );
		}];
		[cmd commit];
		/* a batch the GPU doesn't finish in time (it hung): the GPU may still be at it, so the slot and its
		   buffers are never used or freed again */
		if ( dispatch_semaphore_wait( done, dispatch_time( DISPATCH_TIME_NOW, int64_t( BatchTimeout() * 1e9 ) ) ) != 0 ) {
			GpuFail( "a batch", "the GPU did not finish its work in time" );
			return false;
		}
		if ( [cmd status] != MTLCommandBufferStatusCompleted ) {
			GpuFail( "a batch", [cmd error] != nil ? [[[cmd error] localizedDescription] UTF8String] : "command buffer error" );
			return false;
		}
		if ( [cmd GPUEndTime] > [cmd GPUStartTime] ) {
			statShaderNanoseconds += (long long)( ( [cmd GPUEndTime] - [cmd GPUStartTime] ) * 1e9 );
		}
	}
	return true;
}

bool DispatchFits( size_t threads ){
	return ( threads + 255 ) / 256 <= maxGroupsX;
}
}

bool GpuSetup( const GpuScene& scene ){
	const auto start = std::chrono::steady_clock::now();
	if ( scene.triangles.empty() ) {
		Sys_Warning( "-gpu: no triangles to trace, using the CPU\n" );
		return false;
	}
	@autoreleasepool
	{
		if ( !CreateDevice() || !CreatePipelines() ) {
			Sys_Warning( "-gpu: using the CPU\n" );
			device = nil;
			return false;
		}

		triangles = Upload( scene.triangles );
		infos = Upload( scene.infos );
		nodes = Upload( scene.nodes );
		paths = Upload( scene.paths );
		images = Upload( scene.images );

		/* the triangles, not opaque: the shader tests every candidate */
		const NSUInteger numTriangles = scene.triangles.size();
		id<MTLBuffer> vertices = [device newBufferWithBytes:scene.vertices.data() length:scene.vertices.size() * sizeof( float ) options:MTLResourceStorageModeShared];
		MTLAccelerationStructureTriangleGeometryDescriptor *geometry = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
		geometry.vertexBuffer = vertices;
		geometry.vertexStride = 3 * sizeof( float );
		geometry.vertexFormat = MTLAttributeFormatFloat3;
		geometry.triangleCount = numTriangles;
		geometry.opaque = NO;
		geometry.allowDuplicateIntersectionFunctionInvocation = NO;
		MTLPrimitiveAccelerationStructureDescriptor *descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
		descriptor.geometryDescriptors = @[ geometry ];
		const MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:descriptor];
		id<MTLAccelerationStructure> built = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
		id<MTLBuffer> scratch = [device newBufferWithLength:std::max<NSUInteger>( sizes.buildScratchBufferSize, 16 ) options:MTLResourceStorageModePrivate];
		id<MTLBuffer> compactedSize = [device newBufferWithLength:sizeof( uint32_t ) options:MTLResourceStorageModeShared];
		if ( built == nil || scratch == nil || compactedSize == nil ) {
			Error( "-gpu: no memory for the acceleration structure" );
		}
		id<MTLCommandBuffer> cmd = [queues[ 0 ] commandBuffer];
		id<MTLAccelerationStructureCommandEncoder> encoder = [cmd accelerationStructureCommandEncoder];
		[encoder buildAccelerationStructure:built descriptor:descriptor scratchBuffer:scratch scratchBufferOffset:0];
		[encoder writeCompactedAccelerationStructureSize:built toBuffer:compactedSize offset:0];
		[encoder endEncoding];
		[cmd commit];
		[cmd waitUntilCompleted];
		if ( [cmd status] != MTLCommandBufferStatusCompleted ) {
			Error( "-gpu: the acceleration structure build failed" );
		}
		accel = [device newAccelerationStructureWithSize:*static_cast<const uint32_t*>( [compactedSize contents] )];
		cmd = [queues[ 0 ] commandBuffer];
		encoder = [cmd accelerationStructureCommandEncoder];
		[encoder copyAndCompactAccelerationStructure:built toAccelerationStructure:accel];
		[encoder endEncoding];
		[cmd commit];
		[cmd waitUntilCompleted];
		if ( [cmd status] != MTLCommandBufferStatusCompleted ) {
			Error( "-gpu: the acceleration structure compaction failed" );
		}

		/* the bsp tree, brushes and pvs */
		{
			const GpuWorld& w = scene.world;
			worldNodes = Upload( w.nodes );
			worldPlanes = Upload( w.planes );
			worldLeafs = Upload( w.leafs );
			worldLeafBrushes = Upload( w.leafBrushes );
			worldBrushes = Upload( w.brushes );
			worldSides = Upload( w.sides );
			worldOpaque = Upload( w.opaque );
			worldVis = Upload( w.vis );
			WorldData data;
			data.nodes = worldNodes.address;
			data.planes = worldPlanes.address;
			data.leafs = worldLeafs.address;
			data.leafBrushes = worldLeafBrushes.address;
			data.brushes = worldBrushes.address;
			data.sides = worldSides.address;
			data.opaque = worldOpaque.address;
			data.vis = worldVis.address;
			data.hasVis = w.hasVis;
			data.leafBytes = w.leafBytes;
			data.numOpaque = int32_t( w.opaque.size() );
			data.pad = 0;
			worldData = Upload( std::vector<WorldData>{ data } );
		}

		sceneConstants = {};
		sceneConstants.triangles = triangles.address;
		sceneConstants.infos = infos.address;
		sceneConstants.nodes = nodes.address;
		sceneConstants.paths = paths.address;
		sceneConstants.images = images.address;
		sceneConstants.headNode = scene.headNode;
		sceneConstants.numBspNodes = scene.numBspNodes;
		sceneConstants.skyFlag = scene.skyFlag;
		sceneConstants.world = worldData.address;
		/* debugging aid: env Q3MAP2_DEBUG_GPU_MODE skips parts of the shader's work (see light_gpu_trace.metal) */
		if ( const char *mode = getenv( "Q3MAP2_DEBUG_GPU_MODE" ) ) {
			sceneConstants.debugMode = uint32_t( atoi( mode ) );
		}

		const size_t bytes = triangles.size + infos.size + nodes.size + paths.size + images.size + [accel size];
		Sys_Printf( "%9lu GPU triangles, %.1f MB on the GPU, set up in %.2f s\n", (unsigned long)numTriangles, bytes / ( 1024.0 * 1024.0 ),
		            std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count() );
	}
	return true;
}

namespace
{
const size_t maxPerDispatch = size_t( 65535 ) * 64;
}

bool GpuFailed(){
	return gpuFailed;
}

/* a batch costs about a fraction of a millisecond however small: env Q3MAP2_DEBUG_GPU_MINGATHER */
size_t GpuMinGatherRays(){
	static const size_t minRays = getenv( "Q3MAP2_DEBUG_GPU_MINGATHER" ) != nullptr ? atoll( getenv( "Q3MAP2_DEBUG_GPU_MINGATHER" ) ) : 16384;
	return minRays;
}

/* -samples the GPU subsamples luxels to (env Q3MAP2_DEBUG_GPU_SAMPLES, 1 to 5: MAX_SUBSAMPLE_DEPTH 4 in
   light_gpu_trace.metal); the GPU is slow at the deep subsampling of the luxels needing more, which the CPU
   does between rounds (GpuLightmapJob::subsampleDeep): one GPU thread subsamples a whole luxel */
static int GpuSamplesLimit(){
	static const int samples = std::clamp( getenv( "Q3MAP2_DEBUG_GPU_SAMPLES" ) != nullptr ? atoi( getenv( "Q3MAP2_DEBUG_GPU_SAMPLES" ) ) : 3, 1, 5 );
	return samples;
}

int GpuMaxLightSamples( bool subsampleDeep ){
	return subsampleDeep ? std::numeric_limits<int>::max() : 4;
}

void GpuTrace( const GpuRay *rays, GpuHit *hits, size_t count, const int *surfaces, size_t numSurfaces ){
	if ( count == 0 ) {
		return;
	}
	/* the GPU failed: the CPU traces the rays (GpuTraceBatch::apply()) */
	const auto failed = [&](){
		for ( size_t i = 0; i < count; ++i )
		{
			hits[ i ] = GpuHit{};
			hits[ i ].status = GPU_HIT_OVERFLOW;
		}
	};
	const auto start = std::chrono::steady_clock::now();
	Slot *slot = AcquireSlot();
	if ( slot == nullptr || !WriteBuffer( slot->surfaces, surfaces, numSurfaces * sizeof( int ) ) ) {
		failed();
		return;
	}

	for ( size_t first = 0; first < count; first += maxPerDispatch )
	{
		const size_t n = std::min( count - first, maxPerDispatch );
		if ( !WriteBuffer( slot->rays, rays + first, n * sizeof( GpuRay ) )
		  || !EnsureBuffer( slot->hits, n * sizeof( GpuHit ) ) ) {
			failed();
			return;
		}

		Constants constants = sceneConstants;
		constants.rays = slot->rays.address;
		constants.hits = slot->hits.address;
		constants.surfaces = slot->surfaces.address;
		constants.count = uint32_t( n );
		if ( !RunBatch( slot, [&]( Encoder& e ){
			e.dispatch( KERNEL_TRACE, constants, n );
		} ) ) {
			failed();
			return;
		}
		ReadBuffer( slot->hits, hits + first, n * sizeof( GpuHit ) );
	}

	ReleaseSlot( slot );
	statRays += count;
	++statBatches;
	statMicroseconds += std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::steady_clock::now() - start ).count();
}

void GpuGather( const GpuGatherParams& params, const GpuGatherSample *samples, size_t count, GpuGatherOut *outs ){
	if ( count == 0 || params.numVectors <= 0 ) {
		return;
	}
	/* the GPU failed: the CPU computes the samples (GPU_GATHER_OVERFLOW) */
	const auto failed = [&](){
		for ( size_t i = 0; i < count; ++i )
			outs[ i ] = GpuGatherOut{ 0, GPU_GATHER_OVERFLOW };
	};
	const auto start = std::chrono::steady_clock::now();
	Slot *slot = AcquireSlot();
	std::vector<float> vectors( params.numVectors * 4, 0.0f );
	for ( int i = 0; i < params.numVectors; ++i )
		std::copy_n( params.vectors + i * 3, 3, vectors.begin() + i * 4 );
	if ( slot == nullptr
	  || !WriteBuffer( slot->surfaces, params.surfaces, params.numSurfaces * sizeof( int ) )
	  || !WriteBuffer( slot->vectors, vectors.data(), vectors.size() * sizeof( float ) ) ) {
		failed();
		return;
	}

	const size_t maxSamples = std::max<size_t>( 1, maxPerDispatch / params.numVectors );
	for ( size_t first = 0; first < count; first += maxSamples )
	{
		const size_t n = std::min( count - first, maxSamples );
		if ( !WriteBuffer( slot->samples, samples + first, n * sizeof( GpuGatherSample ) )
		  || !EnsureBuffer( slot->values, n * params.numVectors * 16 )
		  || !EnsureBuffer( slot->outs, n * sizeof( GpuGatherOut ) ) ) {
			failed();
			return;
		}

		GatherParams gather;
		gather.samples = slot->samples.address;
		gather.vectors = slot->vectors.address;
		gather.values = slot->values.address;
		gather.outs = slot->outs.address;
		gather.numSamples = uint32_t( n );
		gather.numVectors = uint32_t( params.numVectors );
		gather.mode = uint32_t( params.mode );
		gather.rayLength = params.rayLength;
		gather.inhibitRadius = params.inhibitRadius;
		gather.recvShadows = params.recvShadows;
		gather.numSurfaces = params.numSurfaces;
		gather.rayFlags = params.rayFlags;
		gather.translucentFlag = params.translucentFlag;
		gather.ooDepth = params.ooDepth;
		if ( !WriteBuffer( slot->params, &gather, sizeof( gather ) ) ) {
			failed();
			return;
		}

		Constants constants = sceneConstants;
		constants.surfaces = slot->surfaces.address;
		constants.params = slot->params.address;
		if ( !RunBatch( slot, [&]( Encoder& e ){
			e.dispatch( KERNEL_GATHER_RAYS, constants, n * params.numVectors );
			e.barrier();
			e.dispatch( KERNEL_GATHER_REDUCE, constants, n );
		} ) ) {
			failed();
			return;
		}
		ReadBuffer( slot->outs, outs + first, n * sizeof( GpuGatherOut ) );
	}

	ReleaseSlot( slot );
	statRays += count * params.numVectors;
	++statBatches;
	statMicroseconds += std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::steady_clock::now() - start ).count();
}

/* between passes: no batch runs (the callers set these up before lighting) */
void GpuSetInfos( const std::vector<GpuInfo>& newInfos ){
	if ( device == nil || gpuFailed ) {
		return;
	}
	infos = Upload( newInfos );
	sceneConstants.infos = infos.address;
}

void GpuSetLights( const std::vector<GpuLight>& lights, const std::vector<float>& windings, const GpuLightParams& params ){
	if ( device == nil || gpuFailed ) {
		return;
	}
	lightTable = Upload( lights );
	lightWindings = Upload( windings );
	lightParams = params;
}

namespace
{
/* luxels of per-light buffers in one batch */
const size_t maxJobTmp = size_t( 1 ) << 21;
/* supersampling rounds for the luxels the walk didn't predict (env Q3MAP2_DEBUG_GPU_ROUNDS) */
const int subsampleRounds = getenv( "Q3MAP2_DEBUG_GPU_ROUNDS" ) != nullptr ? std::max( 1, atoi( getenv( "Q3MAP2_DEBUG_GPU_ROUNDS" ) ) ) : 256;
std::atomic<long long> statPausedLights;
/* luxels the walk of a light may subsample itself per round, one per stamp thread, before it pauses (env Q3MAP2_DEBUG_GPU_INLINE) */
const int inlineBudget = getenv( "Q3MAP2_DEBUG_GPU_INLINE" ) != nullptr ? std::max( 0, atoi( getenv( "Q3MAP2_DEBUG_GPU_INLINE" ) ) ) : 4096;
/* stamp diagonals a light's walk may visit per supersampling round (env Q3MAP2_DEBUG_GPU_WALK), see light_gpu.cpp */
const int walkBudget = getenv( "Q3MAP2_DEBUG_GPU_WALK" ) != nullptr ? std::max( 1, atoi( getenv( "Q3MAP2_DEBUG_GPU_WALK" ) ) ) : 256;
std::atomic<long long> statLimitLightmaps, statFailedLightmaps;
std::atomic<long long> statDeepLuxels, statDeepMicroseconds;
}

bool GpuIlluminateLightmap( const GpuLightmapJob& job ){
	if ( lightTable.buffer == nil || gpuFailed ) {
		return false;
	}
	const size_t numLuxels = size_t( job.sw ) * job.sh;
	/* the accumulation dispatch: a thread per luxel */
	if ( !DispatchFits( numLuxels ) ) {
		++statLimitLightmaps;
		return false;
	}
	const auto start = std::chrono::steady_clock::now();
	Slot *slot = AcquireSlot();
	if ( slot == nullptr ) {
		return false;
	}
	/* the GPU failed: the CPU does the lightmap (and the GPU isn't used any more, the slot neither) */
	const auto failed = [&](){
		++statFailedLightmaps;
		return false;
	};

	/* the luxels to subsample to this many samples on the GPU, deeper by job.subsampleDeep (the deep luxels) */
	const int gpuSamples = job.subsampleDeep != nullptr ? std::min( lightParams.lightSamples, GpuSamplesLimit() ) : lightParams.lightSamples;
	if ( gpuSamples > 5 ) {
		ReleaseSlot( slot );
		return false;                           /* past MAX_SUBSAMPLE_DEPTH, with no CPU to go deeper */
	}
	const bool deepOnCpu = gpuSamples < lightParams.lightSamples;
	const size_t countersSize = 64 + size_t( job.numLights ) * 4; /* counters (COUNTER_* in the shader), then a resume diagonal per light */
	if ( !EnsureBuffer( slot->jobLuxels, numLuxels * sizeof( GpuLuxel ) )
	  || !EnsureBuffer( slot->jobOuts, numLuxels * 16 )
	  || !EnsureBuffer( slot->jobClusters, std::max( job.numLightClusters, 1 ) * sizeof( int ) )
	  || !EnsureBuffer( slot->jobSurfaces, std::max( job.numSurfaces, 1 ) * sizeof( int ) )
	  || !EnsureBuffer( slot->jobParams, sizeof( LightJob ) )
	  || !EnsureBuffer( slot->jobCounters, countersSize )
	  || !EnsureBuffer( slot->jobArgs, 16 ) ) {
		return failed();
	}
	char *const counterBytes = static_cast<char*>( slot->jobCounters.mapped );

	/* batches of lights, their per-light buffers within maxJobTmp luxels, and no more lights than
	   workgroups of a dispatch (the walk: a workgroup per light) */
	std::vector<GpuJobLight> lights( job.lights, job.lights + job.numLights );
	bool first = true;
	uint32_t counters[ 16 ] = {};
	for ( size_t begin = 0; begin < lights.size(); )
	{
		size_t end = begin;
		size_t totalTmp = 0;
		while ( end < lights.size() && end - begin < maxGroupsX && ( end == begin || totalTmp + size_t( lights[ end ].aw ) * lights[ end ].ah <= maxJobTmp ) )
		{
			lights[ end ].tmpOffset = int( totalTmp );
			totalTmp += size_t( lights[ end ].aw ) * lights[ end ].ah;
			++end;
		}
		/* a bit per stamp diagonal of each light (x + 2y in its area) */
		size_t diagonalWords = 0;
		for ( size_t l = begin; l < end; ++l )
		{
			lights[ l ].pad[ 0 ] = int( diagonalWords );
			diagonalWords += ( size_t( lights[ l ].aw ) + 2 * size_t( lights[ l ].ah ) ) / 32 + 1;
		}
		const int numJobLights = int( end - begin );

		/* work items: the tiles of the lights' regions */
		std::vector<int> items;
		for ( size_t l = begin; l < end; ++l )
		{
			for ( int k = 0; k < lights[ l ].tileCount; ++k )
			{
				const int t = job.tiles[ lights[ l ].tileOffset + k ];
				items.insert( items.end(), { int( l - begin ), t % job.tilesW, t / job.tilesW, 0 } );
			}
		}
		const uint32_t numItems = uint32_t( items.size() / 4 );
		/* a workgroup per item, in rows (the shader skips the workgroups past the last item, WorkItemIndex()) */
		const uint32_t itemsX = std::min( numItems, maxGroupsX );
		const uint32_t itemsY = itemsX == 0 ? 0 : uint32_t( ( size_t( numItems ) + itemsX - 1 ) / itemsX );
		if ( itemsY > maxGroupsY || !DispatchFits( totalTmp ) ) {
			ReleaseSlot( slot );
			++statLimitLightmaps;
			return false;
		}
		if ( !EnsureBuffer( slot->jobItems, std::max<size_t>( items.size(), 4 ) * sizeof( int ) )
		  || !EnsureBuffer( slot->jobCandidates, std::max<size_t>( totalTmp, 1 ) * 8 )
		  || !EnsureBuffer( slot->jobDiagonals, diagonalWords * 4 )
		  || !EnsureBuffer( slot->jobLights, numJobLights * sizeof( GpuJobLight ) )
		  || !EnsureBuffer( slot->jobTmp, std::max<size_t>( totalTmp, 1 ) * 16 )
		  || !EnsureBuffer( slot->jobSub, std::max<size_t>( totalTmp, 1 ) * 16 )
		  || !EnsureBuffer( slot->jobFlags, std::max<size_t>( totalTmp, 1 ) * 4 )
		  || !EnsureBuffer( slot->jobDeep, std::max<size_t>( totalTmp, 1 ) * 8 ) ) {
			return failed();
		}

		LightJob params{};
		params.luxels = slot->jobLuxels.address;
		params.tmp = slot->jobTmp.address;
		params.sub = slot->jobSub.address;
		params.flags = slot->jobFlags.address;
		params.outs = slot->jobOuts.address;
		params.jobLights = slot->jobLights.address;
		params.lightClusters = slot->jobClusters.address;
		params.lights = lightTable.address;
		params.windings = lightWindings.address;
		params.counters = slot->jobCounters.address;
		params.items = slot->jobItems.address;
		params.candidates = slot->jobCandidates.address;
		params.diagonals = slot->jobDiagonals.address;
		params.dispatchArgs = slot->jobArgs.address;
		params.numItems = int32_t( numItems );
		params.sw = job.sw;
		params.sh = job.sh;
		params.numJobLights = numJobLights;
		params.numLightClusters = job.numLightClusters;
		params.recvShadows = job.recvShadows;
		params.numSurfaces = job.numSurfaces;
		params.twoSided = job.twoSided;
		params.testOcclusion = lightParams.testOcclusion;
		params.lightSamples = lightParams.lightSamples;
		params.searchBoxSize = lightParams.searchBoxSize;
		params.faster = lightParams.faster;
		params.lightAngleHL = lightParams.lightAngleHL;
		params.oneSky = lightParams.oneSky;
		params.totalTmp = int32_t( totalTmp );
		params.rayFlags = int32_t( lightParams.rayFlags );
		params.linearScale = lightParams.linearScale;
		/* a luxel subsampled inline could be deep: they all wait for a round */
		params.inlineBudget = deepOnCpu ? 0 : inlineBudget;
		params.walkBudget = walkBudget;
		params.gpuSamples = gpuSamples;
		params.deep = slot->jobDeep.address;

		Constants constants = sceneConstants;
		constants.surfaces = slot->jobSurfaces.address;
		constants.job = slot->jobParams.address;

		/* a supersampling round: subsample the candidates added since the last round, walk the lights on;
		   a walk needing more luxels pauses its light (counters[ 7 ]) */
		const auto recordRound = [&]( Encoder& e, bool lastRound ){
			constants.count = 0;
			e.dispatch( KERNEL_LIGHT_ARGS, constants, 1 );
			e.barrier();
			e.indirect( KERNEL_LIGHT_SUBSAMPLE, constants, slot->jobArgs );
			e.barrier();
			constants.count = lastRound ? 1 : 0;
			e.groups( KERNEL_LIGHT_WALK, constants, uint32_t( numJobLights ), 1 );
			e.barrier();
			constants.count = 0;
		};
		/* adds the lights to the luxels unless a walk paused */
		const auto recordFinish = [&]( Encoder& e ){
			e.dispatch( KERNEL_LIGHT_ACCUMULATE, constants, numLuxels );
		};
		const bool supersample = lightParams.lightSamples > 1;

		/* the deep luxels the last batch found, subsampled on the CPU for the next round (FLAG_DEEP_DONE) */
		uint32_t deepDone = 0;
		const auto subsampleDeep = [&](){
			const uint32_t deepCount = counters[ 8 ];
			if ( deepCount <= deepDone ) {
				return;
			}
			const auto deepStart = std::chrono::steady_clock::now();
			const uint32_t *entries = static_cast<const uint32_t*>( slot->jobDeep.mapped );
			uint32_t *flags = static_cast<uint32_t*>( slot->jobFlags.mapped );
			const float *tmp = static_cast<const float*>( slot->jobTmp.mapped );
			float *sub = static_cast<float*>( slot->jobSub.mapped );
			std::vector<GpuDeepLuxel> deep( deepCount - deepDone );
			for ( size_t k = 0; k < deep.size(); ++k )
			{
				const uint32_t index = entries[ 2 * ( deepDone + k ) ];
				const size_t l = begin + entries[ 2 * ( deepDone + k ) + 1 ];
				const GpuJobLight& jl = lights[ l ];
				const int local = int( index ) - jl.tmpOffset;
				GpuDeepLuxel& d = deep[ k ];
				d.light = int( l );
				d.x = jl.ax0 + local % jl.aw;
				d.y = jl.ay0 + local / jl.aw;
				/* TmpValue() */
				if ( flags[ index ] & 64 ) {
					std::copy_n( tmp + size_t( index ) * 4, 4, d.value );
				}
				else{
					d.value[ 0 ] = d.value[ 1 ] = d.value[ 2 ] = 0;
					d.value[ 3 ] = job.luxels[ size_t( d.y ) * job.sw + d.x ].cluster >= 0 ? 1 : 0;
				}
			}
			job.subsampleDeep( job.subsampleContext, deep.data(), deep.size() );
			for ( size_t k = 0; k < deep.size(); ++k )
			{
				const uint32_t index = entries[ 2 * ( deepDone + k ) ];
				std::copy_n( deep[ k ].value, 4, sub + size_t( index ) * 4 );
				flags[ index ] |= 256;                  /* FLAG_DEEP_DONE */
			}
			statDeepLuxels += deep.size();
			statDeepMicroseconds += std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::steady_clock::now() - deepStart ).count();
			deepDone = deepCount;
		};

		/* luxels without light, the candidates and the rounds' state */
		memset( slot->jobFlags.mapped, 0, std::max<size_t>( totalTmp, 1 ) * 4 );
		memset( slot->jobDiagonals.mapped, 0, diagonalWords * 4 );
		if ( first ) {
			memset( counterBytes, 0, countersSize );
			memcpy( slot->jobLuxels.mapped, job.luxels, numLuxels * sizeof( GpuLuxel ) );
			memcpy( slot->jobOuts.mapped, job.superLuxels, numLuxels * 16 );
			if ( job.numLightClusters > 0 ) {
				memcpy( slot->jobClusters.mapped, job.lightClusters, job.numLightClusters * sizeof( int ) );
			}
			if ( job.numSurfaces > 0 ) {
				memcpy( slot->jobSurfaces.mapped, job.surfaces, job.numSurfaces * sizeof( int ) );
			}
		}
		else{
			/* keeping the fallback counters and the paused lights */
			memset( counterBytes + 12, 0, 12 );
			memset( counterBytes + 28, 0, countersSize - 28 );
		}
		memcpy( slot->jobLights.mapped, lights.data() + begin, numJobLights * sizeof( GpuJobLight ) );
		memcpy( slot->jobItems.mapped, items.data(), items.size() * sizeof( int ) );
		memcpy( slot->jobParams.mapped, &params, sizeof( params ) );

		const bool ran = RunBatch( slot, [&]( Encoder& e ){
			/* a workgroup per work item */
			e.groups( KERNEL_LIGHT_INITIAL, constants, itemsX, itemsY );
			e.barrier();
			if ( supersample ) {
				/* supersampling: mark the stamps, subsample their luxels ahead, then walk the stamps in order */
				e.groups( KERNEL_LIGHT_MARK, constants, itemsX, itemsY );
				e.barrier();
				recordRound( e, subsampleRounds == 1 );
			}
			recordFinish( e );
		} );
		if ( !ran ) {
			return failed();
		}
		/* paused lights: more rounds, only for the lightmaps needing them */
		ReadBuffer( slot->jobCounters, counters, sizeof( counters ) );
		subsampleDeep();
		for ( int round = 1; supersample && counters[ 7 ] != 0 && counters[ 2 ] == 0 && round < subsampleRounds; ++round )
		{
			memset( counterBytes + 28, 0, 4 );
			if ( !RunBatch( slot, [&]( Encoder& e ){
				recordRound( e, round == subsampleRounds - 1 );
				recordFinish( e );
			} ) ) {
				return failed();
			}
			ReadBuffer( slot->jobCounters, counters, sizeof( counters ) );
			subsampleDeep();
		}
		first = false;
		begin = end;
		if ( counters[ 0 ] != 0 || counters[ 1 ] != 0 || counters[ 2 ] != 0 ) {
			break; /* the CPU does the lightmap */
		}
	}

	bool ok = true;
	if ( job.numLights != 0 ) {
		statPausedLights += counters[ 6 ];
		statOverflowRays += counters[ 0 ];
		statSolidOverflowRays += counters[ 1 ];
		statUnpredictedStamps += counters[ 2 ];
		if ( counters[ 0 ] != 0 || counters[ 1 ] != 0 || counters[ 2 ] != 0 ) {
			ok = false;
			++statLightmapFallbacks;
		}
		else{
			ReadBuffer( slot->jobOuts, job.superLuxels, numLuxels * 16 );
		}
	}
	ReleaseSlot( slot );
	++statLightmaps;
	statLightMicroseconds += std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::steady_clock::now() - start ).count();
	return ok;
}

/* CPU and GPU light side by side: the GPU takes the big lightmaps (luxels times lights of at least
   env Q3MAP2_DEBUG_GPU_MINWORK, 3e5: lower than the Vulkan path's 1e7, the GPU shares the CPU's memory),
   small ones are faster on the CPU (a lightmap costs the GPU most of a millisecond however small).
   env Q3MAP2_DEBUG_GPU_INFLIGHT limits the lightmaps on the GPU at once (0: no limit) */
namespace
{
std::atomic<int> lightInFlight;
std::atomic<long long> statCpuLightmaps;
std::atomic<double> statCpuWork, statGpuWork;
}

bool GpuBeginLightmap( double work ){
	static const int limit = getenv( "Q3MAP2_DEBUG_GPU_INFLIGHT" ) != nullptr ? atoi( getenv( "Q3MAP2_DEBUG_GPU_INFLIGHT" ) ) : 0;
	static const double minWork = getenv( "Q3MAP2_DEBUG_GPU_MINWORK" ) != nullptr ? atof( getenv( "Q3MAP2_DEBUG_GPU_MINWORK" ) ) : 3e5;
	if ( work < minWork ) {
		++statCpuLightmaps;
		statCpuWork += work;
		return false;
	}
	if ( limit > 0 ) {
		int n = lightInFlight.load();
		do
		{
			if ( n >= limit ) {
				++statCpuLightmaps;
				statCpuWork += work;
				return false;
			}
		} while ( !lightInFlight.compare_exchange_weak( n, n + 1 ) );
	}
	statGpuWork += work;
	return true;
}

void GpuEndLightmap(){
	static const int limit = getenv( "Q3MAP2_DEBUG_GPU_INFLIGHT" ) != nullptr ? atoi( getenv( "Q3MAP2_DEBUG_GPU_INFLIGHT" ) ) : 0;
	if ( limit > 0 ) {
		--lightInFlight;
	}
}

void GpuShutdown(){
	if ( device == nil ) {
		return;
	}
	Sys_Printf( "%9lld lightmaps lit on the CPU while the GPU was busy (work: CPU %.3g, GPU %.3g luxel lights)\n", statCpuLightmaps.load(), statCpuWork.load(), statGpuWork.load() );
	Sys_Printf( "%9lld GPU rays in %lld batches: %.2f s on the GPU, %.1f s in batches and %.1f s copying (summed over threads)\n",
	            statRays.load(), statBatches.load(), statShaderNanoseconds.load() * 1e-9, statMicroseconds.load() * 1e-6, statCopyMicroseconds.load() * 1e-6 );
	Sys_Printf( "%9lld lightmaps lit on the GPU (%.1f s summed over threads), %lld redone on the CPU (rays with too many surfaces %lld, too deep in the bsp %lld, lights with too many unpredicted subsamples %lld)\n",
	            statLightmaps.load(), statLightMicroseconds.load() * 1e-6, statLightmapFallbacks.load(), statOverflowRays.load(), statSolidOverflowRays.load(), statUnpredictedStamps.load() );
	Sys_Printf( "%9lld light walks paused for another subsampling round (%d rounds)\n", statPausedLights.load(), subsampleRounds );
	if ( statDeepLuxels != 0 ) {
		Sys_Printf( "%9lld luxels subsampled past %d samples on the CPU (%.1f s summed over threads)\n", statDeepLuxels.load(), GpuSamplesLimit(), statDeepMicroseconds.load() * 1e-6 );
	}
	if ( statLimitLightmaps != 0 ) {
		Sys_Printf( "%9lld lightmaps lit on the CPU, beyond the GPU's dispatch limits\n", statLimitLightmaps.load() );
	}
	if ( gpuFailed ) {
		/* the GPU may still be busy or hung: its objects are left, freed at exit */
		Sys_Printf( "%9lld lightmaps redone on the CPU when the GPU failed\n", statFailedLightmaps.load() );
		return;
	}
	allSlots.clear();
	freeSlots.clear();
	for ( Buffer *b : { &triangles, &infos, &nodes, &paths, &images,
	                    &worldNodes, &worldPlanes, &worldLeafs, &worldLeafBrushes, &worldBrushes, &worldSides, &worldOpaque, &worldVis, &worldData,
	                    &lightTable, &lightWindings } )
		DestroyBuffer( *b );
	accel = nil;
	for ( auto& p : pipelines )
		p = nil;
	for ( auto& q : queues )
		q = nil;
	device = nil;
}

#endif
