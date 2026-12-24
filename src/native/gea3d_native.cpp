// SPDX-License-Identifier: GPL-3.0-only
// The per-vertex and per-pixel paths must be optimized even when the
// firmware is built for size.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O2")
#endif

#include "gea3d_native.h"

#include "gea3d_math.h"
#include "gea3d_raster.h"

#include "canvas.h"
#include "display.h"
#include "image.h"
#include "pixel.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

// Retained-UI compositing: with an engine that knows the underlay hook, a
// mounted UI tree repaints the 3D view under its own nodes in the same flush.
#if __has_include("display_underlay.h")
#include "display_underlay.h"
#define GEA3D_UNDERLAY 1
#else
#define GEA3D_UNDERLAY 0
#endif

// Async present on ESP32: the raster + panel stream of frame N runs on core 0
// while the app task builds frame N+1 (radios are off in the gea3d profile).
#if defined(ESP_PLATFORM) && __has_include("freertos/FreeRTOS.h")
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_memory_utils.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/idf_additions.h"
#if defined(GEA3D_BACKDROP_CACHE_KB) && GEA3D_BACKDROP_CACHE_KB > 0
#include "gea3d_backdrop.h"
#define GEA3D_CACHE_BACKDROP 1
#endif
#define GEA3D_ASYNC_PRESENT 1
#else
#define GEA3D_ASYNC_PRESENT 0
#endif
#ifndef GEA3D_CACHE_BACKDROP
#define GEA3D_CACHE_BACKDROP 0
#endif

#if GEA3D_ASYNC_PRESENT
namespace {
// A worker's stack in main SRAM, else PSRAM; never the slow low-power RAM the
// S31 and P4 heaps also hand out as plain MALLOC_CAP_INTERNAL. Inside Home on
// the S31 4.3C, with the radio up, main SRAM was full and the build task's
// stack landed there: Neon Drift's frame build took 21 ms instead of ~1.
BaseType_t createWorker(TaskFunction_t entry, const char *name, std::uint32_t stackBytes, UBaseType_t priority, TaskHandle_t *task, BaseType_t core)
{
	BaseType_t ok = xTaskCreatePinnedToCoreWithCaps(entry, name, stackBytes, nullptr, priority, task, core, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT);
	if (ok == pdPASS && *task) return ok;
	*task = nullptr;
	ok = xTaskCreatePinnedToCoreWithCaps(entry, name, stackBytes, nullptr, priority, task, core, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
	if (ok != pdPASS) *task = nullptr;
	return ok;
}
}  // namespace
#endif

// Band copy-out by the STM32F7's DMA2D, overlapping the next band's raster.
#if defined(STM32F746xx) && __has_include("stm32f7xx.h")
#include "stm32f7xx.h"
#define GEA3D_DMA2D_COPY 1
#else
#define GEA3D_DMA2D_COPY 0
#endif

// Framebuffers the rasterizer cannot address directly (sub-byte packed gray,
// rotated panels) present flat triangles through the display's own command.
#if GEA_PIXEL_STORAGE_PACKED || (defined(GEA_EMBEDDED_DISPLAY_ROTATE_LANDSCAPE) && GEA_EMBEDDED_DISPLAY_ROTATE_LANDSCAPE)
#define GEA3D_PRESENT_COMMANDS 1
#else
#define GEA3D_PRESENT_COMMANDS 0
#endif

namespace gea::host::gea3d {

namespace {

namespace pixel = gea::framework::graphics::pixel;
namespace pd = gea::platform::display;
using raster::Pixel;
using raster::Prim;
using raster::detail::clampFloat;
using raster::detail::maxInt;
using raster::detail::minInt;
using raster::detail::roundToInt;

constexpr int kMaxLights = 4;
constexpr int kDepthBuckets = 1024;
// renderOrder spans up to this wide sort by counting; wider ones by stable_sort.
constexpr int kLayerCountingRange = 256;
// Screen coordinates stay within +-16000 px, so 16.16 edge positions fit int32.
constexpr float kCoordLimit = 16000.0f;
constexpr int kDefaultCapacity = 4096;

// ---------------------------------------------------------------- resources

struct Buffer {
	bool live = false;
	std::vector<float> f32;
	std::vector<std::uint32_t> u32;
	std::uint32_t version = 0;
};

struct Geometry {
	bool live = false;
	int position = -1;
	int index = -1;
	int color = -1;
	int normal = -1;
	// Bounding sphere of `position` at `boundsVersion`.
	int boundsBuffer = -1;
	std::uint32_t boundsVersion = 0;
	float center[3] = {0, 0, 0};
	float radius = -1.0f;
};

struct Material {
	bool live = false;
	int shade = 1;
	float color[3] = {255, 255, 255};  // 0..255
	float opacity = 1.0f;
	int side = 0;
	int flags = kMaterialVisible | kMaterialDepthTest | kMaterialDepthWrite | kMaterialFog;
	float size = 1.0f;
};

struct Environment {
	raster::Background background;
	int fog = 0;
	float fogColor[3] = {0, 0, 0};
	float fogNear = 1.0f;
	float fogFar = 1000.0f;
	float fogDensity = 0.00025f;
};

struct Node {
	bool live = false;
	int kind = kNodeGroup;
	int parent = -1;
	int firstChild = -1;
	int nextSibling = -1;
	int prevSibling = -1;

	float position[3] = {0, 0, 0};
	float quaternion[4] = {0, 0, 0, 1};
	float scale[3] = {1, 1, 1};
	float local[16];
	float world[16];
	bool useMatrix = false;
	bool localDirty = true;
	std::uint32_t worldVersion = 1;
	std::uint32_t parentWorldVersion = 0;

	bool visible = true;
	bool frustumCulled = true;
	int renderOrder = 0;

	int geometry = -1;
	int material = -1;
	// An InstancedMesh draws its instances only (none at a count of 0);
	// any other mesh draws once at its own transform.
	bool instanced = false;
	int instanceMatrices = -1;
	int instanceColors = -1;
	int instanceCount = 0;

	int lightKind = 0;
	float lightColor[3] = {1, 1, 1};
	float intensity = 1.0f;
	float groundColor[3] = {1, 1, 1};
	float distance = 0.0f;
	float decay = 2.0f;
	float target[3] = {0, 0, 0};

	float projection[16];
	float near = 0.1f;
	float far = 2000.0f;

	Environment environment;

	Node()
	{
		math::identity(local);
		math::identity(world);
		math::identity(projection);
	}
};

template <typename T>
int allocate(std::vector<T> &pool)
{
	for (std::size_t i = 0; i < pool.size(); i++) {
		if (!pool[i].live) {
			pool[i] = T();
			pool[i].live = true;
			return static_cast<int>(i);
		}
	}
	pool.emplace_back();
	pool.back().live = true;
	return static_cast<int>(pool.size() - 1);
}

template <typename T>
T *lookup(std::vector<T> &pool, double id)
{
	const int index = static_cast<int>(id);
	if (index < 0 || index >= static_cast<int>(pool.size()) || !pool[static_cast<std::size_t>(index)].live) return nullptr;
	return &pool[static_cast<std::size_t>(index)];
}

std::vector<Buffer> g_buffers;
std::vector<Geometry> g_geometries;
std::vector<Material> g_materials;
std::vector<Node> g_nodes;

// ---------------------------------------------------------------- scene graph

void unlink(int id)
{
	Node &node = g_nodes[static_cast<std::size_t>(id)];
	if (node.parent < 0) return;

	Node &parent = g_nodes[static_cast<std::size_t>(node.parent)];
	if (node.prevSibling >= 0) g_nodes[static_cast<std::size_t>(node.prevSibling)].nextSibling = node.nextSibling;
	else parent.firstChild = node.nextSibling;
	if (node.nextSibling >= 0) g_nodes[static_cast<std::size_t>(node.nextSibling)].prevSibling = node.prevSibling;
	node.parent = -1;
	node.prevSibling = -1;
	node.nextSibling = -1;
	node.localDirty = true;
}

void link(int id, int parentId)
{
	Node &node = g_nodes[static_cast<std::size_t>(id)];
	Node &parent = g_nodes[static_cast<std::size_t>(parentId)];
	node.parent = parentId;
	node.prevSibling = -1;
	node.nextSibling = parent.firstChild;
	if (parent.firstChild >= 0) g_nodes[static_cast<std::size_t>(parent.firstChild)].prevSibling = id;
	parent.firstChild = id;
	node.localDirty = true;
}

bool isAncestor(int ancestor, int id)
{
	for (int cursor = id; cursor >= 0; cursor = g_nodes[static_cast<std::size_t>(cursor)].parent) {
		if (cursor == ancestor) return true;
	}
	return false;
}

// Recomputes the node's world matrix if it or its parent moved. The parent
// must already be current.
void refreshWorld(Node &node)
{
	const Node *parent = node.parent >= 0 ? &g_nodes[static_cast<std::size_t>(node.parent)] : nullptr;
	const std::uint32_t parentVersion = parent ? parent->worldVersion : 0;
	if (!node.localDirty && node.parentWorldVersion == parentVersion) return;

	if (node.localDirty && !node.useMatrix) math::compose(node.local, node.position, node.quaternion, node.scale);
	if (parent) math::multiplyAffine(node.world, parent->world, node.local);
	else std::memcpy(node.world, node.local, sizeof(node.world));
	node.localDirty = false;
	node.parentWorldVersion = parentVersion;
	node.worldVersion++;
}

// World matrix of a node anywhere in a graph (walks the ancestor chain).
void ensureWorld(int id)
{
	Node &node = g_nodes[static_cast<std::size_t>(id)];
	if (node.parent >= 0) ensureWorld(node.parent);
	refreshWorld(node);
}

// ---------------------------------------------------------------- frame state

struct Lights {
	float ambient[3] = {0, 0, 0};
	int directionalCount = 0;
	float direction[kMaxLights][3];
	float directionalColor[kMaxLights][3];
	int pointCount = 0;
	float pointPosition[kMaxLights][3];
	float pointColor[kMaxLights][3];
	float pointDistance[kMaxLights];
	float pointDecay[kMaxLights];
	int hemisphereCount = 0;
	float hemisphereUp[kMaxLights][3];
	float sky[kMaxLights][3];
	float ground[kMaxLights][3];

	void reset() { *this = Lights(); }
};

struct Stats {
	int submitted = 0;
	int nearRejected = 0;
	int culled = 0;
	int clipDropped = 0;
	int dropped = 0;
	int meshesDrawn = 0;
	int meshesCulled = 0;
	int primitives = 0;
	int composited = 0;
};

struct View {
	float view[16];
	float projection[16];
	float planes[6][4];  // view-space frustum
	float near = 0.1f;
	float far = 2000.0f;
	bool orthographic = false;
	float halfW = 0.0f;
	float halfH = 0.0f;
	int width = 0;
	int height = 0;
};

// The material of one draw, resolved to what the vertex stage needs.
struct Surface {
	int shade = 1;
	float color[3] = {255, 255, 255};  // 0..255
	int side = 0;
	bool vertexColors = false;
	bool blend = false;
	bool additive = false;
	std::uint8_t alpha = 255;
	// The drawing object's renderOrder.
	int layer = 0;
	bool fog = true;
	bool flat = false;
	bool wireframe = false;
	float size = 1.0f;
	bool sizeAttenuation = true;
};

// Per-vertex results of the current draw, one record per vertex so a
// triangle's corners sit in few cache lines.
// What triangle emission reads comes first, in 28 of the 48 bytes: the
// scratch is in PSRAM on the ESP32-P4, and emission visits vertices in
// index order, so fewer of its reads straddle two cache lines.
struct Vertex {
	float view[3];    // view space
	std::int32_t screen[2];  // 28.4
	float depth;      // near / w
	std::uint8_t rgb[3];  // `color` as bytes, when shaded per vertex
	std::uint8_t front;   // in front of the near plane (screen and depth are set)
	float color[3];   // final colour 0..255, or the unlit base where faces are shaded
	float fog;        // fog factor where faces are shaded (1 = no fog)
};

// What emitting a triangle shaded per vertex reads, in 20 bytes: a draw
// too big for the fast pool keeps these instead of 48-byte Vertex records.
// The scratch is in PSRAM on the ESP32-P4; a 4,700-vertex model's records
// were 225 KB, past the 256 KB L2 beside the frame, and emission's reads of
// them (in index order, so scattered) missed; packed they are 94 KB.
struct PackedVertex {
	std::int32_t screen[2];  // 28.4
	float z;                 // view space
	float depth;             // near / w
	std::uint8_t rgb[3];
	std::uint8_t front;
};

// A draw's per-vertex inputs: what transforming one vertex again needs (a
// triangle across the near plane, whose packed corners lack view positions
// and float colours).
struct VertexJob {
	float m[16];
	float normalMatrix[16];
	const float *positions = nullptr;
	const float *colors = nullptr;
	const float *normals = nullptr;
	const Surface *surface = nullptr;
	float tinted[3] = {1.0f, 1.0f, 1.0f};
	bool fogged = false;
	bool smoothLit = false;
	bool perVertex = true;
};

// `fixed` (optional) is a pool in faster memory used when a draw fits.
struct VertexScratch {
	std::vector<Vertex> items;
	Vertex *fixed = nullptr;
	std::size_t fixedCount = 0;
	Vertex *current = nullptr;
	// The current draw's packed records, when it has them (else null).
	std::vector<PackedVertex> packedItems;
	PackedVertex *packed = nullptr;
	VertexJob job;

	Vertex *prepare(std::size_t count)
	{
		if (count <= fixedCount) {
			current = fixed;
			return current;
		}
		if (items.size() < count) items.resize(count);
		current = items.data();
		return current;
	}
};

// Band rendering: rows are rasterized into a small buffer in fast memory,
// then copied to the target in one sequential pass, so a framebuffer in slow
// (e.g. write-through SDRAM) memory takes each pixel once, in order.
struct Bands {
	Pixel *pixels = nullptr;
	// A second buffer where bands are copied out in the background: the
	// raster fills one while the other drains.
	Pixel *spare = nullptr;
	int width = 0;
	int rows = 0;
	// Per band of the region being drawn, its primitives (buildBandLists).
	std::vector<std::int32_t> items;
	std::vector<int> starts;
	std::vector<int> opaque;
	std::vector<int> next;
	std::vector<int> bandOfRow;
#if GEA3D_ASYNC_PRESENT && !defined(GEA3D_BAND_ROWS)
	// On ESP32 the band buffer is heap_caps memory rasterizeInto allocated, ~46 KB
	// of internal RAM on a 720-wide panel. A program loaded as a .geapp runs
	// these destructors when it is unloaded, and the launcher it returns to
	// needs that RAM back.
	Bands() = default;
	Bands(const Bands &) = delete;
	Bands &operator=(const Bands &) = delete;
	~Bands()
	{
		if (pixels) heap_caps_free(pixels);
	}
#endif
};

// A clipped polygon corner (view space + attributes).
struct Corner {
	float x, y, z;
	float r, g, b;
};

struct Renderer {
	raster::Frame frames[2];
	int building = 0;
	raster::Scratch scratch;
	int capacity = kDefaultCapacity;
	bool depthBuffer = false;
	std::vector<std::uint8_t> bandTouched;
	int surface = -1;
	View view;
	Lights lights;
	Environment environment;
	Stats stats;
	VertexScratch vertices;
	Bands bands;
	std::vector<int> stack;
	std::vector<int> drawables;
	std::vector<int> lightNodes;
	std::vector<std::int32_t> keys;
	std::vector<std::int32_t> bucketStarts;
	std::vector<std::int32_t> layerCounts;
	std::vector<std::int32_t> layerOrder;
	bool legacyActive = false;

	raster::Frame &frame() { return frames[building]; }
};

Renderer g_renderer;
// Bumped each time a frame slot is rebuilt; keys the per-frame strip lists.
std::uint32_t g_frameSerial[2] = {0, 0};
#if GEA3D_CACHE_BACKDROP
raster::BackdropPlan g_backdropPlans[2];
#endif
// Per frame slot, a content hash of each kBandHashRows-row band: what its
// primitives draw there, in draw order. A composited frame marks dirty only
// the bands that differ from the frame on screen.
// The band height is the painter's strip height when it stages strips
// (g_stripRowsHint), so dirty runs start where strips do and every strip
// reads one prebuilt band list; 8 rows until it is known.
constexpr int kBandHashRows = 8;
std::atomic<int> g_stripRowsHint{0};
int g_bandHashRows[2] = {kBandHashRows, kBandHashRows};
int g_shownBandHashRows = kBandHashRows;
std::vector<std::uint64_t> g_bandHash[2];
// Content hashing pays only where bands repeat. When a frame changed every
// band it drew in (a turning model), the next frames skip the per-primitive
// hashes (~2.5 ms of a 3,400-triangle build on the ESP32-P4) and mark every
// drawn band changed; every kHashProbeFrames-th frame hashes again to see
// whether bands have started to repeat.
constexpr int kHashProbeFrames = 64;
bool g_hashPrims = true;
int g_hashSkipLeft = 0;
std::uint64_t g_hashNonce = 0;
std::vector<std::uint64_t> g_shownBandHash;
bool g_shownBandHashValid = false;
// The shown frame's primitive columns and background (Frame::xMin, xMax,
// bandSeed): a changed band repaints only the columns either frame reaches.
int g_shownX0 = 0, g_shownX1 = -1;
std::uint64_t g_shownBandSeed = 0;

// Fast memory for the raster. On the STM32F7 the heap and framebuffers are
// SDRAM (framebuffers write-through), so two band buffers fill the zero-wait
// DTCM beside the stack (never zeroed; the rasterizer initialises what it
// uses) while DMA2D drains the other, and the vertex scratch and primitive
// records live in internal SRAM. Bands draw painter's-order, so they need no
// coverage bookkeeping. GEA3D_BAND_ROWS lets host tests exercise bands.
#if defined(STM32F746xx) && !defined(GEA3D_BAND_ROWS)
#define GEA3D_BAND_ROWS 15
#define GEA3D_BAND_BUFFERS 2
#define GEA3D_FAST_MEMORY __attribute__((section(".dtcm.gea3d"), aligned(32)))
#define GEA3D_VERTEX_POOL 384
#define GEA3D_PRIM_POOL 1024
#elif defined(GEA3D_BAND_ROWS)
#define GEA3D_BAND_BUFFERS 1
#define GEA3D_FAST_MEMORY alignas(32)
#define GEA3D_VERTEX_POOL 384
#define GEA3D_PRIM_POOL 1024
#endif

#if defined(GEA3D_BAND_ROWS)
constexpr int kBandWidth = 480;
constexpr int kBandRows = GEA3D_BAND_ROWS;

GEA3D_FAST_MEMORY Pixel g_bandPixels[GEA3D_BAND_BUFFERS][kBandWidth * kBandRows];
Vertex g_vertexPool[GEA3D_VERTEX_POOL];
Prim g_primPool[GEA3D_PRIM_POOL];

struct FastMemoryBinding {
	FastMemoryBinding()
	{
		Renderer &r = g_renderer;
		r.bands.pixels = g_bandPixels[0];
		r.bands.spare = GEA3D_BAND_BUFFERS > 1 && GEA3D_DMA2D_COPY ? g_bandPixels[GEA3D_BAND_BUFFERS - 1] : nullptr;
		r.bands.width = kBandWidth;
		r.bands.rows = kBandRows;
		r.vertices.fixed = g_vertexPool;
		r.vertices.fixedCount = GEA3D_VERTEX_POOL;
		// Only frame 0: no asynchronous present where fast memory is bound.
		r.frames[0].fixedPrims = g_primPool;
		r.frames[0].fixedCapacity = GEA3D_PRIM_POOL;
	}
};

FastMemoryBinding g_fastMemoryBinding;
#endif

struct Surfaces {
	int ids[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
	Pixel *pixels[8] = {};
	int width[8] = {};
	int height[8] = {};
	int count = 0;

	int find(int id) const
	{
		for (int i = 0; i < count; i++) {
			if (ids[i] == id) return i;
		}
		return -1;
	}
};

Surfaces g_surfaces;

struct RayHit {
	float distance = 0.0f;
	float point[3] = {0, 0, 0};
	int face = -1;
	int instance = -1;
};

RayHit g_rayHit;

// ---------------------------------------------------------------- helpers

#if GEA3D_XTENSA_FPU
// No float max on Xtensa: the builtin is an fmaxf call.
GEA3D_INLINE float maxFloat(float a, float b) { return a > b || b != b ? a : b; }
#else
// VMAXNM on FPv5: no float compare stalls the pipeline.
GEA3D_INLINE float maxFloat(float a, float b) { return __builtin_fmaxf(a, b); }
#endif

// 0..255 by truncation; clamped in integer registers (USAT), not with float
// compares.
GEA3D_INLINE std::uint8_t toByte(float value)
{
	return static_cast<std::uint8_t>(raster::detail::clampInt(static_cast<int>(value), 0, 255));
}

void hexToRgb(double hex, std::uint8_t *out)
{
	const std::uint32_t value = static_cast<std::uint32_t>(hex);
	out[0] = static_cast<std::uint8_t>((value >> 16) & 0xFF);
	out[1] = static_cast<std::uint8_t>((value >> 8) & 0xFF);
	out[2] = static_cast<std::uint8_t>(value & 0xFF);
}

const Buffer *bufferAt(int id)
{
	if (id < 0 || id >= static_cast<int>(g_buffers.size()) || !g_buffers[static_cast<std::size_t>(id)].live) return nullptr;
	return &g_buffers[static_cast<std::size_t>(id)];
}

void updateBounds(Geometry &geometry)
{
	const Buffer *positions = bufferAt(geometry.position);
	if (!positions) {
		geometry.radius = 0.0f;
		return;
	}
	if (geometry.boundsBuffer == geometry.position && geometry.boundsVersion == positions->version && geometry.radius >= 0.0f) return;

	const std::size_t count = positions->f32.size() / 3;
	const float *p = positions->f32.data();
	geometry.boundsBuffer = geometry.position;
	geometry.boundsVersion = positions->version;
	if (count == 0) {
		geometry.center[0] = geometry.center[1] = geometry.center[2] = 0.0f;
		geometry.radius = 0.0f;
		return;
	}

	float lo[3] = {p[0], p[1], p[2]};
	float hi[3] = {p[0], p[1], p[2]};
	for (std::size_t i = 1; i < count; i++) {
		for (int k = 0; k < 3; k++) {
			lo[k] = std::min(lo[k], p[i * 3 + k]);
			hi[k] = std::max(hi[k], p[i * 3 + k]);
		}
	}
	for (int k = 0; k < 3; k++) geometry.center[k] = (lo[k] + hi[k]) * 0.5f;
	float maxSq = 0.0f;
	for (std::size_t i = 0; i < count; i++) {
		const float dx = p[i * 3] - geometry.center[0];
		const float dy = p[i * 3 + 1] - geometry.center[1];
		const float dz = p[i * 3 + 2] - geometry.center[2];
		maxSq = std::max(maxSq, dx * dx + dy * dy + dz * dz);
	}
	geometry.radius = std::sqrt(maxSq);
}

Surface resolveSurface(const Material &material)
{
	Surface surface;
	surface.shade = material.shade;
	for (int k = 0; k < 3; k++) surface.color[k] = material.color[k];
	surface.side = material.side;
	surface.vertexColors = (material.flags & kMaterialVertexColors) != 0;
	surface.additive = (material.flags & kMaterialAdditive) != 0;
	surface.blend = surface.additive || ((material.flags & kMaterialTransparent) != 0 && material.opacity < 1.0f);
	surface.alpha = toByte(material.opacity * 255.0f);
	surface.fog = (material.flags & kMaterialFog) != 0;
	surface.flat = (material.flags & kMaterialFlatShading) != 0;
	surface.wireframe = (material.flags & kMaterialWireframe) != 0;
	surface.size = material.size;
	surface.sizeAttenuation = (material.flags & kMaterialSizeAttenuation) != 0;
	return surface;
}

// ---------------------------------------------------------------- lighting

void lightNormal(const float *n, const float *p, float *out)
{
	const Lights &lights = g_renderer.lights;
	float r = lights.ambient[0], g = lights.ambient[1], b = lights.ambient[2];
	for (int i = 0; i < lights.directionalCount; i++) {
		const float *d = lights.direction[i];
		const float dot = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
		if (dot <= 0.0f) continue;
		r += dot * lights.directionalColor[i][0];
		g += dot * lights.directionalColor[i][1];
		b += dot * lights.directionalColor[i][2];
	}
	for (int i = 0; i < lights.hemisphereCount; i++) {
		const float *up = lights.hemisphereUp[i];
		const float t = (n[0] * up[0] + n[1] * up[1] + n[2] * up[2]) * 0.5f + 0.5f;
		r += lights.ground[i][0] + (lights.sky[i][0] - lights.ground[i][0]) * t;
		g += lights.ground[i][1] + (lights.sky[i][1] - lights.ground[i][1]) * t;
		b += lights.ground[i][2] + (lights.sky[i][2] - lights.ground[i][2]) * t;
	}
	for (int i = 0; i < lights.pointCount; i++) {
		float l[3] = {lights.pointPosition[i][0] - p[0], lights.pointPosition[i][1] - p[1], lights.pointPosition[i][2] - p[2]};
		const float distance = std::sqrt(l[0] * l[0] + l[1] * l[1] + l[2] * l[2]);
		if (distance <= 0.0f) continue;
		const float inv = 1.0f / distance;
		const float dot = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]) * inv;
		if (dot <= 0.0f) continue;
		float falloff = lights.pointDecay[i] > 0.0f ? 1.0f / std::max(std::pow(distance, lights.pointDecay[i]), 0.01f) : 1.0f;
		if (lights.pointDistance[i] > 0.0f) {
			const float ratio = distance / lights.pointDistance[i];
			const float window = std::clamp(1.0f - ratio * ratio * ratio * ratio, 0.0f, 1.0f);
			falloff *= window * window;
		}
		r += dot * falloff * lights.pointColor[i][0];
		g += dot * falloff * lights.pointColor[i][1];
		b += dot * falloff * lights.pointColor[i][2];
	}
	out[0] = r;
	out[1] = g;
	out[2] = b;
}

GEA3D_INLINE float fogFactor(float distance)
{
	const Environment &env = g_renderer.environment;
	if (env.fog == 1) {
		if (env.fogFar <= env.fogNear) return 1.0f;
		return clampFloat((env.fogFar - distance) * raster::detail::reciprocal(env.fogFar - env.fogNear), 0.0f, 1.0f);
	}
	if (env.fog == 2) {
		const float d = env.fogDensity * distance;
		return clampFloat(std::exp(-d * d), 0.0f, 1.0f);
	}
	return 1.0f;
}

// Final 0..255 colour of a lit, fogged corner.
GEA3D_INLINE void shadeCorner(const float *base, const float *light, float fog, float *out)
{
	const Environment &env = g_renderer.environment;
	for (int k = 0; k < 3; k++) out[k] = base[k] * light[k];
	if (fog >= 1.0f) return;

	for (int k = 0; k < 3; k++) out[k] = env.fogColor[k] + (out[k] - env.fogColor[k]) * fog;
}

// MeshNormalMaterial: the view-space normal as a colour.
void normalColor(const float *n, float *out)
{
	for (int k = 0; k < 3; k++) out[k] = (n[k] * 0.5f + 0.5f) * 255.0f;
}

// ---------------------------------------------------------------- projection

GEA3D_INLINE void project(const View &v, float x, float y, float z, std::int32_t *sx, std::int32_t *sy, float *depth)
{
	const float *p = v.projection;
	const float cx = p[0] * x + p[4] * y + p[8] * z + p[12];
	const float cy = p[1] * x + p[5] * y + p[9] * z + p[13];
	float cw = p[3] * x + p[7] * y + p[11] * z + p[15];
	if (cw < 0.000001f && cw > -0.000001f) cw = 0.000001f;
	const float invW = raster::detail::reciprocal(cw);
	const float fx = clampFloat((cx * invW + 1.0f) * v.halfW, -kCoordLimit, kCoordLimit);
	const float fy = clampFloat((1.0f - cy * invW) * v.halfH, -kCoordLimit, kCoordLimit);
	*sx = roundToInt(fx * 16.0f);
	*sy = roundToInt(fy * 16.0f);
	if (v.orthographic) {
		const float range = v.far - v.near;
		*depth = range > 0.0f ? clampFloat(1.0f - (-z - v.near) * raster::detail::reciprocal(range), 0.0f, 1.0f) : 1.0f;
	} else {
		*depth = clampFloat(v.near * invW, 0.0f, 1.0f);
	}
}

// ---------------------------------------------------------------- emission

// 32-bit mixing: a 64-bit multiply is three on RV32. For a given state each
// round is a bijection of the word, so two primitives that differ in one
// word always hash apart; the band hashes mix these with 64-bit mixHash.
GEA3D_INLINE std::uint32_t mixHash32(std::uint32_t h, std::uint32_t v)
{
	h = (h ^ v) * 0x9E3779B1u;
	return h ^ (h >> 16);
}

// `depth`: the corner depths where the frame is depth-tested, else null.
std::uint32_t primHash32(const raster::Prim &p, float key, const float *depth)
{
	std::uint32_t h = 0x9747B28Cu;
	for (int k = 0; k < 3; k++) {
		h = mixHash32(h, static_cast<std::uint32_t>(p.x[k]));
		h = mixHash32(h, static_cast<std::uint32_t>(p.y[k]));
	}
	h = mixHash32(h, static_cast<std::uint32_t>(p.r[0]) | static_cast<std::uint32_t>(p.r[1]) << 8 | static_cast<std::uint32_t>(p.r[2]) << 16 | static_cast<std::uint32_t>(p.g[0]) << 24);
	h = mixHash32(h, static_cast<std::uint32_t>(p.g[1]) | static_cast<std::uint32_t>(p.g[2]) << 8 | static_cast<std::uint32_t>(p.b[0]) << 16 | static_cast<std::uint32_t>(p.b[1]) << 24);
	h = mixHash32(h, static_cast<std::uint32_t>(p.b[2]) | static_cast<std::uint32_t>(p.type) << 8 | static_cast<std::uint32_t>(p.flags) << 16 | static_cast<std::uint32_t>(p.alpha) << 24);
	h = mixHash32(h, static_cast<std::uint32_t>(p.width) | static_cast<std::uint32_t>(p.color) << 8);
	if (depth) {
		std::uint32_t d[3];
		std::memcpy(d, depth, sizeof(d));
		for (int k = 0; k < 3; k++) h = mixHash32(h, d[k]);
	}
	std::uint32_t keyBits;
	std::memcpy(&keyBits, &key, sizeof(keyBits));
	h = mixHash32(h, keyBits);
	return h;
}


// Room for more primitives: the fixed pool first, then the heap (doubling;
// whatever the pool already holds moves along).
void growPrims(raster::Frame &frame)
{
	int capacity = 0;
	if (!frame.prims && frame.fixedPrims) {
		frame.prims = frame.fixedPrims;
		capacity = frame.fixedCapacity;
	} else {
		capacity = maxInt(256, frame.primCapacity * 2);
		const bool fromPool = frame.prims == frame.fixedPrims;
		frame.primStore.resize(static_cast<std::size_t>(capacity));
		if (fromPool && frame.count > 0) std::memcpy(frame.primStore.data(), frame.prims, static_cast<std::size_t>(frame.count) * sizeof(Prim));
		frame.prims = frame.primStore.data();
	}
	frame.primCapacity = capacity;
	frame.sortKeys.resize(static_cast<std::size_t>(capacity));
	frame.depths.resize(static_cast<std::size_t>(capacity));
	frame.blended.resize(static_cast<std::size_t>(capacity));
	frame.layers.resize(static_cast<std::size_t>(capacity));
	frame.emittedRows.resize(static_cast<std::size_t>(capacity));
	frame.primHashes.resize(static_cast<std::size_t>(capacity));
}

GEA3D_INLINE Prim *nextPrim()
{
	raster::Frame &frame = g_renderer.frame();
	if (frame.count >= g_renderer.capacity) {
		g_renderer.stats.dropped++;
		return nullptr;
	}
	if (frame.count >= frame.primCapacity) growPrims(frame);
	return &frame.prims[frame.count++];
}

// `key`: the painter's key; `depth`: three corner depths.
GEA3D_INLINE void finishPrim(Prim &prim, const Surface &surface, int corners, float key, const float *depth)
{
	prim.alpha = surface.alpha;
	prim.flags = surface.blend ? raster::kBlend : 0;
	if (surface.additive) prim.flags |= raster::kAdd;
	// Corners that pack to one pixel colour make a flat primitive: every
	// colour between them packs to that pixel too.
	prim.color = raster::detail::packColor(prim.r[0], prim.g[0], prim.b[0]);
	bool uniform = true;
	for (int i = 1; i < corners; i++) uniform = uniform && raster::detail::packColor(prim.r[i], prim.g[i], prim.b[i]) == prim.color;
	if (!uniform) prim.flags |= raster::kSmooth;

	int lo = static_cast<int>(prim.y[0]), hi = lo;
	int left = static_cast<int>(prim.x[0]), right = left;
	for (int i = 1; i < corners; i++) {
		lo = minInt(lo, static_cast<int>(prim.y[i]));
		hi = maxInt(hi, static_cast<int>(prim.y[i]));
		left = minInt(left, static_cast<int>(prim.x[i]));
		right = maxInt(right, static_cast<int>(prim.x[i]));
	}
	// A wide line reaches past its ends' rows.
	const int margin = 1 + (prim.type == raster::kLine ? prim.width >> 1 : 0);
	const int rowY0 = (lo >> 4) - margin;
	const int rowY1 = (hi >> 4) + margin;

	raster::Frame &frame = g_renderer.frame();
	const std::size_t index = static_cast<std::size_t>(&prim - frame.prims);
	frame.sortKeys[index] = key;
	raster::PrimDepth &depths = frame.depths[index];
	for (int k = 0; k < 3; k++) depths.d[k] = depth[k];
	frame.blended[index] = surface.blend ? 1 : 0;
	frame.layers[index] = surface.layer;
	frame.xMin = minInt(frame.xMin, (left >> 4) - margin);
	frame.xMax = maxInt(frame.xMax, (right >> 4) + margin);
	frame.minLayer = minInt(frame.minLayer, surface.layer);
	frame.maxLayer = maxInt(frame.maxLayer, surface.layer);
	frame.emittedRows[index] = static_cast<std::uint16_t>(rowY0) | (static_cast<std::uint32_t>(static_cast<std::uint16_t>(rowY1)) << 16);
	// Set up here, while the record is in cache: a separate pass over a frame
	// of records in PSRAM re-read and re-wrote ~300 KB (~1.5 ms on the P4).
	raster::prepareTriangle(prim, depths);
	if (g_hashPrims) frame.primHashes[index] = primHash32(prim, key, frame.depthBuffer ? depths.d : nullptr);
}

// Whether a primitive with these screen corners (28.4) may cover a pixel of
// the frame, give or take `margin` pixels.
GEA3D_INLINE bool onScreen(const std::int32_t *sx, const std::int32_t *sy, int corners, int margin)
{
	int xl = sx[0], xh = xl, yl = sy[0], yh = yl;
	for (int i = 1; i < corners; i++) {
		xl = minInt(xl, sx[i]);
		xh = maxInt(xh, sx[i]);
		yl = minInt(yl, sy[i]);
		yh = maxInt(yh, sy[i]);
	}
	const raster::Frame &frame = g_renderer.frame();
	const int edge = margin * 16;
	return xh >= -edge && yh >= -edge && xl <= (frame.width + margin) * 16 && yl <= (frame.height + margin) * 16;
}

void emitTriangle(const Surface &surface, const Corner *c, const std::int32_t *sx, const std::int32_t *sy, const float *depth, float key)
{
	if (!onScreen(sx, sy, 3, 0)) {
		g_renderer.stats.culled++;
		return;
	}

	Prim *prim = nextPrim();
	if (!prim) return;

	prim->type = raster::kTriangle;
	for (int i = 0; i < 3; i++) {
		prim->x[i] = sx[i];
		prim->y[i] = sy[i];
		prim->r[i] = toByte(c[i].r);
		prim->g[i] = toByte(c[i].g);
		prim->b[i] = toByte(c[i].b);
	}
	finishPrim(*prim, surface, 3, key, depth);
}

void emitLine(const Surface &surface, const Corner &a, const Corner &b)
{
	const float nearZ = -g_renderer.view.near;
	Corner p = a, q = b;
	if (p.z > nearZ && q.z > nearZ) {
		g_renderer.stats.nearRejected++;
		return;
	}
	if (p.z > nearZ || q.z > nearZ) {
		Corner &out = p.z > nearZ ? p : q;
		const Corner &in = p.z > nearZ ? q : p;
		const float t = (nearZ - in.z) / (out.z - in.z);
		out.x = in.x + (out.x - in.x) * t;
		out.y = in.y + (out.y - in.y) * t;
		out.z = nearZ;
		out.r = in.r + (out.r - in.r) * t;
		out.g = in.g + (out.g - in.g) * t;
		out.b = in.b + (out.b - in.b) * t;
	}

	std::int32_t sx[2], sy[2];
	float depth[2];
	project(g_renderer.view, p.x, p.y, p.z, &sx[0], &sy[0], &depth[0]);
	project(g_renderer.view, q.x, q.y, q.z, &sx[1], &sy[1], &depth[1]);
	const int width = raster::detail::clampInt(roundToInt(surface.size), 1, 3);
	if (!onScreen(sx, sy, 2, width)) {
		g_renderer.stats.culled++;
		return;
	}

	Prim *prim = nextPrim();
	if (!prim) return;

	prim->type = raster::kLine;
	prim->width = static_cast<std::uint8_t>(width);
	for (int i = 0; i < 2; i++) {
		prim->x[i] = sx[i];
		prim->y[i] = sy[i];
	}
	prim->x[2] = prim->x[1];
	prim->y[2] = prim->y[1];
	prim->r[0] = toByte(p.r);
	prim->g[0] = toByte(p.g);
	prim->b[0] = toByte(p.b);
	prim->r[1] = prim->r[2] = toByte(q.r);
	prim->g[1] = prim->g[2] = toByte(q.g);
	prim->b[1] = prim->b[2] = toByte(q.b);
	const float depths[3] = {depth[0], depth[1], depth[1]};
	finishPrim(*prim, surface, 2, std::max(-p.z, -q.z), depths);
}

// Clips a triangle against the near plane (view space) and fans it out.
void emitClipped(const Surface &surface, const Corner *corners)
{
	const float nearZ = -g_renderer.view.near;
	Corner polygon[4];
	int count = 0;
	for (int e = 0; e < 3; e++) {
		const Corner &a = corners[e];
		const Corner &b = corners[(e + 1) % 3];
		const bool aIn = a.z <= nearZ;
		const bool bIn = b.z <= nearZ;
		if (aIn) polygon[count++] = a;
		if (aIn != bIn) {
			const float t = (nearZ - a.z) / (b.z - a.z);
			Corner &c = polygon[count++];
			c.x = a.x + (b.x - a.x) * t;
			c.y = a.y + (b.y - a.y) * t;
			c.z = nearZ;
			c.r = a.r + (b.r - a.r) * t;
			c.g = a.g + (b.g - a.g) * t;
			c.b = a.b + (b.b - a.b) * t;
		}
	}
	if (count < 3) {
		g_renderer.stats.clipDropped++;
		return;
	}

	std::int32_t sx[4], sy[4];
	float depth[4];
	float key = 0.0f;
	for (int i = 0; i < count; i++) {
		project(g_renderer.view, polygon[i].x, polygon[i].y, polygon[i].z, &sx[i], &sy[i], &depth[i]);
		key = maxFloat(key, -polygon[i].z);
	}
	for (int i = 2; i < count; i++) {
		const Corner fan[3] = {polygon[0], polygon[i - 1], polygon[i]};
		const std::int32_t fx[3] = {sx[0], sx[i - 1], sx[i]};
		const std::int32_t fy[3] = {sy[0], sy[i - 1], sy[i]};
		const float fd[3] = {depth[0], depth[i - 1], depth[i]};
		emitTriangle(surface, fan, fx, fy, fd, key);
	}
}

// Whether a mesh draw shades per face (flat shading, or lit without vertex
// normals); otherwise every corner takes its vertex's colour.
GEA3D_INLINE bool shadesPerFace(const Surface &surface, bool smoothLit)
{
	return !surface.wireframe && !smoothLit && (surface.shade != 0 || surface.flat);
}

// Transforms, lights and projects every vertex of a draw once. Unless faces
// are shaded, each vertex also gets its final (lit, fogged) colour.
GEA3D_INLINE void transformVertex(const VertexJob &job, const View &view, std::size_t i, Vertex &vertex)
{
	const float nearZ = -view.near;
	float *p = vertex.view;
	math::transformPoint(job.m, job.positions[i * 3], job.positions[i * 3 + 1], job.positions[i * 3 + 2], p);
	vertex.front = p[2] <= nearZ;
	if (vertex.front) project(view, p[0], p[1], p[2], &vertex.screen[0], &vertex.screen[1], &vertex.depth);

	float base[3] = {job.tinted[0], job.tinted[1], job.tinted[2]};
	if (job.colors) {
		base[0] *= job.colors[i * 3];
		base[1] *= job.colors[i * 3 + 1];
		base[2] *= job.colors[i * 3 + 2];
	}
	const float fog = job.fogged ? fogFactor(-p[2]) : 1.0f;
	if (!job.perVertex) {
		for (int k = 0; k < 3; k++) vertex.color[k] = base[k];
		vertex.fog = fog;
		return;
	}

	float light[3] = {1.0f, 1.0f, 1.0f};
	if (job.smoothLit) {
		float n[3];
		math::transformDirection(job.normalMatrix, job.normals[i * 3], job.normals[i * 3 + 1], job.normals[i * 3 + 2], n);
		math::normalize3(n);
		if (job.surface->shade == 2) normalColor(n, base);
		else lightNormal(n, p, light);
	}
	shadeCorner(base, light, fog, vertex.color);
	for (int k = 0; k < 3; k++) vertex.rgb[k] = toByte(vertex.color[k]);
	vertex.fog = 1.0f;
}

// `packed`: keep PackedVertex records (triangles shaded per vertex only).
void transformVertices(const float *mv, const float *positions, std::size_t count, const float *colors, const float *normals, const Surface &surface, const float *tint, bool smoothLit, bool perVertex, bool packed)
{
	VertexScratch &scratch = g_renderer.vertices;
	VertexJob &job = scratch.job;
	std::memcpy(job.m, mv, sizeof(job.m));
	job.positions = positions;
	job.colors = colors;
	job.normals = normals;
	job.surface = &surface;
	for (int k = 0; k < 3; k++) job.tinted[k] = surface.color[k] * tint[k];
	job.fogged = surface.fog && g_renderer.environment.fog != 0;
	job.smoothLit = smoothLit;
	job.perVertex = perVertex;
	if (normals) {
		float inverse[16];
		math::invertAffine(inverse, mv);
		// Transpose of the inverse's 3x3.
		job.normalMatrix[0] = inverse[0];
		job.normalMatrix[4] = inverse[1];
		job.normalMatrix[8] = inverse[2];
		job.normalMatrix[1] = inverse[4];
		job.normalMatrix[5] = inverse[5];
		job.normalMatrix[9] = inverse[6];
		job.normalMatrix[2] = inverse[8];
		job.normalMatrix[6] = inverse[9];
		job.normalMatrix[10] = inverse[10];
	}
	// Local copies: the compiler keeps them in registers, as vertex stores
	// cannot alias them.
	const VertexJob local = job;
	const View view = g_renderer.view;

	if (packed) {
		if (scratch.packedItems.size() < count) scratch.packedItems.resize(count);
		PackedVertex *out = scratch.packedItems.data();
		scratch.packed = out;
		scratch.current = nullptr;
		if (!local.smoothLit && !local.fogged && local.perVertex) {
			// Unlit colours without fog, the common case, in scalars: through
			// transformVertex the corner lived on the stack and its three-
			// channel loops ran unrolled by nothing (~170 instructions and
			// ~350 cycles a vertex on the ESP32-P4).
			const float *m = local.m;
			const float nearZ = -view.near;
			const float t0 = local.tinted[0], t1 = local.tinted[1], t2 = local.tinted[2];
			const float *c = local.colors;
			for (std::size_t i = 0; i < count; i++) {
				const float x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
				const float vx = m[0] * x + m[4] * y + m[8] * z + m[12];
				const float vy = m[1] * x + m[5] * y + m[9] * z + m[13];
				const float vz = m[2] * x + m[6] * y + m[10] * z + m[14];
				PackedVertex &o = out[i];
				o.z = vz;
				const bool front = vz <= nearZ;
				o.front = front;
				if (front) {
					project(view, vx, vy, vz, &o.screen[0], &o.screen[1], &o.depth);
				} else {
					o.screen[0] = o.screen[1] = 0;
					o.depth = 0.0f;
				}
				const float r = c ? t0 * c[i * 3] : t0;
				const float g = c ? t1 * c[i * 3 + 1] : t1;
				const float b = c ? t2 * c[i * 3 + 2] : t2;
				o.rgb[0] = toByte(r);
				o.rgb[1] = toByte(g);
				o.rgb[2] = toByte(b);
			}
			return;
		}
		for (std::size_t i = 0; i < count; i++) {
			Vertex vertex;
			transformVertex(local, view, i, vertex);
			PackedVertex &o = out[i];
			o.screen[0] = vertex.screen[0];
			o.screen[1] = vertex.screen[1];
			o.z = vertex.view[2];
			o.depth = vertex.depth;
			o.rgb[0] = vertex.rgb[0];
			o.rgb[1] = vertex.rgb[1];
			o.rgb[2] = vertex.rgb[2];
			o.front = vertex.front;
		}
		return;
	}

	scratch.packed = nullptr;
	Vertex *vertices = scratch.prepare(count);
	for (std::size_t i = 0; i < count; i++) transformVertex(local, view, i, vertices[i]);
}

// A triangle whose corners are all in front of the near plane and shaded
// per vertex: its record comes straight from the vertices.
void emitVertexTriangle(const Surface &surface, const Vertex &a, const Vertex &b, const Vertex &c)
{
	Prim *prim = nextPrim();
	if (!prim) return;

	prim->type = raster::kTriangle;
	// Corners written top to bottom, the compare-and-swaps prepareTriangle
	// makes: it then finds them in order and does not permute the record.
	const Vertex *corners[3] = {&a, &b, &c};
	if (corners[0]->screen[1] > corners[1]->screen[1]) std::swap(corners[0], corners[1]);
	if (corners[0]->screen[1] > corners[2]->screen[1]) std::swap(corners[0], corners[2]);
	if (corners[1]->screen[1] > corners[2]->screen[1]) std::swap(corners[1], corners[2]);
	for (int i = 0; i < 3; i++) {
		const Vertex &v = *corners[i];
		prim->x[i] = v.screen[0];
		prim->y[i] = v.screen[1];
		prim->r[i] = v.rgb[0];
		prim->g[i] = v.rgb[1];
		prim->b[i] = v.rgb[2];
	}
	const float depth[3] = {corners[0]->depth, corners[1]->depth, corners[2]->depth};
	finishPrim(*prim, surface, 3, maxFloat(-a.view[2], maxFloat(-b.view[2], -c.view[2])), depth);
}

GEA3D_INLINE Corner cornerOf(const Vertex &vertex, const float *rgb)
{
	const float *p = vertex.view;
	return Corner{p[0], p[1], p[2], rgb[0], rgb[1], rgb[2]};
}

// Writes a draw's packed triangles into the frame: what nextPrim,
// emitVertexTriangle, finishPrim and prepareTriangle do, with the frame's
// arrays in locals and each record built once. Through those (prepare a
// call, its corners re-sorted, and every pointer reloaded after each byte
// store, which may alias anything) a triangle took ~550 instructions.
struct PackedEmitter {
	raster::Frame &frame;
	Stats &stats;
	Prim *prims = nullptr;
	float *keys = nullptr;
	raster::PrimDepth *depths = nullptr;
	std::uint8_t *blended = nullptr;
	std::int32_t *layers = nullptr;
	std::uint32_t *rows = nullptr;
	std::uint32_t *hashes = nullptr;
	int count = 0;
	int room = 0;  // records before the arrays must grow
	int xMin = INT_MAX, xMax = INT_MIN;
	std::uint8_t alpha, flags, blend;
	std::int32_t layer;
	bool depth, hash;

	PackedEmitter(raster::Frame &f, Stats &st, const Surface &surface)
	    : frame(f), stats(st), alpha(surface.alpha), flags(static_cast<std::uint8_t>((surface.blend ? raster::kBlend : 0) | (surface.additive ? raster::kAdd : 0))),
	      blend(surface.blend ? 1 : 0), layer(surface.layer), depth(f.depthBuffer), hash(g_hashPrims)
	{
		count = frame.count;
		bind();
	}

	void bind()
	{
		prims = frame.prims;
		keys = frame.sortKeys.data();
		depths = frame.depths.data();
		blended = frame.blended.data();
		layers = frame.layers.data();
		rows = frame.emittedRows.data();
		hashes = frame.primHashes.data();
		room = minInt(frame.primCapacity, g_renderer.capacity);
	}

	void finish()
	{
		if (count > frame.count) {
			frame.minLayer = minInt(frame.minLayer, layer);
			frame.maxLayer = maxInt(frame.maxLayer, layer);
		}
		frame.count = count;
		frame.xMin = minInt(frame.xMin, xMin);
		frame.xMax = maxInt(frame.xMax, xMax);
	}

	GEA3D_INLINE void emit(const PackedVertex &a, const PackedVertex &b, const PackedVertex &c)
	{
		if (count >= room) {
			if (count >= g_renderer.capacity) {
				stats.dropped++;
				return;
			}
			frame.count = count;
			growPrims(frame);
			bind();
		}
		// Corners top to bottom: the compare-and-swaps prepareTriangle makes.
		const PackedVertex *v0 = &a, *v1 = &b, *v2 = &c;
		if (v0->screen[1] > v1->screen[1]) std::swap(v0, v1);
		if (v0->screen[1] > v2->screen[1]) std::swap(v0, v2);
		if (v1->screen[1] > v2->screen[1]) std::swap(v1, v2);
		const std::int32_t x0 = v0->screen[0], y0 = v0->screen[1];
		const std::int32_t x1 = v1->screen[0], y1 = v1->screen[1];
		const std::int32_t x2 = v2->screen[0], y2 = v2->screen[1];
		const int r0 = v0->rgb[0], g0 = v0->rgb[1], b0 = v0->rgb[2];
		const int r1 = v1->rgb[0], g1 = v1->rgb[1], b1 = v1->rgb[2];
		const int r2 = v2->rgb[0], g2 = v2->rgb[1], b2 = v2->rgb[2];
		const Pixel color = raster::detail::packColor(r0, g0, b0);
		const bool smooth = raster::detail::packColor(r1, g1, b1) != color || raster::detail::packColor(r2, g2, b2) != color;
		const float key = maxFloat(-a.z, maxFloat(-b.z, -c.z));

		std::int32_t edgeX[3] = {0, 0, 0}, edgeStep[3] = {0, 0, 0};
		std::uint8_t primFlags = static_cast<std::uint8_t>(flags | (smooth ? raster::kSmooth : 0));
		if (y2 != y0) {
			raster::detail::Edge::setup(x0, y0, x2, y2, edgeX[0], edgeStep[0]);
			if (y1 != y0) raster::detail::Edge::setup(x0, y0, x1, y1, edgeX[1], edgeStep[1]);
			if (y2 != y1) raster::detail::Edge::setup(x1, y1, x2, y2, edgeX[2], edgeStep[2]);
			primFlags |= raster::kPrepared;
		}

		Prim &p = prims[count];
		p.x[0] = x0;
		p.x[1] = x1;
		p.x[2] = x2;
		p.y[0] = y0;
		p.y[1] = y1;
		p.y[2] = y2;
		p.r[0] = static_cast<std::uint8_t>(r0);
		p.r[1] = static_cast<std::uint8_t>(r1);
		p.r[2] = static_cast<std::uint8_t>(r2);
		p.g[0] = static_cast<std::uint8_t>(g0);
		p.g[1] = static_cast<std::uint8_t>(g1);
		p.g[2] = static_cast<std::uint8_t>(g2);
		p.b[0] = static_cast<std::uint8_t>(b0);
		p.b[1] = static_cast<std::uint8_t>(b1);
		p.b[2] = static_cast<std::uint8_t>(b2);
		p.type = raster::kTriangle;
		p.flags = primFlags;
		p.alpha = alpha;
		p.width = 0;
		p.color = color;
		for (int k = 0; k < 3; k++) {
			p.edgeX[k] = edgeX[k];
			p.edgeStep[k] = edgeStep[k];
		}

		const int left = minInt(x0, minInt(x1, x2)), right = maxInt(x0, maxInt(x1, x2));
		xMin = minInt(xMin, (left >> 4) - 1);
		xMax = maxInt(xMax, (right >> 4) + 1);
		const int rowY0 = (y0 >> 4) - 1, rowY1 = (y2 >> 4) + 1;
		const std::size_t index = static_cast<std::size_t>(count);
		keys[index] = key;
		blended[index] = blend;
		layers[index] = layer;
		rows[index] = static_cast<std::uint16_t>(rowY0) | (static_cast<std::uint32_t>(static_cast<std::uint16_t>(rowY1)) << 16);
		if (depth) {
			depths[index].d[0] = v0->depth;
			depths[index].d[1] = v1->depth;
			depths[index].d[2] = v2->depth;
		}
		if (hash) hashes[index] = primHash32(p, key, depth ? depths[index].d : nullptr);
		count++;
	}
};

// emitTriangles for a draw kept as PackedVertex records (shaded per vertex,
// not wireframe).
void emitPackedTriangles(const Surface &surface, std::size_t vertexCount, const std::uint32_t *indices, std::size_t indexCount)
{
	const PackedVertex *v = g_renderer.vertices.packed;
	Stats &stats = g_renderer.stats;
	const bool orthographic = g_renderer.view.orthographic;
	const std::size_t triangles = (indices ? indexCount : vertexCount) / 3;
	stats.submitted += static_cast<int>(triangles);
	PackedEmitter emitter(g_renderer.frame(), stats, surface);

	for (std::size_t t = 0; t < triangles; t++) {
		std::uint32_t id[3];
		for (int k = 0; k < 3; k++) id[k] = indices ? indices[t * 3 + k] : static_cast<std::uint32_t>(t * 3 + k);
		if (id[0] >= vertexCount || id[1] >= vertexCount || id[2] >= vertexCount) continue;

		const PackedVertex &v0 = v[id[0]], &v1 = v[id[1]], &v2 = v[id[2]];
		if ((v0.front | v1.front | v2.front) == 0) {
			stats.nearRejected++;
			continue;
		}

		if ((v0.front & v1.front & v2.front) != 0) {
			const std::int32_t sx[3] = {v0.screen[0], v1.screen[0], v2.screen[0]};
			const std::int32_t sy[3] = {v0.screen[1], v1.screen[1], v2.screen[1]};
			if (!onScreen(sx, sy, 3, 0)) {
				stats.culled++;
				continue;
			}
			// Facing from the projected winding: a front face (counter-
			// clockwise to the viewer) winds negative in y-down screen space,
			// and a zero area draws nothing either way.
			const std::int64_t winding = static_cast<std::int64_t>(sx[1] - sx[0]) * (sy[2] - sy[0]) - static_cast<std::int64_t>(sy[1] - sy[0]) * (sx[2] - sx[0]);
			const bool back = winding >= 0;
			if ((surface.side == 0 && back) || (surface.side == 1 && !back) || winding == 0) {
				stats.culled++;
				continue;
			}
			emitter.emit(v0, v1, v2);
			continue;
		}

		// Across the near plane: the corners in full again (through the
		// general path, which reads the frame's count).
		emitter.finish();
		Vertex full[3];
		for (int k = 0; k < 3; k++) transformVertex(g_renderer.vertices.job, g_renderer.view, id[k], full[k]);
		const float *p0 = full[0].view, *p1 = full[1].view, *p2 = full[2].view;
		if (surface.side != 2) {
			const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
			const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
			const float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
			const float facing = orthographic ? -n[2] : n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2];
			const bool back = facing >= 0.0f;
			if ((surface.side == 0 && back) || (surface.side == 1 && !back)) {
				stats.culled++;
				continue;
			}
		}
		const Corner c[3] = {cornerOf(full[0], full[0].color), cornerOf(full[1], full[1].color), cornerOf(full[2], full[2].color)};
		emitClipped(surface, c);
		emitter.count = g_renderer.frame().count;
		emitter.bind();
	}
	emitter.finish();
}

void emitTriangles(const Surface &surface, std::size_t vertexCount, const std::uint32_t *indices, std::size_t indexCount, bool smoothLit)
{
	if (g_renderer.vertices.packed) {
		emitPackedTriangles(surface, vertexCount, indices, indexCount);
		return;
	}

	const Vertex *v = g_renderer.vertices.current;
	Stats &stats = g_renderer.stats;
	const bool orthographic = g_renderer.view.orthographic;
	const std::size_t triangles = (indices ? indexCount : vertexCount) / 3;
	const bool perFace = shadesPerFace(surface, smoothLit);
	// Only culling and face lighting need to know which way a face points.
	const bool needsFacing = surface.side != 2 || perFace || surface.wireframe;
	stats.submitted += static_cast<int>(triangles);

	for (std::size_t t = 0; t < triangles; t++) {
		std::uint32_t id[3];
		for (int k = 0; k < 3; k++) id[k] = indices ? indices[t * 3 + k] : static_cast<std::uint32_t>(t * 3 + k);
		if (id[0] >= vertexCount || id[1] >= vertexCount || id[2] >= vertexCount) continue;

		const Vertex &v0 = v[id[0]], &v1 = v[id[1]], &v2 = v[id[2]];
		const float *p0 = v0.view;
		const float *p1 = v1.view;
		const float *p2 = v2.view;
		if ((v0.front | v1.front | v2.front) == 0) {
			stats.nearRejected++;
			continue;
		}

		const bool inFront = (v0.front & v1.front & v2.front) != 0;
		if (inFront && !surface.wireframe) {
			const std::int32_t sx[3] = {v0.screen[0], v1.screen[0], v2.screen[0]};
			const std::int32_t sy[3] = {v0.screen[1], v1.screen[1], v2.screen[1]};
			if (!onScreen(sx, sy, 3, 0)) {
				stats.culled++;
				continue;
			}
			if (!perFace) {
				// Facing from the projected winding: a front face (counter-
				// clockwise to the viewer) winds negative in y-down screen
				// space, and a zero area draws nothing either way.
				const std::int64_t winding = static_cast<std::int64_t>(sx[1] - sx[0]) * (sy[2] - sy[0]) - static_cast<std::int64_t>(sy[1] - sy[0]) * (sx[2] - sx[0]);
				const bool back = winding >= 0;
				if ((surface.side == 0 && back) || (surface.side == 1 && !back) || winding == 0) {
					stats.culled++;
					continue;
				}
				emitVertexTriangle(surface, v0, v1, v2);
				continue;
			}
		}

		float n[3] = {0, 0, 0};
		bool back = false;
		if (needsFacing) {
			const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
			const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
			n[0] = e1[1] * e2[2] - e1[2] * e2[1];
			n[1] = e1[2] * e2[0] - e1[0] * e2[2];
			n[2] = e1[0] * e2[1] - e1[1] * e2[0];
			const float facing = orthographic ? -n[2] : n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2];
			back = facing >= 0.0f;
		}

		if (surface.wireframe) {
			const Corner c[3] = {cornerOf(v0, v0.color), cornerOf(v1, v1.color), cornerOf(v2, v2.color)};
			for (int k = 0; k < 3; k++) emitLine(surface, c[k], c[(k + 1) % 3]);
			continue;
		}

		if ((surface.side == 0 && back) || (surface.side == 1 && !back)) {
			stats.culled++;
			continue;
		}

		if (!perFace) {
			if (inFront) {
				emitVertexTriangle(surface, v0, v1, v2);
				continue;
			}
			const Corner c[3] = {cornerOf(v0, v0.color), cornerOf(v1, v1.color), cornerOf(v2, v2.color)};
			emitClipped(surface, c);
			continue;
		}

		if (back) {
			n[0] = -n[0];
			n[1] = -n[1];
			n[2] = -n[2];
		}

		float faceLight[3] = {1, 1, 1};
		float faceBase[3] = {0, 0, 0};
		const bool faceNormalColor = surface.shade == 2;
		if (surface.shade != 0 && math::normalize3(n)) {
			if (faceNormalColor) {
				normalColor(n, faceBase);
			} else {
				const float centroid[3] = {(p0[0] + p1[0] + p2[0]) / 3.0f, (p0[1] + p1[1] + p2[1]) / 3.0f, (p0[2] + p1[2] + p2[2]) / 3.0f};
				lightNormal(n, centroid, faceLight);
			}
		}

		float faceBaseAverage[3] = {0, 0, 0};
		if (surface.flat && !faceNormalColor) {
			for (int j = 0; j < 3; j++) faceBaseAverage[j] = v0.color[j] * (1.0f / 3.0f);
			for (int j = 0; j < 3; j++) faceBaseAverage[j] += v1.color[j] * (1.0f / 3.0f);
			for (int j = 0; j < 3; j++) faceBaseAverage[j] += v2.color[j] * (1.0f / 3.0f);
		}
		Corner c[3];
		const Vertex *corners[3] = {&v0, &v1, &v2};
		for (int k = 0; k < 3; k++) {
			const Vertex &vertex = *corners[k];
			const float *base = faceNormalColor ? faceBase : (surface.flat ? faceBaseAverage : vertex.color);
			float rgb[3];
			shadeCorner(base, faceLight, vertex.fog, rgb);
			c[k] = cornerOf(vertex, rgb);
		}

		if (inFront) {
			const std::int32_t sx[3] = {v0.screen[0], v1.screen[0], v2.screen[0]};
			const std::int32_t sy[3] = {v0.screen[1], v1.screen[1], v2.screen[1]};
			const float depth[3] = {v0.depth, v1.depth, v2.depth};
			const float key = maxFloat(-p0[2], maxFloat(-p1[2], -p2[2]));
			emitTriangle(surface, c, sx, sy, depth, key);
		} else {
			emitClipped(surface, c);
		}
	}
}

void emitLines(const Surface &surface, std::size_t vertexCount, const std::uint32_t *indices, std::size_t indexCount, bool strip)
{
	const Vertex *v = g_renderer.vertices.current;
	const std::size_t count = indices ? indexCount : vertexCount;
	const std::size_t segments = strip ? (count > 0 ? count - 1 : 0) : count / 2;
	for (std::size_t s = 0; s < segments; s++) {
		const std::size_t a = strip ? s : s * 2;
		const std::uint32_t ia = indices ? indices[a] : static_cast<std::uint32_t>(a);
		const std::uint32_t ib = indices ? indices[a + 1] : static_cast<std::uint32_t>(a + 1);
		if (ia >= vertexCount || ib >= vertexCount) continue;

		emitLine(surface, cornerOf(v[ia], v[ia].color), cornerOf(v[ib], v[ib].color));
	}
}

// A screen-aligned square of `sizePx` around a view-space point.
void emitQuad(const Surface &surface, const float *p, float halfX, float halfY, const float *rgb, bool screenSpace)
{
	const float nearZ = -g_renderer.view.near;
	if (p[2] > nearZ) {
		g_renderer.stats.nearRejected++;
		return;
	}

	std::int32_t sx[4], sy[4];
	float depth[4];
	if (screenSpace) {
		std::int32_t cx = 0, cy = 0;
		float d = 0.0f;
		project(g_renderer.view, p[0], p[1], p[2], &cx, &cy, &d);
		const std::int32_t hx = static_cast<std::int32_t>(halfX * 16.0f);
		const std::int32_t hy = static_cast<std::int32_t>(halfY * 16.0f);
		const std::int32_t xs[4] = {cx - hx, cx + hx, cx + hx, cx - hx};
		const std::int32_t ys[4] = {cy - hy, cy - hy, cy + hy, cy + hy};
		for (int i = 0; i < 4; i++) {
			sx[i] = xs[i];
			sy[i] = ys[i];
			depth[i] = d;
		}
	} else {
		const float xs[4] = {p[0] - halfX, p[0] + halfX, p[0] + halfX, p[0] - halfX};
		const float ys[4] = {p[1] + halfY, p[1] + halfY, p[1] - halfY, p[1] - halfY};
		for (int i = 0; i < 4; i++) project(g_renderer.view, xs[i], ys[i], p[2], &sx[i], &sy[i], &depth[i]);
	}

	const Corner c{p[0], p[1], p[2], rgb[0], rgb[1], rgb[2]};
	const Corner corners[3] = {c, c, c};
	const float key = -p[2];
	const std::int32_t ax[3] = {sx[0], sx[1], sx[2]}, ay[3] = {sy[0], sy[1], sy[2]};
	const float ad[3] = {depth[0], depth[1], depth[2]};
	emitTriangle(surface, corners, ax, ay, ad, key);
	const std::int32_t bx[3] = {sx[0], sx[2], sx[3]}, by[3] = {sy[0], sy[2], sy[3]};
	const float bd[3] = {depth[0], depth[2], depth[3]};
	emitTriangle(surface, corners, bx, by, bd, key);
}

void emitPoints(const Surface &surface, std::size_t vertexCount)
{
	const Vertex *v = g_renderer.vertices.current;
	const View &view = g_renderer.view;
	for (std::size_t i = 0; i < vertexCount; i++) {
		const float *p = v[i].view;
		float size = surface.size;
		if (surface.sizeAttenuation && !view.orthographic && p[2] < 0.0f) size = surface.size * view.halfH / -p[2];
		const float half = std::max(size * 0.5f, 0.5f);
		emitQuad(surface, p, half, half, v[i].color, true);
	}
}

// ---------------------------------------------------------------- draws

// One draw of a node's geometry through modelView `mv` (instance `tint`).
void drawGeometry(int kind, const Geometry &geometry, const Surface &surface, const float *mv, const float *tint)
{
	const Buffer *positions = bufferAt(geometry.position);
	if (!positions || positions->f32.size() < 3) return;

	const std::size_t vertexCount = positions->f32.size() / 3;
	const Buffer *indexBuffer = bufferAt(geometry.index);
	const std::uint32_t *indices = indexBuffer && !indexBuffer->u32.empty() ? indexBuffer->u32.data() : nullptr;
	const std::size_t indexCount = indices ? indexBuffer->u32.size() : 0;
	const Buffer *colorBuffer = surface.vertexColors ? bufferAt(geometry.color) : nullptr;
	const float *colors = colorBuffer && colorBuffer->f32.size() >= vertexCount * 3 ? colorBuffer->f32.data() : nullptr;
	const Buffer *normalBuffer = bufferAt(geometry.normal);
	const float *normals = normalBuffer && normalBuffer->f32.size() >= vertexCount * 3 ? normalBuffer->f32.data() : nullptr;
	const bool triangles = kind == kNodeMesh;
	const bool smoothLit = triangles && normals && !surface.flat && surface.shade != 0 && !surface.wireframe;

	const bool perVertex = !triangles || !shadesPerFace(surface, smoothLit);
	// Big triangle draws shaded per vertex keep packed records (PackedVertex).
	const bool packed = triangles && perVertex && !surface.wireframe && vertexCount > g_renderer.vertices.fixedCount;
	transformVertices(mv, positions->f32.data(), vertexCount, colors, normals, surface, tint, smoothLit, perVertex, packed);
	if (kind == kNodeMesh) emitTriangles(surface, vertexCount, indices, indexCount, smoothLit);
	else if (kind == kNodeLineSegments) emitLines(surface, vertexCount, indices, indexCount, false);
	else if (kind == kNodeLine) emitLines(surface, vertexCount, indices, indexCount, true);
	else if (kind == kNodePoints) emitPoints(surface, vertexCount);
}

bool sphereVisible(const Geometry &geometry, const float *mv)
{
	float center[3];
	math::transformPoint(mv, geometry.center[0], geometry.center[1], geometry.center[2], center);
	const float radius = geometry.radius * math::maxScaleOnAxis(mv);
	return math::sphereInFrustum(g_renderer.view.planes, center, radius);
}

void drawSprite(const Surface &surface, const float *mv)
{
	float center[3];
	math::transformPoint(mv, 0.0f, 0.0f, 0.0f, center);
	const float sx = std::sqrt(mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]);
	const float sy = std::sqrt(mv[4] * mv[4] + mv[5] * mv[5] + mv[6] * mv[6]);
	if (!math::sphereInFrustum(g_renderer.view.planes, center, std::max(sx, sy))) {
		g_renderer.stats.meshesCulled++;
		return;
	}

	const float base[3] = {surface.color[0], surface.color[1], surface.color[2]};
	const float unlit[3] = {1, 1, 1};
	float rgb[3];
	shadeCorner(base, unlit, surface.fog && g_renderer.environment.fog != 0 ? fogFactor(-center[2]) : 1.0f, rgb);
	emitQuad(surface, center, sx * 0.5f, sy * 0.5f, rgb, false);
	g_renderer.stats.meshesDrawn++;
}

void drawNode(const Node &node)
{
	Material *material = lookup(g_materials, node.material);
	if (!material || !(material->flags & kMaterialVisible)) return;

	Surface surface = resolveSurface(*material);
	surface.layer = node.renderOrder;
	float mv[16];
	if (node.kind == kNodeSprite) {
		math::multiplyAffine(mv, g_renderer.view.view, node.world);
		drawSprite(surface, mv);
		return;
	}

	Geometry *geometry = lookup(g_geometries, node.geometry);
	if (!geometry) return;

	updateBounds(*geometry);
	const float white[3] = {1, 1, 1};
	if (!node.instanced) {
		math::multiplyAffine(mv, g_renderer.view.view, node.world);
		if (node.frustumCulled && !sphereVisible(*geometry, mv)) {
			g_renderer.stats.meshesCulled++;
			return;
		}
		drawGeometry(node.kind, *geometry, surface, mv, white);
		g_renderer.stats.meshesDrawn++;
		return;
	}

	const Buffer *instances = bufferAt(node.instanceMatrices);
	if (!instances) return;

	const Buffer *tints = bufferAt(node.instanceColors);
	const int count = std::min(node.instanceCount, static_cast<int>(instances->f32.size() / 16));
	float viewWorld[16];
	math::multiplyAffine(viewWorld, g_renderer.view.view, node.world);
	for (int i = 0; i < count; i++) {
		math::multiplyAffine(mv, viewWorld, &instances->f32[static_cast<std::size_t>(i) * 16]);
		if (node.frustumCulled && !sphereVisible(*geometry, mv)) {
			g_renderer.stats.meshesCulled++;
			continue;
		}
		const float *tint = tints && tints->f32.size() >= static_cast<std::size_t>(i + 1) * 3 ? &tints->f32[static_cast<std::size_t>(i) * 3] : white;
		drawGeometry(node.kind, *geometry, surface, mv, tint);
		g_renderer.stats.meshesDrawn++;
	}
}

#if GEA3D_CACHE_BACKDROP
// The first unlit mesh can remain camera-relative for many frames. The
// previous contents of this build slot survive until emission starts.
// Reuse that prefix in place only when all projection inputs still match.
struct PrefixKey {
	float mv[16], projection[16], near, far;
	int width, height, geometry, capacity, layer;
	Material material;
	int culled, depth, hash;
};
struct Prefix {
	PrefixKey key{};
	Stats stats{};
	int count = 0, xMin = 0, xMax = 0;
};
Prefix prefixes[2];

void invalidatePrefixes(int geometry, int buffer)
{
	for (auto &entry : prefixes) {
		if (!entry.count) continue;
		const Geometry *g = lookup(g_geometries, entry.key.geometry);
		if (!g || geometry == entry.key.geometry || (buffer >= 0 &&
		    (buffer == g->position || buffer == g->color || buffer == g->index || buffer == g->normal)))
			entry.count = 0;
	}
}

bool firstMesh(Renderer &r, const Node &node, int previous)
{
	const Material *m = lookup(g_materials, node.material);
	if (node.kind != kNodeMesh || node.instanced || !m || m->shade != 0 ||
	    !(m->flags & kMaterialVisible) || (m->flags & kMaterialFog)) return false;
	PrefixKey key{};
	math::multiplyAffine(key.mv, r.view.view, node.world);
	std::memcpy(key.projection, r.view.projection, sizeof(key.projection));
	key.near = r.view.near;
	key.far = r.view.far;
	key.width = r.view.width;
	key.height = r.view.height;
	key.geometry = node.geometry;
	key.capacity = r.capacity;
	key.layer = node.renderOrder;
	key.material = *m;
	key.culled = node.frustumCulled;
	key.depth = r.depthBuffer;
	key.hash = g_hashPrims;
	auto &entry = prefixes[r.building];
	auto &frame = r.frame();
	if (previous && !std::memcmp(&key, &entry.key, sizeof(key))) {
		frame.count = previous;
		frame.minLayer = frame.maxLayer = key.layer;
		frame.xMin = entry.xMin;
		frame.xMax = entry.xMax;
		r.stats = entry.stats;
	} else {
		drawNode(node);
		entry.key = key;
		entry.xMin = frame.xMin;
		entry.xMax = frame.xMax;
		entry.stats = r.stats;
	}
	entry.count = frame.count;
	return true;
}
#else
inline void invalidatePrefixes(int, int) {}
#endif

// ---------------------------------------------------------------- frame setup

void beginFrameState(int width, int height)
{
	Renderer &r = g_renderer;
#if GEA3D_CACHE_BACKDROP
	prefixes[r.building].count = 0;
	g_backdropPlans[r.building].generation = 0;
	g_backdropPlans[r.building].previous = 0;
#endif
	raster::Frame &frame = r.frame();
	frame.stripSerial = 0;
	frame.stripCoverage = false;
	frame.count = 0;
	frame.opaqueCount = 0;
	frame.blendCount = 0;
	frame.minLayer = INT_MAX;
	frame.maxLayer = INT_MIN;
	frame.xMin = INT_MAX;
	frame.xMax = INT_MIN;
	frame.width = width;
	frame.height = height;
	frame.depthBuffer = r.depthBuffer;
	r.stats = Stats();
	r.lights.reset();
	r.view.width = width;
	r.view.height = height;
	r.view.halfW = static_cast<float>(width) * 0.5f;
	r.view.halfH = static_cast<float>(height) * 0.5f;
}

void setProjection(const float *projection, float near, float far)
{
	View &v = g_renderer.view;
	std::memcpy(v.projection, projection, sizeof(v.projection));
	v.near = near < 0.0001f ? 0.0001f : near;
	v.far = far;
	v.orthographic = projection[15] == 1.0f && projection[11] == 0.0f;
	math::frustumPlanes(v.projection, v.planes);
}

void addLight(const Node &node)
{
	Lights &lights = g_renderer.lights;
	const float *view = g_renderer.view.view;
	const float color[3] = {node.lightColor[0] * node.intensity, node.lightColor[1] * node.intensity, node.lightColor[2] * node.intensity};
	const float *world = node.world;

	if (node.lightKind == kLightDirectional && lights.directionalCount < kMaxLights) {
		float direction[3];
		math::transformDirection(view, world[12] - node.target[0], world[13] - node.target[1], world[14] - node.target[2], direction);
		if (!math::normalize3(direction)) return;
		const int i = lights.directionalCount++;
		std::memcpy(lights.direction[i], direction, sizeof(direction));
		std::memcpy(lights.directionalColor[i], color, sizeof(color));
	} else if (node.lightKind == kLightPoint && lights.pointCount < kMaxLights) {
		const int i = lights.pointCount++;
		math::transformPoint(view, world[12], world[13], world[14], lights.pointPosition[i]);
		std::memcpy(lights.pointColor[i], color, sizeof(color));
		lights.pointDistance[i] = node.distance;
		lights.pointDecay[i] = node.decay;
	} else if (node.lightKind == kLightHemisphere && lights.hemisphereCount < kMaxLights) {
		float up[3];
		math::transformDirection(view, world[12], world[13], world[14], up);
		if (!math::normalize3(up)) {
			math::transformDirection(view, 0.0f, 1.0f, 0.0f, up);
			math::normalize3(up);
		}
		const int i = lights.hemisphereCount++;
		std::memcpy(lights.hemisphereUp[i], up, sizeof(up));
		std::memcpy(lights.sky[i], color, sizeof(color));
		for (int k = 0; k < 3; k++) lights.ground[i][k] = node.groundColor[k] * node.intensity;
	} else if (node.lightKind == kLightAmbient) {
		for (int k = 0; k < 3; k++) lights.ambient[k] += color[k];
	}
}

// Updates world matrices below `root` and collects what it draws and lights.
void collect(int root)
{
	std::vector<int> &stack = g_renderer.stack;
	std::vector<int> &drawables = g_renderer.drawables;
	std::vector<int> &lightNodes = g_renderer.lightNodes;
	stack.clear();
	drawables.clear();
	lightNodes.clear();
	stack.push_back(root);
	while (!stack.empty()) {
		const int id = stack.back();
		stack.pop_back();
		Node &node = g_nodes[static_cast<std::size_t>(id)];
		if (!node.visible) continue;

		refreshWorld(node);
		if (node.kind == kNodeLight) lightNodes.push_back(id);
		else if (node.kind != kNodeGroup && node.kind != kNodeCamera) drawables.push_back(id);
		for (int child = node.firstChild; child >= 0; child = g_nodes[static_cast<std::size_t>(child)].nextSibling) stack.push_back(child);
	}
}

// Frame::rows for the sorted order.
void packRowRanges(raster::Frame &frame)
{
	frame.rowStore.resize(static_cast<std::size_t>(frame.count));
	std::uint32_t *rows = frame.rowStore.data();
	for (int i = 0; i < frame.count; i++) rows[i] = frame.emittedRows[static_cast<std::size_t>(frame.order[static_cast<std::size_t>(i)])];
	frame.rows = rows;
}

// Stably reorders frame.order[first, last) by renderOrder, keeping the depth
// order within each layer: highest layer first for the nearest-first opaque
// run, lowest first for the farthest-first blended run.
void orderLayers(raster::Frame &frame, int first, int last, bool highestFirst)
{
	const std::int32_t *layers = frame.layers.data();
	std::int32_t *order = frame.order.data() + first;
	const int count = last - first;
	const int minLayer = frame.minLayer;
	const int range = frame.maxLayer - minLayer;
	if (count < 2) return;

	if (range >= kLayerCountingRange) {
		std::stable_sort(order, order + count, [layers, highestFirst](std::int32_t a, std::int32_t b) { return highestFirst ? layers[a] > layers[b] : layers[a] < layers[b]; });
		return;
	}

	Renderer &r = g_renderer;
	std::vector<std::int32_t> &counts = r.layerCounts;
	counts.assign(static_cast<std::size_t>(range + 2), 0);
	for (int i = 0; i < count; i++) {
		const int rank = layers[order[i]] - minLayer;
		counts[static_cast<std::size_t>((highestFirst ? range - rank : rank) + 1)]++;
	}
	for (int b = 1; b <= range + 1; b++) counts[static_cast<std::size_t>(b)] += counts[static_cast<std::size_t>(b - 1)];
	std::vector<std::int32_t> &sorted = r.layerOrder;
	sorted.resize(static_cast<std::size_t>(count));
	for (int i = 0; i < count; i++) {
		const int rank = layers[order[i]] - minLayer;
		sorted[static_cast<std::size_t>(counts[static_cast<std::size_t>(highestFirst ? range - rank : rank)]++)] = order[i];
	}
	std::memcpy(order, sorted.data(), static_cast<std::size_t>(count) * sizeof(std::int32_t));
}

// Nearest-first order for opaque primitives, farthest-first for blended;
// by renderOrder first when the frame has several (three.js's order).
// Reads only the dense key arrays, never the primitive records.
void sortFrame()
{
	Renderer &r = g_renderer;
	raster::Frame &frame = r.frame();
	const int n = frame.count;
	frame.order.resize(static_cast<std::size_t>(n));
	r.keys.resize(static_cast<std::size_t>(n));
	r.bucketStarts.assign(2 * (kDepthBuckets + 1), 0);
	frame.opaqueCount = 0;
	frame.blendCount = 0;
	if (n == 0) {
		packRowRanges(frame);
		return;
	}

	const float *keys = frame.sortKeys.data();
	const std::uint8_t *blended = frame.blended.data();
	float lo = keys[0], hi = lo;
	for (int i = 1; i < n; i++) {
		lo = keys[i] < lo ? keys[i] : lo;
		hi = keys[i] > hi ? keys[i] : hi;
	}
	const float range = hi - lo;
	const float scale = range > 0.000001f ? static_cast<float>(kDepthBuckets - 1) / range : 0.0f;

	// One counting sort over [opaque buckets | blended buckets]. Opaque is the
	// exact reverse of the painter's order, ties included (later primitives
	// win a tie, as they would painting back-to-front), so opaque keys count
	// down from the far end and are placed walking the store backwards.
	std::int32_t *counts = r.bucketStarts.data();
	int blendedCount = 0;
	for (int i = 0; i < n; i++) {
		const int painter = minInt(static_cast<int>((hi - keys[i]) * scale), kDepthBuckets - 1);
		const int bucket = blended[i] ? kDepthBuckets + 1 + painter : kDepthBuckets - 1 - painter;
		r.keys[static_cast<std::size_t>(i)] = bucket;
		counts[bucket + 1]++;
		blendedCount += blended[i];
	}
	frame.opaqueCount = n - blendedCount;
	frame.blendCount = blendedCount;
	for (int b = 1; b <= 2 * kDepthBuckets + 1; b++) counts[b] += counts[b - 1];
	for (int k = 0; k < n; k++) {
		const int i = n - 1 - k;
		if (blended[i]) continue;
		frame.order[static_cast<std::size_t>(counts[r.keys[static_cast<std::size_t>(i)]]++)] = i;
	}
	for (int i = 0; i < n; i++) {
		if (!blended[i]) continue;
		frame.order[static_cast<std::size_t>(counts[r.keys[static_cast<std::size_t>(i)]]++)] = i;
	}
	if (frame.minLayer < frame.maxLayer) {
		orderLayers(frame, 0, frame.opaqueCount, true);
		orderLayers(frame, frame.opaqueCount, n, false);
	}
	packRowRanges(frame);
}

// ---------------------------------------------------------------- present

// One band row out to the target: 32-byte blocks (LDM/STM bursts on
// Cortex-M) when both ends are word aligned, else memcpy.
GEA3D_INLINE void copyRow(Pixel *dst, const Pixel *src, std::size_t bytes)
{
	struct Block {
		std::uint32_t words[8];
	};
	if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) & 3u) != 0) {
		std::memcpy(dst, src, bytes);
		return;
	}
	Block *to = reinterpret_cast<Block *>(dst);
	const Block *from = reinterpret_cast<const Block *>(src);
	const std::size_t blocks = bytes / sizeof(Block);
	for (std::size_t i = 0; i < blocks; i++) to[i] = from[i];
	const std::size_t done = blocks * sizeof(Block);
	std::memcpy(reinterpret_cast<std::uint8_t *>(dst) + done, reinterpret_cast<const std::uint8_t *>(src) + done, bytes - done);
}

#if GEA3D_DMA2D_COPY
// Band copy-out on DMA2D (RGB565, memory to memory). A copy starts once the
// previous one (or the engine's own DMA2D work) is done. The data cache is
// cleaned before the first copy (no dirty line may later overwrite what DMA2D
// wrote) and dropped after the last (no stale line may be read): whole-cache
// operations, since the 4 KB cache holds far fewer lines than the target.
static_assert(sizeof(Pixel) == 2, "DMA2D band copies are RGB565");

void waitBandCopy()
{
	while ((DMA2D->CR & DMA2D_CR_START) != 0) {}
}

void startBandCopy(Pixel *dst, int stride, const Pixel *src, int width, int rows)
{
	waitBandCopy();
	__DSB();
	constexpr std::uint32_t kRgb565 = 2;
	DMA2D->CR = 0;
	DMA2D->FGPFCCR = kRgb565;
	DMA2D->FGMAR = reinterpret_cast<std::uint32_t>(src);
	DMA2D->FGOR = 0;
	DMA2D->OPFCCR = kRgb565;
	DMA2D->OMAR = reinterpret_cast<std::uint32_t>(dst);
	DMA2D->OOR = static_cast<std::uint32_t>(stride - width);
	DMA2D->NLR = (static_cast<std::uint32_t>(width) << DMA2D_NLR_PL_Pos) | static_cast<std::uint32_t>(rows);
	DMA2D->CR |= DMA2D_CR_START;
}
#endif

// Each band's primitives in sorted order (Bands::items[starts[b]..starts[b+1]),
// the first opaque[b] of them opaque), so a band never visits the primitives
// that miss it and reads no sort order.
void buildBandLists(const raster::Frame &frame, int y0, int y1, Bands &bands)
{
	const int count = (y1 - y0) / bands.rows + 1;
	bands.bandOfRow.resize(static_cast<std::size_t>(y1 - y0 + 1));
	for (int y = y0; y <= y1; y++) bands.bandOfRow[static_cast<std::size_t>(y - y0)] = (y - y0) / bands.rows;
	bands.starts.assign(static_cast<std::size_t>(count + 1), 0);
	bands.opaque.assign(static_cast<std::size_t>(count), 0);

	const int *bandOf = bands.bandOfRow.data();
	int *starts = bands.starts.data();
	for (int i = 0; i < frame.count; i++) {
		const int first = maxInt(static_cast<std::int16_t>(frame.rows[i] & 0xFFFFu), y0);
		const int last = minInt(static_cast<std::int16_t>(frame.rows[i] >> 16), y1);
		if (first > last) continue;
		for (int b = bandOf[first - y0]; b <= bandOf[last - y0]; b++) starts[b + 1]++;
	}
	for (int b = 0; b < count; b++) starts[b + 1] += starts[b];

	bands.items.resize(static_cast<std::size_t>(starts[count]));
	bands.next.assign(bands.starts.begin(), bands.starts.end() - 1);
	int *next = bands.next.data();
	int *opaque = bands.opaque.data();
	std::int32_t *items = bands.items.data();
	for (int i = 0; i < frame.count; i++) {
		const int first = maxInt(static_cast<std::int16_t>(frame.rows[i] & 0xFFFFu), y0);
		const int last = minInt(static_cast<std::int16_t>(frame.rows[i] >> 16), y1);
		if (first > last) continue;
		const bool isOpaque = i < frame.opaqueCount;
		const std::int32_t prim = frame.order[static_cast<std::size_t>(i)];
		for (int b = bandOf[first - y0]; b <= bandOf[last - y0]; b++) {
			items[next[b]++] = prim;
			opaque[b] += isOpaque;
		}
	}
}

raster::BandList bandList(const Bands &bands, int band)
{
	const std::size_t at = static_cast<std::size_t>(band);
	const int start = bands.starts[at];
	return raster::BandList{bands.items.data() + start, bands.starts[at + 1] - start, bands.opaque[at]};
}

// Rasterizes the frame's viewport part of [x0..x1] x [y0..y1].
void rasterizeInto(const raster::Frame &frame, Pixel *base, int stride, int x0, int y0, int x1, int y1)
{
	x1 = std::min(x1, frame.width - 1);
	y1 = std::min(y1, frame.height - 1);
	if (x0 > x1 || y0 > y1) return;

	Bands &bands = g_renderer.bands;
	const int width = x1 - x0 + 1;
#if GEA3D_ASYNC_PRESENT && !defined(GEA3D_BAND_ROWS)
	// A target in PSRAM (the ESP32-P4's swapped scanout buffers) takes the
	// raster in bands of internal RAM, painter's order, each copied out in one
	// sequential pass: coverage mode straight into PSRAM cost the CrowPanel 5.0
	// ~65 ms of a Lantern frame, the same figure painter's order in fast
	// memory cut to ~20 ms on the 7.0.
	if (width > bands.width && !esp_ptr_internal(base + static_cast<std::ptrdiff_t>(y0) * stride + x0)) {
		// Shorter bands before no bands: a 480-wide panel needs one 30 KB
		// block for 32 rows, and internal RAM another app left fragmented
		// may not hold one. Neon Drift then rastered straight into PSRAM at
		// 35 fps; 16-row bands keep it at full speed.
		// MALLOC_CAP_DMA keeps the band out of LP RAM: the S31 and P4 heaps
		// hand out their slow low-power RAM as MALLOC_CAP_INTERNAL too, and
		// once main SRAM had no 15 KB block left, Neon Drift's 16-row band
		// landed there and rastered at 5 fps instead of 50.
		const int bandWidth = std::max(width, frame.width);
		for (int bandRows = 32; bandRows >= 8; bandRows /= 2) {
			Pixel *pixels = static_cast<Pixel *>(heap_caps_aligned_alloc(16, static_cast<std::size_t>(bandWidth) * bandRows * sizeof(Pixel), MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT));
			if (!pixels) continue;
			if (bands.pixels) heap_caps_free(bands.pixels);
			bands.pixels = pixels;
			bands.width = bandWidth;
			bands.rows = bandRows;
			break;
		}
	}
#endif
	if (!bands.pixels || width > bands.width) {
		raster::Rasterizer rasterizer(frame, g_renderer.scratch, base, stride, x0, y0, x1, y1);
		rasterizer.run();
		return;
	}

	buildBandLists(frame, y0, y1, bands);
	const std::size_t rowBytes = static_cast<std::size_t>(width) * sizeof(Pixel);
	const bool keepUnder = frame.background.mode == raster::kBackgroundNone;
#if GEA3D_DMA2D_COPY
	if (bands.spare) SCB_CleanInvalidateDCache();
#endif
	int band = 0;
	for (int bandY = y0; bandY <= y1; bandY += bands.rows, band++) {
		const int bandLast = minInt(bandY + bands.rows - 1, y1);
		Pixel *buffer = (band & 1) != 0 && bands.spare ? bands.spare : bands.pixels;
		// The band buffer addressed in screen coordinates, stride = width.
		Pixel *bandBase = buffer - (static_cast<std::ptrdiff_t>(bandY) * width + x0);
		Pixel *target = base + static_cast<std::ptrdiff_t>(bandY) * stride + x0;
		const int rows = bandLast - bandY + 1;
		if (keepUnder) {
			for (int y = 0; y < rows; y++) std::memcpy(buffer + static_cast<std::ptrdiff_t>(y) * width, target + static_cast<std::ptrdiff_t>(y) * stride, rowBytes);
		}
		raster::Rasterizer rasterizer(frame, g_renderer.scratch, bandBase, width, x0, bandY, x1, bandLast, raster::Occlusion::kPainter);
		rasterizer.runPainter(bandList(bands, band));
#if GEA3D_DMA2D_COPY
		if (bands.spare) {
			startBandCopy(target, stride, buffer, width, rows);
			continue;
		}
#endif
		for (int y = 0; y < rows; y++) copyRow(target + static_cast<std::ptrdiff_t>(y) * stride, buffer + static_cast<std::ptrdiff_t>(y) * width, rowBytes);
	}
#if GEA3D_DMA2D_COPY
	if (bands.spare) {
		waitBandCopy();
		SCB_CleanInvalidateDCache();
	}
#endif
}

#if GEA3D_ASYNC_PRESENT
// A target in internal RAM (the display's staged strip) takes painter's order
// straight into it: the background, then the region's primitives back to
// front. Coverage mode suits slow target memory only; in fast memory its
// per-pixel coverage bits, and the depth scratch it zeroes for every region
// once anything blends, cost more than the overdraw they save (Neon Drift on
// the CrowPanel 7.0: 66 -> 19.5 ms of raster a frame).
// The UI paints the underlay in strips of one height, top to bottom, every
// frame: each strip's primitives come from bands of that height built once
// per frame, not from a scan of every primitive per strip.
struct StripLists {
	const raster::Frame *frame = nullptr;
	std::uint32_t serial = 0;
	int rows = 0;
	Bands bands;
};
// One per frame slot: the build core fills the building frame's lists for
// the strip height the painter last used (g_stripRowsHint), so the painter
// core no longer spends ~0.75 ms a frame on them.
StripLists g_stripLists[2];
#if GEA3D_CACHE_BACKDROP
struct BackdropStorage {
	static constexpr std::size_t limit = GEA3D_BACKDROP_CACHE_KB * 1024u;
	static void *allocate(std::size_t bytes) { return heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT); }
	static void release(void *ptr) { heap_caps_free(ptr); }
};
raster::BackdropCache<BackdropStorage> g_backdrop;
std::uint64_t g_shownGeneration = 0;
#endif
void prebuildStripLists(const raster::Frame &frame, int slot, bool buildingAhead)
{
	const int rows = g_stripRowsHint.load(std::memory_order_relaxed);
	if (rows <= 0 || slot < 0 || slot > 1) return;
	StripLists &cache = g_stripLists[slot];
	cache.bands.rows = rows;
	buildBandLists(frame, 0, frame.height - 1, cache.bands);
	cache.frame = &frame;
	cache.serial = g_frameSerial[slot];
	cache.rows = rows;
#if GEA3D_CACHE_BACKDROP
	// Only the async build guarantees the opposite slot is the immutable
	// frame currently being shown. A lazily built strip list has no plan.
	if (!buildingAhead || !raster::BackdropPlan::eligible(frame)) return;
	static std::uint64_t generation = 0;
	auto &plan = g_backdropPlans[slot];
	plan.generation = ++generation;
	const auto &prior = g_stripLists[slot ^ 1];
	const auto previous = g_backdropPlans[slot ^ 1].generation;
	if (!previous || prior.rows != rows || prior.bands.starts.size() != cache.bands.starts.size()) return;
	plan.previous = previous;
	plan.shared.resize(cache.bands.starts.size() - 1);
	raster::BackdropPlan::Matches matches;
	// Identical inputs guarantee the prefix in both slots is identical.
	// Avoid pulling those records from PSRAM just to compare them.
	const auto &a = prefixes[slot], &b = prefixes[slot ^ 1];
	if (a.count && a.count == b.count && !std::memcmp(&a.key, &b.key, sizeof(a.key))) {
		for (int i = 0; i < a.count && i < 1024; ++i) matches.bits[i >> 5] |= 1u << (i & 31);
	}
	for (int i = 0; i < static_cast<int>(plan.shared.size()); ++i)
		plan.shared[i] = raster::BackdropPlan::common(frame, bandList(cache.bands, i), *prior.frame, bandList(prior.bands, i), matches);
#else
	(void)buildingAhead;
#endif
}

// Second-core share of a staged strip (rasterizePainterInPlace). Lantern on
// the CrowPanel 5.0 spent ~18 ms a frame painting strips on one core while
// the other built the next frame in ~14 ms; the helper paints the lower 3/8
// of each strip there, above the build, and Lantern went from ~27 to ~30 fps.
// Measured and dropped: half of each strip (the helper's raster and the build
// contend for the shared cache: the build took 32 ms instead of 21), and
// chunks claimed by work stealing at or below the build's priority (the
// helper got 16-20% of the chunks, mid-chunk preemption left this core
// waiting on it, and three rasterizers per strip re-walked the band list).
#ifndef GEA3D_SPLIT_STRIPS
#if defined(CONFIG_IDF_TARGET_ESP32P4)
#define GEA3D_SPLIT_STRIPS 1
#else
#define GEA3D_SPLIT_STRIPS 0
#endif
#endif
constexpr int kSplitMinRows = 8;
struct SplitJob {
	const raster::Frame *frame;
	raster::BandList list;
	Pixel *base;
	int stride, x0, y0, x1, y1;
};
SplitJob g_splitJob{};
raster::Scratch g_splitScratch;
SemaphoreHandle_t g_splitWork = nullptr;
SemaphoreHandle_t g_splitDone = nullptr;
TaskHandle_t g_splitTask = nullptr;
bool g_splitFailed = false;
#if GEA3D_SPLIT_STRIPS
// Only the app task spends this budget. The builder publishes its finish
// time through the build-done semaphore. Reserve most of the measured
// slack for scanout, varying geometry, and shared-cache contention.
std::atomic<bool> g_sceneBuilding{false};
std::int64_t g_buildStartUs = 0, g_buildEndUs = 0;
std::int64_t g_shareUs = 0;
#endif

void splitTaskMain(void *)
{
	for (;;) {
		xSemaphoreTake(g_splitWork, portMAX_DELAY);
		const SplitJob job = g_splitJob;
		raster::Rasterizer lower(*job.frame, g_splitScratch, job.base, job.stride, job.x0, job.y0, job.x1, job.y1, raster::Occlusion::kPainter);
		lower.runPainter(job.list);
		xSemaphoreGive(g_splitDone);
	}
}

bool ensureSplitTask()
{
	if (!GEA3D_SPLIT_STRIPS || portNUM_PROCESSORS < 2) return false;
	if (g_splitTask) return true;
	if (g_splitFailed) return false;
	g_splitFailed = true;
	g_splitWork = xSemaphoreCreateBinary();
	g_splitDone = xSemaphoreCreateBinary();
	if (!g_splitWork || !g_splitDone) return false;
	const BaseType_t core = xPortGetCoreID() == 0 ? 1 : 0;
	// The S3 runtime can already run at the highest FreeRTOS priority.
	const UBaseType_t priority = std::min<UBaseType_t>(uxTaskPriorityGet(nullptr) + 1, configMAX_PRIORITIES - 1);
	if (createWorker(splitTaskMain, "gea3d_split", 6144, priority, &g_splitTask, core) != pdPASS || !g_splitTask) {
		g_splitTask = nullptr;
		return false;
	}
	g_splitFailed = false;
	return true;
}

// Paints rows y0..y1 of a staged strip with the helper; false when the strip
// is too short to share or there is no helper.
bool paintShared(const raster::Frame &frame, const raster::BandList &list, Pixel *base, int stride, int x0, int y0, int x1, int y1)
{
	const int rows = y1 - y0 + 1;
#if GEA3D_SPLIT_STRIPS
	const bool building = g_sceneBuilding.load(std::memory_order_acquire);
	if (building && (g_shareUs <= 0 || list.count < 4)) return false;
#endif
	if (rows < kSplitMinRows || !ensureSplitTask()) return false;
#if defined(GEA3D_SPLIT_EIGHTHS)
	const int helperRows = (rows * GEA3D_SPLIT_EIGHTHS) / 8;
#elif defined(CONFIG_IDF_TARGET_ESP32S3)
	// The S3 helper also handles scanout. Two rows
	// per 12-row strip minimized frame time in the WB-B workload.
	const int helperRows = rows / 6;
#else
	const int helperRows = (rows * 3) / 8;
#endif
	if (helperRows <= 0 || helperRows >= rows) return false;
#if GEA3D_SPLIT_STRIPS
	const auto startUs = building ? esp_timer_get_time() : 0;
#endif
	const int mid = y1 + 1 - helperRows;
	g_splitJob = SplitJob{&frame, list, base, stride, x0, mid, x1, y1};
	xSemaphoreGive(g_splitWork);
	raster::Rasterizer upper(frame, g_renderer.scratch, base, stride, x0, y0, x1, mid - 1, raster::Occlusion::kPainter);
	upper.runPainter(list);
	xSemaphoreTake(g_splitDone, portMAX_DELAY);
#if GEA3D_SPLIT_STRIPS
	if (building) g_shareUs -= esp_timer_get_time() - startUs;
#endif
	return true;
}

bool rasterizePainterInPlace(const raster::Frame &frame, Pixel *base, int stride, int x0, int y0, int x1, int y1)
{
	if (!esp_ptr_internal(base + static_cast<std::ptrdiff_t>(y0) * stride + x0)) return false;
	x1 = std::min(x1, frame.width - 1);
	y1 = std::min(y1, frame.height - 1);
	if (x0 > x1 || y0 > y1) return true;

	const int rows = y1 - y0 + 1;
	// The tallest full-width strip is the staging height (a run's first and
	// last strips can be shorter; narrower boxes stage taller strips): the
	// next builds hash bands and prebuild lists at it.
	if (x0 == 0 && x1 == frame.width - 1 && rows > g_stripRowsHint.load(std::memory_order_relaxed)) g_stripRowsHint.store(rows, std::memory_order_relaxed);
	const std::ptrdiff_t slot = &frame - g_renderer.frames;
	raster::BandList list{nullptr, 0, 0};
	bool listed = false;
	if (slot >= 0 && slot < 2) {
		StripLists &cache = g_stripLists[slot];
		const std::uint32_t serial = g_frameSerial[slot];
		bool fresh = cache.frame == &frame && cache.serial == serial && cache.rows > 0;
		if (!fresh && y0 % rows == 0) {
			cache.bands.rows = rows;
			buildBandLists(frame, 0, frame.height - 1, cache.bands);
			cache.frame = &frame;
			cache.serial = serial;
			cache.rows = rows;
			fresh = true;
		}
		// Any strip inside one band reads that band's list (the build core
		// made it, at the staging height); the extra primitives clip away. A
		// strip across two bands (a UI dirty box moved its start) scans.
		if (fresh && y0 / cache.rows == y1 / cache.rows) {
			list = bandList(cache.bands, y0 / cache.rows);
			listed = true;
		}
	}
	if (!listed) {
		std::vector<std::int32_t> &items = g_renderer.bands.items;
		items.clear();
		int opaque = 0;
		for (int i = 0; i < frame.count; i++) {
			const int first = static_cast<std::int16_t>(frame.rows[i] & 0xFFFFu);
			const int last = static_cast<std::int16_t>(frame.rows[i] >> 16);
			if (last < y0 || first > y1) continue;
			items.push_back(frame.order[static_cast<std::size_t>(i)]);
			opaque += i < frame.opaqueCount;
		}
		list = raster::BandList{items.data(), static_cast<int>(items.size()), opaque};
	}
#if GEA3D_CACHE_BACKDROP
	if (listed && g_backdrop.paint(frame, list, g_renderer.scratch, base, stride, x0, y0, x1, y1, g_stripLists[slot].rows, g_backdropPlans[slot])) return true;
#endif
	if (paintShared(frame, list, base, stride, x0, y0, x1, y1)) return true;
	raster::Rasterizer rasterizer(frame, g_renderer.scratch, base, stride, x0, y0, x1, y1, raster::Occlusion::kPainter);
	rasterizer.runPainter(list);
	return true;
}
#endif

// Display::flushRectsRasterized chunk: pixels hold rows [oy, oy + h) of a
// full-width band, so the chunk width is its stride.
void rasterChunk(Pixel *pixels, int width, int height, int ox, int oy, void *user)
{
	const raster::Frame &frame = *static_cast<const raster::Frame *>(user);
	Pixel *base = pixels - (static_cast<std::ptrdiff_t>(oy) * width + ox);
	rasterizeInto(frame, base, width, ox, oy, ox + width - 1, oy + height - 1);
}

int displayWidth(int fallback)
{
	auto *canvas = pd::Display::canvas();
	const int width = canvas ? canvas->width() : 0;
	return width > 0 ? width : fallback;
}

bool presentDirect(raster::Frame &frame)
{
	if (frame.width <= 0 || frame.height <= 0) return false;

	const pd::DisplayFlushRect rect{0, 0, displayWidth(frame.width) - 1, frame.height - 1};
	pd::Display::flushRectsRasterized(&rect, 1, rasterChunk, &frame, true);
	pd::Display::rebindCanvasToFramebuffer();
	return true;
}

#if GEA3D_PRESENT_COMMANDS
std::vector<gea::framework::graphics::TriangleEntry> g_entries;

bool presentCommands(raster::Frame &frame)
{
	g_entries.clear();
	for (int i = frame.count - 1; i >= 0; i--) {
		const std::int32_t index = frame.order[static_cast<std::size_t>(i)];
		const Prim &prim = frame.prims[index];
		if (prim.type != raster::kTriangle) continue;
		gea::framework::graphics::TriangleEntry entry{};
		entry.x0 = static_cast<std::int16_t>(prim.x[0] >> 4);
		entry.y0 = static_cast<std::int16_t>(prim.y[0] >> 4);
		entry.x1 = static_cast<std::int16_t>(prim.x[1] >> 4);
		entry.y1 = static_cast<std::int16_t>(prim.y[1] >> 4);
		entry.x2 = static_cast<std::int16_t>(prim.x[2] >> 4);
		entry.y2 = static_cast<std::int16_t>(prim.y[2] >> 4);
		entry.color = prim.color;
		const std::uint32_t rows = frame.emittedRows[static_cast<std::size_t>(index)];
		entry.rowY0 = static_cast<std::int16_t>(rows & 0xFFFFu);
		entry.rowY1 = static_cast<std::int16_t>(rows >> 16);
		g_entries.push_back(entry);
	}
	pd::DisplayPresentCommand commands[2];
	int count = 0;
	const raster::Background &bg = frame.background;
	if (bg.mode != raster::kBackgroundNone) {
		commands[count] = {};
		commands[count].type = pd::DisplayPresentCommandType::FillRectRgb565;
		commands[count].fillRectRgb565 = {0, 0, frame.width, frame.height, raster::detail::packColor(bg.top[0], bg.top[1], bg.top[2]), 255};
		count++;
	}
	commands[count] = {};
	commands[count].type = pd::DisplayPresentCommandType::FillTrianglesRgb565;
	commands[count].fillTrianglesRgb565.entries = g_entries.data();
	commands[count].fillTrianglesRgb565.count = static_cast<int>(g_entries.size());
	commands[count].fillTrianglesRgb565.alpha = 255;
	count++;
	return pd::Display::present(commands, count);
}
#endif

#if GEA3D_UNDERLAY && !GEA3D_PRESENT_COMMANDS
// Engine callback: paints the last frame into the display canvas, clipped to
// the canvas's current clip (a dirty region or one flush band).
void paintUnderlay(int x0, int y0, int x1, int y1, void *user)
{
	auto *canvas = pd::Display::canvas();
	if (!canvas || !canvas->pixels()) return;

	int cx0 = 0, cy0 = 0, cx1 = -1, cy1 = -1;
	canvas->currentClip(&cx0, &cy0, &cx1, &cy1);
	x0 = std::max({x0, cx0, 0});
	y0 = std::max({y0, cy0, 0});
	x1 = std::min({x1, cx1, canvas->width() - 1});
	y1 = std::min({y1, cy1, canvas->height() - 1});
	if (x0 > x1 || y0 > y1) return;

	const int stride = canvas->strideBytes() / static_cast<int>(sizeof(Pixel));
#if GEA3D_ASYNC_PRESENT
	if (rasterizePainterInPlace(*static_cast<const raster::Frame *>(user), canvas->pixels(), stride, x0, y0, x1, y1)) return;
#endif
	rasterizeInto(*static_cast<const raster::Frame *>(user), canvas->pixels(), stride, x0, y0, x1, y1);
}

// Engine callback for targets that record draw commands: the last frame's
// background and primitives in runPainter's order, without a depth buffer.
void describeUnderlay(gea::framework::display::Underlay::Sink &sink, void *user)
{
	using Primitive = gea::framework::display::Underlay::Primitive;
	const raster::Frame &frame = *static_cast<const raster::Frame *>(user);
	const auto rgb = [](const std::uint8_t *c) { return static_cast<std::uint32_t>(c[0]) << 16 | static_cast<std::uint32_t>(c[1]) << 8 | c[2]; };
	const raster::Background &bg = frame.background;
	if (bg.mode != raster::kBackgroundNone) sink.background(rgb(bg.top), rgb(bg.mode == raster::kBackgroundGradient ? bg.bottom : bg.top));

	const auto emit = [&sink, &frame](std::int32_t index) {
		const Prim &prim = frame.prims[index];
		Primitive out;
		const bool blend = (prim.flags & raster::kBlend) != 0;
		for (int i = 0; i < 3; i++) {
			out.x[i] = prim.x[i];
			out.y[i] = prim.y[i];
			out.color[i] = static_cast<std::uint32_t>(prim.r[i]) << 16 | static_cast<std::uint32_t>(prim.g[i]) << 8 | prim.b[i];
		}
		out.kind = prim.type == raster::kLine ? Primitive::kLine : Primitive::kTriangle;
		out.blend = blend && (prim.flags & raster::kAdd) != 0 ? Primitive::kAdd : Primitive::kSourceOver;
		out.alpha = blend ? prim.alpha : 255;
		out.width = prim.width;
		sink.primitive(out);
	};
	const std::int32_t *order = frame.order.data();
	const std::int32_t *layers = frame.layers.data();
	int opaque = frame.opaqueCount - 1;
	int blended = frame.opaqueCount;
	const int count = frame.opaqueCount + frame.blendCount;
	while (opaque >= 0 || blended < count) {
		bool takeBlended = opaque < 0;
		if (!takeBlended && blended < count) {
			const std::int32_t o = order[opaque];
			const std::int32_t b = order[blended];
			takeBlended = layers[b] < layers[o] || (layers[b] == layers[o] && frame.sortKeys[b] > frame.sortKeys[o]);
		}
		emit(takeBlended ? order[blended++] : order[opaque--]);
	}
}

// The display's draw canvas for state only (the dirty box), where the target
// splits it from pixel access. A double-buffered panel readies its back buffer
// the first time Display::canvas() is asked for, copying every stale pixel in
// from the front; asked here, before the UI's refresh can say it repaints the
// whole frame, that was a full-screen PSRAM copy every frame.
extern "C" gea::framework::graphics::Canvas *gea_display_state_canvas() __attribute__((weak));

// `hash` is the frame's band hashes, or null when it has none: then every
// row is dirty. Rows whose bands match the frame on screen stay as they are,
// so the UI repaints, recomposites and copies out only what moved.
bool presentUnderlay(raster::Frame &frame, const std::vector<std::uint64_t> *hash = nullptr)
{
	if (!gea::framework::display::Underlay::composited()) {
		g_shownBandHashValid = false;
		return false;
	}

	auto *canvas = gea_display_state_canvas ? gea_display_state_canvas() : nullptr;
	if (!canvas) canvas = pd::Display::canvas();
	if (!canvas || frame.width <= 0 || frame.height <= 0) {
		g_shownBandHashValid = false;
		return false;
	}

	// Changed bands as row runs; unchanged bands between them stay clean, so
	// a frame whose motion sits in a few separate bands repaints only those.
	constexpr int kMaxRuns = 8;
	int runFirst[kMaxRuns];
	int runLast[kMaxRuns];
	int runs = 0;
	bool incremental = false;
	const int hashRows = hash ? g_bandHashRows[hash == &g_bandHash[1] ? 1 : 0] : kBandHashRows;
#if GEA3D_CACHE_BACKDROP
	const int slot = hash == &g_bandHash[1] ? 1 : 0;
	const auto &plan = g_backdropPlans[slot];
	const bool sameGrid = hash && &frame == &g_renderer.frames[slot] && plan.previous &&
	                      plan.previous == g_shownGeneration && hashRows == g_stripLists[slot].rows &&
	                      plan.shared.size() == hash->size();
	g_shownGeneration = hash && &frame == &g_renderer.frames[slot] ? plan.generation : 0;
#endif
	if (hash && g_shownBandHashValid && g_shownBandHashRows == hashRows && g_shownBandHash.size() == hash->size() && gea::framework::display::Underlay::active()) {
		incremental = true;
		const int bands = static_cast<int>(hash->size());
		for (int b = 0; b < bands; b++) {
			if ((*hash)[b] == g_shownBandHash[b]) continue;
#if GEA3D_CACHE_BACKDROP
			// A moving depth range can change bucket hashes while leaving
			// every projected primitive and its draw order identical. Both
			// lists must end here, or a foreground object appeared/disappeared.
			if (sameGrid && plan.shared[b] > 0 &&
			    plan.shared[b] == bandList(g_stripLists[slot].bands, b).count &&
			    plan.shared[b] == bandList(g_stripLists[slot ^ 1].bands, b).count) continue;
#endif
			if (runs > 0 && runLast[runs - 1] == b - 1) {
				runLast[runs - 1] = b;
			} else if (runs < kMaxRuns) {
				runFirst[runs] = runLast[runs] = b;
				runs++;
			} else {
				runLast[runs - 1] = b;  // out of runs: extend the last one
			}
		}
		for (int k = 0; k < runs; k++) {
			runFirst[k] *= hashRows;
			runLast[k] = std::min(frame.height - 1, (runLast[k] + 1) * hashRows - 1);
		}
	} else {
		runFirst[0] = 0;
		runLast[0] = frame.height - 1;
		runs = 1;
	}
	// Columns: those this frame's primitives reach and those the shown
	// frame's did (to restore what they covered). Everything when the
	// background changed, or without a hash to trust.
	const int frameX0 = maxInt(frame.xMin, 0), frameX1 = minInt(frame.xMax, frame.width - 1);
	int x0 = 0, x1 = frame.width - 1;
	if (incremental && g_shownBandSeed == frame.bandSeed) {
		x0 = minInt(frameX0 <= frameX1 ? frameX0 : INT_MAX, g_shownX0 <= g_shownX1 ? g_shownX0 : INT_MAX);
		x1 = maxInt(frameX0 <= frameX1 ? frameX1 : INT_MIN, g_shownX0 <= g_shownX1 ? g_shownX1 : INT_MIN);
		if (x0 > x1) {
			x0 = 0;
			x1 = frame.width - 1;
		}
	}
	g_shownX0 = frameX0;
	g_shownX1 = frameX1;
	g_shownBandSeed = frame.bandSeed;
	if (hash) {
		g_shownBandHash = *hash;
		g_shownBandHashRows = hashRows;
		g_shownBandHashValid = true;
	} else {
		g_shownBandHashValid = false;
	}

	gea::framework::display::Underlay::set(paintUnderlay, &frame, 0, 0, frame.width - 1, frame.height - 1, describeUnderlay);
	// A background colour fills the frame before any triangle: every pixel of
	// it is written, so the UI's refresh need not restore what was there.
	gea::framework::display::Underlay::setOpaque(frame.background.mode != raster::kBackgroundNone);
	for (int k = 0; k < runs; k++) canvas->markDirty(x0, runFirst[k], x1, runLast[k]);
	return true;
}
#endif

bool presentSurface(raster::Frame &frame)
{
	const int slot = g_surfaces.find(g_renderer.surface);
	if (slot < 0) return false;

	const int width = g_surfaces.width[slot];
	const int height = g_surfaces.height[slot];
	rasterizeInto(frame, g_surfaces.pixels[slot], width, 0, 0, std::min(width, frame.width) - 1, std::min(height, frame.height) - 1);
	return true;
}

#if GEA3D_ASYNC_PRESENT
TaskHandle_t g_presentTask = nullptr;
SemaphoreHandle_t g_presentWork = nullptr;
SemaphoreHandle_t g_presentDone = nullptr;
raster::Frame *g_presentFrame = nullptr;
volatile bool g_presentOk = true;

void presentTaskMain(void *)
{
	for (;;) {
		xSemaphoreTake(g_presentWork, portMAX_DELAY);
		g_presentOk = presentDirect(*g_presentFrame);
		xSemaphoreGive(g_presentDone);
	}
}

bool ensurePresentTask()
{
	if (g_presentTask) return true;
	g_presentWork = xSemaphoreCreateBinary();
	g_presentDone = xSemaphoreCreateBinary();
	if (!g_presentWork || !g_presentDone) return false;
	// "Done" starts available: the first frame must not wait.
	xSemaphoreGive(g_presentDone);
	const BaseType_t ok = createWorker(presentTaskMain, "gea3d_present", 12288, 20, &g_presentTask, 0);
	return ok == pdPASS;
}

// Blocks until the previous asynchronous present released its frame.
void waitForPresent()
{
	if (!g_presentTask) return;
	xSemaphoreTake(g_presentDone, portMAX_DELAY);
	xSemaphoreGive(g_presentDone);
}
#else
void waitForPresent() {}
#endif

// Hands the built frame to its destination. Returns false when rejected.
// `hash`: the frame's band hashes, when it has them (drawScene builds).
bool present(const std::vector<std::uint64_t> *hash = nullptr)
{
	Renderer &r = g_renderer;
	raster::Frame &frame = r.frame();
	r.stats.primitives = frame.count;

	if (r.surface >= 0) {
		waitForPresent();
		return presentSurface(frame);
	}
#if GEA3D_PRESENT_COMMANDS
	return presentCommands(frame);
#else
#if GEA3D_UNDERLAY
	waitForPresent();
	if (presentUnderlay(frame, hash)) {
		r.stats.composited = 1;
		return true;
	}
	gea::framework::display::Underlay::clear();
#endif
#if GEA3D_ASYNC_PRESENT
	if (ensurePresentTask()) {
		// Wait for frame N-1, hand frame N to core 0 and build N+1 in the
		// other slot while it streams.
		xSemaphoreTake(g_presentDone, portMAX_DELAY);
		const bool previousOk = g_presentOk;
		g_presentFrame = &frame;
		xSemaphoreGive(g_presentWork);
		r.building ^= 1;
		return previousOk;
	}
#endif
	return presentDirect(frame);
#endif
}

void setBackground(raster::Background &background, double bgColor)
{
	if (bgColor < 0) {
		background.mode = raster::kBackgroundNone;
		return;
	}
	background.mode = raster::kBackgroundFlat;
	hexToRgb(bgColor, background.top);
	std::memcpy(background.bottom, background.top, sizeof(background.top));
}


#if GEA3D_ASYNC_PRESENT && GEA3D_UNDERLAY && !GEA3D_PRESENT_COMMANDS
// Frame build on the other core. drawScene presents the frame built during
// the previous call and hands this call's build to a task pinned beside the
// display's row worker, below it in priority: the build (world matrices,
// transform, clip, sort) overlaps the UI's strip loop instead of preceding it,
// for one frame of latency. The build reads nodes, buffers, geometries and
// materials and writes world matrices, so every other entry point waits for
// it first; the painter reads only the shown frame, the band lists and the
// raster scratch, none of which the build touches.
#define GEA3D_ASYNC_BUILD 1
extern "C" void gea_render_worker_block_when_idle(bool on) __attribute__((weak));

struct BuildJob {
	int scene = -1;
	int camera = -1;
	int width = 0;
	int height = 0;
};

TaskHandle_t g_buildTask = nullptr;
SemaphoreHandle_t g_buildWork = nullptr;
SemaphoreHandle_t g_buildDone = nullptr;
BuildJob g_buildJob;
bool g_buildInFlight = false;
// The presented frame's stats while the next build overwrites the live ones.
Stats g_shownStats;
bool g_buildFailed = false;
// The slot holding a finished frame not yet presented, or -1.
int g_readyFrame = -1;

void buildFrame(int scene, int camera, int width, int height, bool buildingAhead);

void buildTaskMain(void *)
{
	for (;;) {
		xSemaphoreTake(g_buildWork, portMAX_DELAY);
		buildFrame(g_buildJob.scene, g_buildJob.camera, g_buildJob.width, g_buildJob.height, true);
		g_renderer.stats.composited = 1;
#if GEA3D_SPLIT_STRIPS
		g_buildEndUs = esp_timer_get_time();
		g_sceneBuilding.store(false, std::memory_order_release);
#endif
		xSemaphoreGive(g_buildDone);
	}
}

bool ensureBuildTask()
{
	if (g_buildTask) return true;
	if (g_buildFailed) return false;
	g_buildFailed = true;
	g_buildWork = xSemaphoreCreateBinary();
	g_buildDone = xSemaphoreCreateBinary();
	if (!g_buildWork || !g_buildDone) return false;
	const BaseType_t core = xPortGetCoreID() == 0 ? 1 : 0;
	const UBaseType_t own = uxTaskPriorityGet(nullptr);
	const UBaseType_t priority = own > 1 ? own - 1 : 1;
	const BaseType_t ok = createWorker(buildTaskMain, "gea3d_build", 8192, priority, &g_buildTask, core);
	if (ok != pdPASS || !g_buildTask) {
		g_buildTask = nullptr;
		return false;
	}
	if (gea_render_worker_block_when_idle) gea_render_worker_block_when_idle(true);
	g_buildFailed = false;
	return true;
}

void waitBuild()
{
	if (!g_buildInFlight) return;
#if GEA3D_SPLIT_STRIPS
	const auto arrivedUs = esp_timer_get_time();
#endif
	xSemaphoreTake(g_buildDone, portMAX_DELAY);
#if GEA3D_SPLIT_STRIPS
	// A narrow lead disappeared in cache contention on the S3. Reserve
	// a quarter of the last build time before lending any strips, and
	// cap the credit so a paused app cannot bankroll a whole scene.
	const auto slack = arrivedUs - g_buildEndUs;
	const auto duration = g_buildEndUs - g_buildStartUs;
	const auto margin = std::max<std::int64_t>(1000, duration / 4);
	g_shareUs = slack > margin ? std::min((slack - margin) / 4, duration / 8) : 0;
#endif
	g_buildInFlight = false;
}

#define GEA3D_SYNC_BUILD() waitBuild()
#else
#define GEA3D_ASYNC_BUILD 0
#define GEA3D_SYNC_BUILD() ((void)0)
#endif

}  // namespace

// ================================================================ buffers

double createBuffer()
{
	GEA3D_SYNC_BUILD();
	return allocate(g_buffers);
}

void deleteBuffer(double buffer)
{
	GEA3D_SYNC_BUILD();
	invalidatePrefixes(-1, static_cast<int>(buffer));
	Buffer *slot = lookup(g_buffers, buffer);
	if (slot) *slot = Buffer();
}

void bufferDataF32Raw(double buffer, const float *data, std::size_t count)
{
	GEA3D_SYNC_BUILD();
	invalidatePrefixes(-1, static_cast<int>(buffer));
	Buffer *slot = lookup(g_buffers, buffer);
	if (!slot) return;
	slot->f32.assign(data, data + count);
	slot->version++;
}

void bufferDataU32Raw(double buffer, const std::uint32_t *data, std::size_t count)
{
	GEA3D_SYNC_BUILD();
	invalidatePrefixes(-1, static_cast<int>(buffer));
	Buffer *slot = lookup(g_buffers, buffer);
	if (!slot) return;
	slot->u32.assign(data, data + count);
	slot->version++;
}

// ================================================================ geometry / material

double createGeometry()
{
	GEA3D_SYNC_BUILD();
	return allocate(g_geometries);
}

void deleteGeometry(double geometry)
{
	GEA3D_SYNC_BUILD();
	invalidatePrefixes(static_cast<int>(geometry), -1);
	Geometry *slot = lookup(g_geometries, geometry);
	if (slot) *slot = Geometry();
}

void geometryBuffers(double geometry, double position, double index, double color, double normal)
{
	GEA3D_SYNC_BUILD();
	invalidatePrefixes(static_cast<int>(geometry), -1);
	Geometry *slot = lookup(g_geometries, geometry);
	if (!slot) return;
	slot->position = static_cast<int>(position);
	slot->index = static_cast<int>(index);
	slot->color = static_cast<int>(color);
	slot->normal = static_cast<int>(normal);
	slot->radius = -1.0f;
}

double createMaterial()
{
	GEA3D_SYNC_BUILD();
	return allocate(g_materials);
}

void deleteMaterial(double material)
{
	GEA3D_SYNC_BUILD();
	Material *slot = lookup(g_materials, material);
	if (slot) *slot = Material();
}

void materialSet(double material, double shade, double r, double g, double b, double opacity, double side, double flags, double size)
{
	GEA3D_SYNC_BUILD();
	Material *slot = lookup(g_materials, material);
	if (!slot) return;
	slot->shade = static_cast<int>(shade);
	const double rgb[3] = {r, g, b};
	for (int k = 0; k < 3; k++) slot->color[k] = clampFloat(static_cast<float>(rgb[k] * 255.0), 0.0f, 255.0f);
	slot->opacity = static_cast<float>(opacity);
	slot->side = static_cast<int>(side);
	slot->flags = static_cast<int>(flags);
	slot->size = static_cast<float>(size);
}

// ================================================================ nodes

double createNode(double kind)
{
	GEA3D_SYNC_BUILD();
	const int id = allocate(g_nodes);
	g_nodes[static_cast<std::size_t>(id)].kind = static_cast<int>(kind);
	return id;
}

void deleteNode(double node)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot) return;

	const int id = static_cast<int>(node);
	unlink(id);
	while (slot->firstChild >= 0) unlink(slot->firstChild);
	*slot = Node();
}

void nodeParent(double node, double parent)
{
	GEA3D_SYNC_BUILD();
	if (!lookup(g_nodes, node)) return;

	const int id = static_cast<int>(node);
	const int parentId = static_cast<int>(parent);
	const bool attach = lookup(g_nodes, parent) != nullptr && !isAncestor(id, parentId);
	if (g_nodes[static_cast<std::size_t>(id)].parent == (attach ? parentId : -1)) return;

	unlink(id);
	if (attach) link(id, parentId);
}

void nodeTransform(double node, double px, double py, double pz, double qx, double qy, double qz, double qw, double sx, double sy, double sz)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot) return;
	const float position[3] = {static_cast<float>(px), static_cast<float>(py), static_cast<float>(pz)};
	const float quaternion[4] = {static_cast<float>(qx), static_cast<float>(qy), static_cast<float>(qz), static_cast<float>(qw)};
	const float scale[3] = {static_cast<float>(sx), static_cast<float>(sy), static_cast<float>(sz)};
	// An unchanged transform keeps the cached world matrices.
	const bool same = !slot->useMatrix && std::memcmp(slot->position, position, sizeof(position)) == 0 &&
	                  std::memcmp(slot->quaternion, quaternion, sizeof(quaternion)) == 0 && std::memcmp(slot->scale, scale, sizeof(scale)) == 0;
	if (same) return;

	std::memcpy(slot->position, position, sizeof(position));
	std::memcpy(slot->quaternion, quaternion, sizeof(quaternion));
	std::memcpy(slot->scale, scale, sizeof(scale));
	slot->useMatrix = false;
	slot->localDirty = true;
}

void nodeMatrixRaw(double node, const float *elements, std::size_t count)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot || count < 16) return;
	// An unchanged matrix keeps the cached world matrices.
	if (slot->useMatrix && std::memcmp(slot->local, elements, sizeof(slot->local)) == 0) return;

	std::memcpy(slot->local, elements, sizeof(slot->local));
	slot->useMatrix = true;
	slot->localDirty = true;
}

void nodeFlags(double node, double visible, double frustumCulled, double renderOrder)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot) return;
	slot->visible = visible != 0;
	slot->frustumCulled = frustumCulled != 0;
	slot->renderOrder = static_cast<int>(renderOrder);
}

void nodeGeometry(double node, double geometry, double material)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot) return;
	slot->geometry = static_cast<int>(geometry);
	slot->material = static_cast<int>(material);
}

void nodeInstances(double node, double matrices, double colors, double count)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot) return;
	slot->instanced = true;
	slot->instanceMatrices = static_cast<int>(matrices);
	slot->instanceColors = static_cast<int>(colors);
	slot->instanceCount = std::max(0, static_cast<int>(count));
}

void nodeLight(double node, double kind, double r, double g, double b, double intensity, double groundR, double groundG, double groundB, double distance, double decay)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot) return;
	slot->lightKind = static_cast<int>(kind);
	slot->lightColor[0] = static_cast<float>(r);
	slot->lightColor[1] = static_cast<float>(g);
	slot->lightColor[2] = static_cast<float>(b);
	slot->intensity = static_cast<float>(intensity);
	slot->groundColor[0] = static_cast<float>(groundR);
	slot->groundColor[1] = static_cast<float>(groundG);
	slot->groundColor[2] = static_cast<float>(groundB);
	slot->distance = static_cast<float>(distance);
	slot->decay = static_cast<float>(decay);
}

void nodeLightTarget(double node, double x, double y, double z)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot) return;
	slot->target[0] = static_cast<float>(x);
	slot->target[1] = static_cast<float>(y);
	slot->target[2] = static_cast<float>(z);
}

void cameraProjectionRaw(double node, const float *elements, std::size_t count, double near, double far)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot || count < 16) return;
	std::memcpy(slot->projection, elements, sizeof(slot->projection));
	slot->near = static_cast<float>(near);
	slot->far = static_cast<float>(far);
}

static std::uint32_t g_backgroundImageSerial = 0;

void sceneEnvironment(double scene, double background, double top, double bottom, double fog, double fogColor, double fogNear, double fogFar, double fogDensity)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, scene);
	if (!slot) return;

	Environment &env = slot->environment;
	const int mode = std::clamp(static_cast<int>(background), 0, 3);
	env.background.mode = static_cast<std::uint8_t>(mode);
	hexToRgb(top, env.background.top);
	if (mode == raster::kBackgroundGradient) hexToRgb(bottom, env.background.bottom);
	else std::memcpy(env.background.bottom, env.background.top, sizeof(env.background.top));
	env.background.image.reset();
	if (mode == raster::kBackgroundImage) {
		// `bottom` names a buffer of RGB565 pixel pairs (the left pixel in the
		// low half), converted once to the target's pixel format.
		const Buffer *buffer = bufferAt(static_cast<int>(bottom));
		if (buffer && !buffer->u32.empty()) {
			auto image = std::make_shared<std::vector<Pixel>>(buffer->u32.size() * 2);
			Pixel *out = image->data();
			const auto convert = [](std::uint32_t rgb565) {
				const int r = static_cast<int>((rgb565 >> 11) & 31), g = static_cast<int>((rgb565 >> 5) & 63), b = static_cast<int>(rgb565 & 31);
				return raster::detail::packColor((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2));
			};
			for (const std::uint32_t pair : buffer->u32) {
				*out++ = convert(pair & 0xFFFFu);
				*out++ = convert(pair >> 16);
			}
			env.background.image = std::move(image);
			env.background.imageSerial = ++g_backgroundImageSerial;
		} else {
			env.background.mode = raster::kBackgroundFlat;
		}
	}
	env.fog = static_cast<int>(fog);
	std::uint8_t rgb[3];
	hexToRgb(fogColor, rgb);
	for (int k = 0; k < 3; k++) env.fogColor[k] = rgb[k];
	env.fogNear = static_cast<float>(fogNear);
	env.fogFar = static_cast<float>(fogFar);
	env.fogDensity = static_cast<float>(fogDensity);
}

// ================================================================ frame

void renderOptions(double depthBuffer, double capacity)
{
	GEA3D_SYNC_BUILD();
	g_renderer.depthBuffer = depthBuffer != 0;
	if (capacity >= 64) g_renderer.capacity = static_cast<int>(capacity);
}

void renderTarget(double surface)
{
	GEA3D_SYNC_BUILD();
	g_renderer.surface = static_cast<int>(surface);
}

double createSurface(double width, double height)
{
	GEA3D_SYNC_BUILD();
	const int w = static_cast<int>(width);
	const int h = static_cast<int>(height);
	if (w <= 0 || h <= 0 || g_surfaces.count >= 8) return -1;

	auto *pixels = new (std::nothrow) Pixel[static_cast<std::size_t>(w) * static_cast<std::size_t>(h)]();
	if (!pixels) return -1;
	const int id = gea::framework::graphics::ImageStore::instance().registerBuffer(pixels, w, h);
	if (id < 0) {
		delete[] pixels;
		return -1;
	}
	const int slot = g_surfaces.count++;
	g_surfaces.ids[slot] = id;
	g_surfaces.pixels[slot] = pixels;
	g_surfaces.width[slot] = w;
	g_surfaces.height[slot] = h;
	return id;
}

namespace {
GEA3D_INLINE std::uint64_t mixHash(std::uint64_t h, std::uint64_t v)
{
	h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
	return h * 0xBF58476D1CE4E5B9ull;
}

// Band hashes of a sorted frame, in emission order, from each primitive's
// content hash (taken at emission, while its record was in cache) and its
// place in the painter's order. A band's painter's order is fixed by its
// primitives' depth buckets, layers and blend flags and their emission
// order (the counting sort is stable), so this hashes what the band shows
// without reading a record again: re-reading ~300 KB of records from PSRAM
// cost ~3 ms a frame on the ESP32-P4.
void hashBands(const raster::Frame &frame, std::vector<std::uint64_t> &out, int bandRows)
{
	const int bands = frame.height > 0 ? (frame.height + bandRows - 1) / bandRows : 0;
	std::uint64_t seed = mixHash(0x84222325CBF29CE4ull, static_cast<std::uint64_t>(frame.width) << 32 | static_cast<std::uint32_t>(frame.height));
	const raster::Background &bg = frame.background;
	seed = mixHash(seed, static_cast<std::uint64_t>(bg.mode) | static_cast<std::uint64_t>(bg.top[0]) << 8 | static_cast<std::uint64_t>(bg.top[1]) << 16 |
	                         static_cast<std::uint64_t>(bg.top[2]) << 24 | static_cast<std::uint64_t>(bg.bottom[0]) << 32 |
	                         static_cast<std::uint64_t>(bg.bottom[1]) << 40 | static_cast<std::uint64_t>(bg.bottom[2]) << 48 |
	                         static_cast<std::uint64_t>(frame.depthBuffer) << 56);
	seed = mixHash(seed, bg.image ? bg.imageSerial : 0u);
	const_cast<raster::Frame &>(frame).bandSeed = seed;
	out.assign(static_cast<std::size_t>(bands), seed);
	const std::int32_t *buckets = g_renderer.keys.data();
	const std::uint32_t *hashes = frame.primHashes.data();
	if (!g_hashPrims) {
		// Every band a primitive touches counts as changed.
		const std::uint64_t changed = mixHash(seed, ++g_hashNonce);
		for (int i = 0; i < frame.count; i++) {
			const std::uint32_t rows = frame.emittedRows[static_cast<std::size_t>(i)];
			const int first = maxInt(static_cast<std::int16_t>(rows & 0xFFFFu), 0);
			const int last = minInt(static_cast<std::int16_t>(rows >> 16), frame.height - 1);
			for (int b = first / bandRows; b <= last / bandRows && first <= last; b++) out[static_cast<std::size_t>(b)] = changed;
		}
		return;
	}
	for (int i = 0; i < frame.count; i++) {
		const std::uint32_t rows = frame.emittedRows[static_cast<std::size_t>(i)];
		const int first = maxInt(static_cast<std::int16_t>(rows & 0xFFFFu), 0);
		const int last = minInt(static_cast<std::int16_t>(rows >> 16), frame.height - 1);
		if (first > last) continue;
		const std::uint32_t place = static_cast<std::uint32_t>(buckets[i]) ^ static_cast<std::uint32_t>(frame.layers[static_cast<std::size_t>(i)]) << 12 ^ static_cast<std::uint32_t>(frame.blended[static_cast<std::size_t>(i)]) << 31;
		const std::uint64_t h = mixHash32(hashes[i], place);
		for (int b = first / bandRows; b <= last / bandRows; b++) out[static_cast<std::size_t>(b)] = mixHash(out[static_cast<std::size_t>(b)], h);
	}
}

// Builds the scene into frames[building] (no present).
void buildFrame(int scene, int camera, int width, int height, [[maybe_unused]] bool buildingAhead)
{
	Node &sceneNode = g_nodes[static_cast<std::size_t>(scene)];
	Node &cameraNode = g_nodes[static_cast<std::size_t>(camera)];
	Renderer &r = g_renderer;
#if GEA3D_CACHE_BACKDROP
	const int previous = prefixes[r.building].count;
#endif
	beginFrameState(width, height);
	r.legacyActive = false;
	raster::Frame &frame = r.frame();
	r.environment = sceneNode.environment;
	frame.background = r.environment.background;

	collect(scene);

	ensureWorld(camera);
	math::invertAffine(r.view.view, cameraNode.world);
	setProjection(cameraNode.projection, cameraNode.near, cameraNode.far);

	for (const int id : r.lightNodes) addLight(g_nodes[static_cast<std::size_t>(id)]);
	auto it = r.drawables.begin();
#if GEA3D_CACHE_BACKDROP
	if (buildingAhead && it != r.drawables.end() && firstMesh(r, g_nodes[*it], previous)) ++it;
#endif
	for (; it != r.drawables.end(); ++it) drawNode(g_nodes[static_cast<std::size_t>(*it)]);

	sortFrame();
	r.stats.primitives = frame.count;
	{
		const int hint = g_stripRowsHint.load(std::memory_order_relaxed);
		g_bandHashRows[r.building] = hint >= 4 && hint <= 32 ? hint : kBandHashRows;
	}
	hashBands(frame, g_bandHash[r.building], g_bandHashRows[r.building]);
	if (g_hashPrims) {
		// Did any drawn band repeat the previous frame's?
		const std::vector<std::uint64_t> &now = g_bandHash[r.building], &before = g_bandHash[r.building ^ 1];
		bool repeated = before.size() != now.size() || g_bandHashRows[0] != g_bandHashRows[1];
		bool drew = false;
		std::vector<std::uint8_t> &touched = r.bandTouched;
		touched.assign(now.size(), 0);
		const int rows = g_bandHashRows[r.building];
		for (int i = 0; i < frame.count && !repeated; i++) {
			const std::uint32_t span = frame.emittedRows[static_cast<std::size_t>(i)];
			const int first = maxInt(static_cast<std::int16_t>(span & 0xFFFFu), 0);
			const int last = minInt(static_cast<std::int16_t>(span >> 16), frame.height - 1);
			for (int b = first / rows; b <= last / rows && first <= last; b++) touched[static_cast<std::size_t>(b)] = 1;
		}
		for (std::size_t b = 0; b < now.size() && !repeated; b++) {
			if (!touched[b]) continue;
			drew = true;
			if (now[b] == before[b]) repeated = true;
		}
		if (drew && !repeated) {
			g_hashPrims = false;
			g_hashSkipLeft = kHashProbeFrames;
		}
	} else if (--g_hashSkipLeft <= 0) {
		g_hashPrims = true;
	}
	g_frameSerial[r.building]++;
#if GEA3D_ASYNC_PRESENT
	raster::prepareStrips(frame, g_stripRowsHint.load(std::memory_order_relaxed));
	frame.stripCoverage = true;
	prebuildStripLists(frame, r.building, buildingAhead);
#endif
}
}  // namespace

double drawScene(double scene, double camera, double width, double height)
{
	GEA3D_SYNC_BUILD();
	if (!lookup(g_nodes, scene) || !lookup(g_nodes, camera)) return 0;
	const int sceneId = static_cast<int>(scene);
	const int cameraId = static_cast<int>(camera);
	const int w = static_cast<int>(width);
	const int h = static_cast<int>(height);
	Renderer &r = g_renderer;

#if GEA3D_ASYNC_BUILD
	if (r.surface < 0 && gea::framework::display::Underlay::composited() && ensureBuildTask()) {
		if (g_readyFrame < 0) {
			// First frame (or after a synchronous one): nothing built ahead.
			waitForPresent();
			buildFrame(sceneId, cameraId, w, h, false);
			g_readyFrame = r.building;
		}
		raster::Frame &shown = r.frames[g_readyFrame];
		if (shown.width != w || shown.height != h || !presentUnderlay(shown, &g_bandHash[g_readyFrame])) {
			g_readyFrame = -1;
		} else {
			const int count = shown.count;
			g_shownStats = r.stats;
			g_shownStats.composited = 1;
			r.building = g_readyFrame ^ 1;
			g_buildJob = BuildJob{sceneId, cameraId, w, h};
			g_buildInFlight = true;
			g_readyFrame = r.building;
#if GEA3D_SPLIT_STRIPS
			g_buildStartUs = esp_timer_get_time();
			g_sceneBuilding.store(true, std::memory_order_release);
#endif
			xSemaphoreGive(g_buildWork);
			return count;
		}
	} else {
		g_readyFrame = -1;
	}
#endif

	buildFrame(sceneId, cameraId, w, h, false);
	const int count = r.frame().count;
	return present(&g_bandHash[r.building]) ? count : -1;
}

double stat(double which)
{
	// The shown frame's counts: no wait for the build running ahead.
#if GEA3D_ASYNC_BUILD
	const Stats &s = g_buildInFlight ? g_shownStats : g_renderer.stats;
#else
	const Stats &s = g_renderer.stats;
#endif
	switch (static_cast<int>(which)) {
	case 0: return s.submitted;
	case 1: return s.nearRejected;
	case 2: return s.culled;
	case 3: return s.clipDropped;
	case 4: return s.dropped;
	case 5: return s.meshesDrawn;
	case 6: return s.meshesCulled;
	case 7: return s.primitives;
	case 8: return s.composited;
	default: return 0;
	}
}

// ================================================================ raycast

double raycast(double node, double ox, double oy, double oz, double dx, double dy, double dz, double near, double far)
{
	GEA3D_SYNC_BUILD();
	Node *slot = lookup(g_nodes, node);
	if (!slot || slot->kind != kNodeMesh) return 0;
	Geometry *geometry = lookup(g_geometries, slot->geometry);
	Material *material = lookup(g_materials, slot->material);
	const Buffer *positions = geometry ? bufferAt(geometry->position) : nullptr;
	if (!positions || !material) return 0;

	float direction[3] = {static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)};
	if (!math::normalize3(direction)) return 0;
	ensureWorld(static_cast<int>(node));

	const Buffer *indexBuffer = bufferAt(geometry->index);
	const std::uint32_t *indices = indexBuffer && !indexBuffer->u32.empty() ? indexBuffer->u32.data() : nullptr;
	const std::size_t vertexCount = positions->f32.size() / 3;
	const std::size_t triangles = (indices ? indexBuffer->u32.size() : vertexCount) / 3;
	const float *p = positions->f32.data();
	const Buffer *instances = slot->instanced ? bufferAt(slot->instanceMatrices) : nullptr;
	const int instanceCount = slot->instanced ? (instances ? std::min(slot->instanceCount, static_cast<int>(instances->f32.size() / 16)) : 0) : 1;

	float best = static_cast<float>(far);
	bool hit = false;
	for (int instance = 0; instance < instanceCount; instance++) {
		float world[16];
		if (instances) math::multiplyAffine(world, slot->world, &instances->f32[static_cast<std::size_t>(instance) * 16]);
		else std::memcpy(world, slot->world, sizeof(world));
		float inverse[16];
		if (!math::invertAffine(inverse, world)) continue;

		float o[3], d[3];
		math::transformPoint(inverse, static_cast<float>(ox), static_cast<float>(oy), static_cast<float>(oz), o);
		math::transformDirection(inverse, direction[0], direction[1], direction[2], d);

		for (std::size_t t = 0; t < triangles; t++) {
			std::uint32_t id[3];
			for (int k = 0; k < 3; k++) id[k] = indices ? indices[t * 3 + k] : static_cast<std::uint32_t>(t * 3 + k);
			if (id[0] >= vertexCount || id[1] >= vertexCount || id[2] >= vertexCount) continue;

			const float *a = &p[id[0] * 3], *b = &p[id[1] * 3], *c = &p[id[2] * 3];
			const float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
			const float e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
			const float h[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
			const float det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
			if (det > -1e-9f && det < 1e-9f) continue;
			if ((material->side == 0 && det < 0.0f) || (material->side == 1 && det > 0.0f)) continue;

			const float inv = 1.0f / det;
			const float s[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]};
			const float u = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) * inv;
			if (u < 0.0f || u > 1.0f) continue;
			const float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
			const float v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
			if (v < 0.0f || u + v > 1.0f) continue;
			const float t0 = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
			if (t0 < static_cast<float>(near) || t0 >= best) continue;

			best = t0;
			hit = true;
			g_rayHit.distance = t0;
			g_rayHit.point[0] = static_cast<float>(ox) + direction[0] * t0;
			g_rayHit.point[1] = static_cast<float>(oy) + direction[1] * t0;
			g_rayHit.point[2] = static_cast<float>(oz) + direction[2] * t0;
			g_rayHit.face = static_cast<int>(t);
			g_rayHit.instance = instances ? instance : -1;
		}
	}
	return hit ? 1 : 0;
}

double rayResult(double which)
{
	GEA3D_SYNC_BUILD();
	switch (static_cast<int>(which)) {
	case 0: return g_rayHit.distance;
	case 1: return g_rayHit.point[0];
	case 2: return g_rayHit.point[1];
	case 3: return g_rayHit.point[2];
	case 4: return g_rayHit.face;
	case 5: return g_rayHit.instance;
	default: return 0;
	}
}

// ================================================================ immediate API

void beginFrameRaw(const float *projection, std::size_t count, double near, double bgColor, double viewportW, double viewportH)
{
	GEA3D_SYNC_BUILD();
	Renderer &r = g_renderer;
	beginFrameState(static_cast<int>(viewportW), static_cast<int>(viewportH));
	r.legacyActive = true;
	r.environment = Environment();
	setBackground(r.frame().background, bgColor);
	math::identity(r.view.view);
	float matrix[16];
	for (int i = 0; i < 16; i++) matrix[i] = i < static_cast<int>(count) ? projection[i] : 0.0f;
	setProjection(matrix, static_cast<float>(near), 1e30f);
}

void ambientLight(double r, double g, double b)
{
	GEA3D_SYNC_BUILD();
	Lights &lights = g_renderer.lights;
	lights.ambient[0] += static_cast<float>(r);
	lights.ambient[1] += static_cast<float>(g);
	lights.ambient[2] += static_cast<float>(b);
}

void directionalLight(double x, double y, double z, double r, double g, double b)
{
	GEA3D_SYNC_BUILD();
	Lights &lights = g_renderer.lights;
	float direction[3] = {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
	if (lights.directionalCount >= kMaxLights || !math::normalize3(direction)) return;
	const int i = lights.directionalCount++;
	std::memcpy(lights.direction[i], direction, sizeof(direction));
	lights.directionalColor[i][0] = static_cast<float>(r);
	lights.directionalColor[i][1] = static_cast<float>(g);
	lights.directionalColor[i][2] = static_cast<float>(b);
}

void drawElementsRaw(double positionBuffer,
                     double indexBuffer,
                     double colorBuffer,
                     double triangleCount,
                     const float *modelView,
                     std::size_t modelViewCount,
                     double shadeMode,
                     double baseR,
                     double baseG,
                     double baseB,
                     double doubleSide)
{
	GEA3D_SYNC_BUILD();
	if (!g_renderer.legacyActive || modelViewCount < 16) return;
	const Buffer *positions = bufferAt(static_cast<int>(positionBuffer));
	if (!positions) return;

	Surface surface;
	surface.shade = static_cast<int>(shadeMode);
	surface.color[0] = static_cast<float>(baseR);
	surface.color[1] = static_cast<float>(baseG);
	surface.color[2] = static_cast<float>(baseB);
	surface.side = doubleSide != 0 ? 2 : 0;
	surface.vertexColors = colorBuffer >= 0;
	surface.fog = false;

	Geometry geometry;
	geometry.position = static_cast<int>(positionBuffer);
	geometry.index = static_cast<int>(indexBuffer);
	geometry.color = static_cast<int>(colorBuffer);

	const std::size_t vertexCount = positions->f32.size() / 3;
	const Buffer *indices = bufferAt(geometry.index);
	const std::size_t available = indices ? indices->u32.size() : vertexCount;
	const std::size_t indexCount = std::min(available, static_cast<std::size_t>(std::max(0.0, triangleCount)) * 3);
	const Buffer *colors = bufferAt(geometry.color);
	const float white[3] = {1, 1, 1};
	transformVertices(modelView, positions->f32.data(), vertexCount, colors && colors->f32.size() >= vertexCount * 3 ? colors->f32.data() : nullptr, nullptr, surface, white, false, !shadesPerFace(surface, false), false);
	emitTriangles(surface, indices ? vertexCount : std::min(vertexCount, indexCount), indices && !indices->u32.empty() ? indices->u32.data() : nullptr, indexCount, false);
}

double endFrame()
{
	GEA3D_SYNC_BUILD();
	if (!g_renderer.legacyActive) return 0;
	g_renderer.legacyActive = false;
	sortFrame();
	const int count = g_renderer.frame().count;
	return present() ? count : -1;
}

}  // namespace gea::host::gea3d
