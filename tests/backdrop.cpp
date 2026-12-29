// SPDX-License-Identifier: GPL-3.0-only
// Build with C++17 and the Gea core include directory on the include path.
#include "gea3d_backdrop.h"
#include <cassert>
#include <cstdlib>
#include <cstdio>

using namespace gea::host::gea3d::raster;

struct Storage {
	static constexpr std::size_t limit = 128 * 1024;
	static inline int live = 0;
	static inline bool fail = false;
	static void *allocate(std::size_t size)
	{
		if (fail) return nullptr;
		auto *p = std::malloc(size);
		if (p) ++live;
		return p;
	}
	static void release(void *p)
	{
		if (p) --live;
		std::free(p);
	}
};

int main()
{
	BackdropCache<Storage> cache;
	Frame f;
	f.width = 80;
	f.height = 23;
	f.background.mode = kBackgroundGradient;
	f.background.bottom[1] = 180;
	Prim prims[10]{};
	std::int32_t order[10]{};
	f.prims = prims;
	f.layers.resize(10);
	f.depths.resize(10);
	f.sortKeys.resize(10);
	for (int i = 0; i < 10; ++i) {
		order[i] = i;
		auto &p = prims[i];
		p.type = kTriangle;
		p.x[0] = (5 * i + 1) * 16;
		p.x[1] = (5 * i + 33) * 16;
		p.x[2] = (5 * i + 13) * 16;
		p.y[1] = 8 * 16;
		p.y[2] = 22 * 16;
		p.color = static_cast<Pixel>(0x2a03 + i * 500);
		PrimDepth d{};
		prepareTriangle(p, d);
	}
	BandList band{order, 10, 10};
	Scratch scratch;
	Frame previous;
	Prim prior[10]{};
	std::int32_t oldOrder[10]{};
	std::uint64_t serial[24]{};
	const auto save = [&]() {
		previous = f;
		std::copy_n(prims, 10, prior);
		std::copy_n(order, 10, oldOrder);
		previous.prims = prior;
	};
	save();
	auto check = [&](int y, int rows) {
		const int last = std::min(y + rows, f.height) - 1;
		std::vector<Pixel> wanted(f.width * f.height, 17), got(wanted);
		Rasterizer(f, scratch, wanted.data(), f.width, 0, y, f.width - 1, last, Occlusion::kPainter).runPainter(band);
		BackdropPlan plan;
		plan.previous = ++serial[y];
		plan.generation = plan.previous + 1;
		plan.shared.resize(1 + y / rows);
		BackdropPlan::Matches matches;
		plan.shared[y / rows] = BackdropPlan::common(f, band, previous, {oldOrder, 10, 10}, matches);
		assert(plan.shared[y / rows] == BackdropPlan::common(f, band, previous, {oldOrder, 10, 10}, matches));
		bool used = cache.paint(f, band, scratch, got.data(), f.width, 0, y, f.width - 1, last, rows, plan);
		if (used) assert(wanted == got);
		return used;
	};
	// Force allocation failure for the table and separately for the runs.
	Storage::fail = true;
	assert(!check(0, 12));
	cache.clear();
	Storage::fail = false;
	assert(!check(0, 12));
	assert(!check(0, 12));
	Storage::fail = true;
	assert(check(0, 12));
	assert(!check(0, 12));
	cache.clear();
	Storage::fail = false;
	int reused = 0;
	for (int i = 0; i < 50; ++i) {
		prims[0].color ^= 0x1234;
		reused += check(0, 12);
		reused += check(12, 12);
		save();
	}
	assert(reused > 60);
	// A stationary sky with an expanding or shrinking set of moving objects.
	for (int i = 0; i < 80; ++i) {
		const int changing = (i / 10) % 8;
		for (int j = 0; j < changing; ++j) prims[j].color ^= 0x1742;
		const bool used = check(0, 12);
		if (changing > 5) assert(!used);
		save();
	}
	for (int i = 0; i < 10; ++i) check(0, 12);
	assert(check(0, 12));
	++serial[0];
	assert(!check(0, 12));
	for (int i = 0; i < 10; ++i) check(0, 12);
	std::swap(order[9], order[8]);
	assert(!check(0, 12));
	save();
	for (int i = 0; i < 10; ++i) check(0, 12);
	f.background.top[0] = 255;
	assert(!check(0, 12));
	save();
	for (int i = 0; i < 10; ++i) check(0, 12);
	f.depthBuffer = true;
	assert(!check(0, 12));
	f.depthBuffer = false;
	band.opaque = 9;
	assert(!check(0, 12));
	band.opaque = 10;
	f.background.mode = kBackgroundNone;
	assert(!check(0, 12));
	f.background.mode = kBackgroundImage;
	assert(!check(0, 12));
	f.background.mode = kBackgroundFlat;
	f.width = 59;
	assert(!check(0, 8));
	save();
	for (int i = 0; i < 10; ++i) check(0, 8);
	cache.clear();
	assert(Storage::live == 0);
	std::fill_n(serial, 24, 0);
	for (int frame = 0; frame < 5; ++frame) {
		int completed = 0;
		for (int y : {0, 8, 16}) completed += check(y, 8);
		assert(completed == (frame < 2 ? 0 : frame == 2 ? 2 : 3));
	}
	cache.clear();
	assert(Storage::live == 0);
	std::puts("backdrop pixels and invalidation OK");
}
