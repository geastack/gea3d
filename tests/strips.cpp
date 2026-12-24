// SPDX-License-Identifier: GPL-3.0-only
// Differential check for the staged opaque renderer.
#include "gea3d_raster.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace gea::host::gea3d::raster;

// Two triangles cover every pixel. The farther copy must not even need
// setup. Moving the near pair exposes a strip on the next frame.
static void checkOpaqueQuad()
{
	Frame f;
	f.width = 80;
	f.height = 48;
	f.count = 4;
	f.background.mode = kBackgroundFlat;
	f.primStore.resize(4);
	f.prims = f.primStore.data();
	f.depths.resize(4);
	f.order = {0, 1, 2, 3};
	for (int i = 0; i < 4; ++i) {
		auto &p = f.prims[i];
		p.flags = kSmooth;
		p.x[1] = p.x[2] = 80 * 16;
		p.y[2] = 48 * 16;
		if (i & 1) {
			p.x[1] = 0;
			p.y[1] = 48 * 16;
		}
		p.r[0] = 255;
		p.b[1] = i < 2 ? 128 : 255;
		prepareTriangle(p, f.depths[i]);
	}
	Scratch scratch;
	auto render = [&](bool optimized) {
		f.stripCoverage = optimized;
		prepareStrips(f, optimized ? 8 : 0);
		std::vector<Pixel> out(80 * 48, 77);
		for (int y = 0; y < 48; y += 8)
			Rasterizer(f, scratch, out.data(), 80, 0, y, 79, y + 7, Occlusion::kPainter).runPainter({f.order.data(), 4, 4});
		return out;
	};
	const auto first = render(false);
	assert(first == render(true));
#if !(GEA_PIXEL_FORMAT_IS_8888 || GEA_PIXEL_FORMAT_IS_GRAY)
	assert(scratch.setups.size() == 2);
#endif
	for (int i = 0; i < 2; ++i) {
		for (auto &x : f.prims[i].x) x += 16 * 9;
		prepareTriangle(f.prims[i], f.depths[i]);
	}
	const auto second = render(false);
	assert(second != first && second == render(true));
}

// Coverage walks a line pixel by pixel. A single opaque line must match
// the painter's grouped runs, including the pixels outside each clip.
static void checkLineRuns()
{
	Frame f;
	f.width = 800;
	f.height = 24;
	f.count = f.opaqueCount = 1;
	f.order = {0};
	std::uint32_t bounds = 23u << 16;
	f.rows = &bounds;
	Prim line{};
	f.prims = &line;
	line.type = kLine;
	line.alpha = 255;
	line.color = detail::packColor(17, 100, 242);
	Scratch scalar, grouped;
	std::mt19937 rng(3417);
	std::vector<Pixel> expected(f.width * f.height), actual(expected);
	for (int trial = 0; trial < 1200; ++trial) {
		const int from = trial % 2, to = 1 - from;
		line.flags = trial % 7 ? kSmooth : 0;
		line.width = 1 + trial % 3;
		line.x[from] = int(rng() % 1600) - 800;
		line.x[to] = trial % 4 ? 12800 + int(rng() % 800) - 400 : line.x[from] + int(rng() % 400);
		line.y[from] = int(rng() % 480) - 48;
		line.y[to] = trial % 5 ? int(rng() % 480) - 48 : line.y[from];
		line.r[from] = 255;
		line.r[to] = 0;
		line.g[from] = rng();
		line.g[to] = rng();
		line.b[from] = 0;
		line.b[to] = 255;
		const int x0 = trial % 3 ? 0 : 13, x1 = 799 - x0;
		const int y0 = trial % 6, y1 = 23 - y0;
		std::fill(expected.begin(), expected.end(), 73);
		actual = expected;
		Rasterizer(f, scalar, expected.data(), f.width, x0, y0, x1, y1).run();
		Rasterizer(f, grouped, actual.data(), f.width, x0, y0, x1, y1, Occlusion::kPainter)
		    .runPainter({f.order.data(), 1, 1});
		assert(expected == actual);
	}
	std::puts("1200 line comparisons OK");
}

int main()
{
	checkLineRuns();
	checkOpaqueQuad();
	std::mt19937 rng(173);
	Scratch scratch;
	for (int trial = 0; trial < 240; ++trial) {
		Frame f;
		f.width = trial % 2 ? 80 : 137;
		f.height = 47;
		f.background.mode = trial % 3 ? kBackgroundGradient : kBackgroundNone;
		f.background.bottom[1] = 217;
		f.count = 30;
		f.primStore.resize(f.count);
		f.prims = f.primStore.data();
		f.depths.resize(f.count);
		f.layers.resize(f.count);
		f.sortKeys.resize(f.count);
		f.depthBuffer = trial % 17 == 0;
		const int opaque = trial % 13 ? f.count : f.count - 2;
		for (int i = 0; i < f.count; ++i) {
			f.order.push_back(i);
			auto &p = f.prims[i];
			p.type = i % 7 ? kTriangle : kLine;
			p.width = 1 + rng() % 3;
			p.alpha = i < opaque ? 255 : 127;
			p.flags = (i % 3 ? kSmooth : 0) | (i < opaque ? 0 : kBlend);
			p.color = static_cast<Pixel>(rng());
			for (int j = 0; j < 3; ++j) {
				p.x[j] = int(rng() % ((f.width + 20) * 16)) - 160;
				p.y[j] = int(rng() % ((f.height + 16) * 16)) - 128;
				p.r[j] = rng(); p.g[j] = rng(); p.b[j] = rng();
				f.depths[i].d[j] = 0.5f;
			}
			prepareTriangle(p, f.depths[i]);
		}
		BandList band{f.order.data(), f.count, opaque};
		const int rows = 2 + trial % 17, inset = trial % 5;
		auto render = [&]() {
			std::vector<Pixel> out(f.width * f.height, 45);
			for (int y = 0; y < f.height; y += rows)
				Rasterizer(f, scratch, out.data(), f.width, inset, y, f.width - 1 - inset,
				           std::min(y + rows, f.height) - 1, Occlusion::kPainter).runPainter(band);
			return out;
		};
		const auto reference = render();
		for (int mode = 1; mode <= 3; ++mode) {
			prepareStrips(f, mode & 1 ? rows : 0);
			f.stripCoverage = mode & 2;
			const auto result = render();
			if (reference != result) {
				for (int j = 0; j < int(result.size()); ++j) if (reference[j] != result[j]) {
					std::printf("trial %d mode %d at %d,%d\n", trial, mode, j % f.width, j / f.width);
					return 1;
				}
			}
		}
	}
	std::puts("720 strip comparisons OK");
}
