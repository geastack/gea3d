// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "gea3d_raster.h"
#include <algorithm>
#include <cstddef>
#include <new>

namespace gea::host::gea3d::raster {

// Produced on the build core, immutable while the other core presents the
// frame. The opaque list is nearest first, so its shared tail paints first.
// Compare projected input in draw order. Prepared edges derive from the
// corners. Depth keys can change without changing the order or the pixels.
struct BackdropPlan {
	static constexpr int kMinItems = 4;
	std::uint64_t generation = 0, previous = 0;
	std::vector<int> shared;

	static bool eligible(const Frame &f)
	{
		return !f.depthBuffer && (f.background.mode == kBackgroundFlat || f.background.mode == kBackgroundGradient);
	}

	// Scoped to one pair of frames. A primitive crossing several strips
	// only needs one PSRAM comparison when the emission indices agree.
	struct Matches {
		std::uint32_t bits[32]{};
		bool equal(const Frame &f, int i, const Frame &prior, int j)
		{
			if (i != j || static_cast<unsigned>(i) >= 1024)
				return !std::memcmp(&f.prims[i], &prior.prims[j], offsetof(Prim, edgeX));
			auto &word = bits[i >> 5];
			const std::uint32_t bit = 1u << (i & 31);
			if (word & bit) return true;
			if (std::memcmp(&f.prims[i], &prior.prims[j], offsetof(Prim, edgeX))) return false;
			word |= bit;
			return true;
		}
	};

	static int common(const Frame &f, BandList a, const Frame &prior, BandList b, Matches &matches)
	{
		if (a.count < kMinItems || b.count < kMinItems || a.count != a.opaque || b.count != b.opaque ||
		    !eligible(f) || !eligible(prior) ||
		    f.width != prior.width || f.height != prior.height ||
		    f.background.mode != prior.background.mode ||
		    std::memcmp(f.background.top, prior.background.top, 3) ||
		    std::memcmp(f.background.bottom, prior.background.bottom, 3)) return 0;
		const int count = std::min(a.count, b.count);
		int n = 0;
		for (; n < count; ++n) {
			if (!matches.equal(f, a.items[a.count - 1 - n], prior, b.items[b.count - 1 - n])) break;
		}
		return n;
	}
};

// Only the presentation task owns the encoded bands. A skipped paint breaks
// the chain of adjacent-frame comparisons, even if the band index is unchanged.
template<class Storage>
class BackdropCache {
	struct alignas(4) Run { std::uint16_t size; Pixel color; };
	struct Band {
		std::uint64_t generation = 0;
		Run *runs = nullptr;
		int count = 0, repeats = 0, capacity = 0;
		bool valid = false;
	};
	Band *bands_ = nullptr;
	int width_ = 0, height_ = 0, rows_ = 0, count_ = 0;
	std::uint64_t populationFrame_ = 0;
	int populated_ = 0;
	std::size_t used_ = 0;

	template<class T> T *reserve(int count)
	{
		if (count <= 0 || static_cast<std::size_t>(count) > (Storage::limit - used_) / sizeof(T)) return nullptr;
		const std::size_t bytes = sizeof(T) * count;
		void *mem = Storage::allocate(bytes);
		if (!mem) return nullptr;
		used_ += bytes;
		return new (mem) T[count];
	}

	bool prepare(const Frame &f, int rows)
	{
		if (width_ != f.width || height_ != f.height || rows_ != rows) {
			clear();
			width_ = f.width;
			height_ = f.height;
			rows_ = rows;
			count_ = 1 + (height_ - 1) / rows;
			bands_ = reserve<Band>(count_);
		}
		return bands_ != nullptr;
	}

	// RGB565 scenery often has long horizontal runs. Reject noisy bands
	// instead of encoding more data than the original pixels.
	static int encode(const Pixel *src, int pixels, Run *out, int capacity)
	{
		int n = 0;
		for (int i = 0; i < pixels;) {
			const int first = i;
			const Pixel color = src[i++];
			while (i < pixels && src[i] == color && i - first < 65535) ++i;
			if (n == capacity) return 0;
			if (out) out[n] = {static_cast<std::uint16_t>(i - first), color};
			++n;
		}
		return n;
	}

	bool store(Band &b, const Pixel *src, int pixels)
	{
		if (b.runs && encode(src, pixels, b.runs, b.capacity)) return true;
		const int n = encode(src, pixels, nullptr, pixels * sizeof(Pixel) / sizeof(Run));
		if (!n) return false;
		Storage::release(b.runs);
		used_ -= b.capacity * sizeof(Run);
		b.capacity = 0;
		// Round to a small block to avoid reallocation on tiny camera movements.
		const int capacity = (n + 63) & ~63;
		b.runs = reserve<Run>(capacity);
		if (!b.runs) return false;
		b.capacity = capacity;
		return encode(src, pixels, b.runs, capacity) != 0;
	}

public:
	BackdropCache() = default;
	BackdropCache(const BackdropCache &) = delete;
	BackdropCache &operator=(const BackdropCache &) = delete;
	~BackdropCache() { clear(); }
	void clear()
	{
		if (bands_) {
			for (int i = 0; i < count_; ++i) Storage::release(bands_[i].runs);
			Storage::release(bands_);
		}
		bands_ = nullptr;
		used_ = 0;
		populationFrame_ = 0;
		populated_ = 0;
		width_ = height_ = rows_ = count_ = 0;
	}

	// True means the band is complete, including the uncached foreground.
	bool paint(const Frame &f, BandList list, Scratch &scratch, Pixel *base, int stride,
	           int x0, int y0, int x1, int y1, int rows, const BackdropPlan &plan)
	{
		if (!plan.previous || !BackdropPlan::eligible(f) || list.opaque != list.count ||
		    x0 || x1 != f.width - 1 || stride != f.width || rows <= 0 || y0 % rows ||
		    y1 - y0 + 1 != std::min(rows, f.height - y0)) return false;
		const int index = y0 / rows;
		if (static_cast<std::size_t>(index) >= plan.shared.size()) return false;
		const int same = plan.shared[index];
		// Restoring the entire strip to skip a handful of distant objects
		// loses the benefit of sharing the foreground with the helper.
		if (same < std::max(BackdropPlan::kMinItems, list.count / 2) ||
		    same > list.count || !prepare(f, rows)) return false;
		Band &b = bands_[index];
		if (b.generation != plan.previous || b.count > same || b.count < list.count / 2) {
			b.valid = false;
			b.repeats = 0;
			b.count = same;
		}
		b.generation = plan.generation;
		Pixel *dst = base + static_cast<std::ptrdiff_t>(y0) * stride;
		const int pixels = stride * (y1 - y0 + 1);
		Rasterizer painter(f, scratch, base, stride, x0, y0, x1, y1, Occlusion::kPainter);
		if (b.valid) {
			Pixel *const end = dst + pixels;
			for (const Run *run = b.runs; dst < end; ++run) {
				const Run span = *run;
				if (span.size == 1) *dst = span.color;
				else detail::fillPixels(dst, span.size, span.color);
				dst += span.size;
			}
		} else {
			// Wait for three consecutive matches. Do not retry an allocation
			// or compression failure on every frame of the same view.
			if (b.repeats >= 3) return false;
			if (b.repeats < 2) {
				++b.repeats;
				return false;
			}
			// A camera settling can make every strip eligible at once.
			// Spread compression and PSRAM allocations across frames.
			if (populationFrame_ != plan.generation) {
				populationFrame_ = plan.generation;
				populated_ = 0;
			}
			if (populated_ >= 2) return false;
			++populated_;
			++b.repeats;
			painter.runPainter({list.items + list.count - b.count, b.count, b.count});
			b.valid = store(b, dst, pixels);
		}
		const int remaining = list.count - b.count;
		if (remaining) painter.runPainter({list.items, remaining, remaining}, true);
		return true;
	}
};

}  // namespace gea::host::gea3d::raster
