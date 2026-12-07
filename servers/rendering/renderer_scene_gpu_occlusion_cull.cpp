/**************************************************************************/
/*  renderer_scene_gpu_occlusion_cull.cpp                                 */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#include "renderer_scene_gpu_occlusion_cull.h"

RendererSceneGPUOcclusionCull *RendererSceneGPUOcclusionCull::singleton = nullptr;

// Depth the GPU writes for cells where any pixel has no geometry.
static constexpr float NO_DEPTH_THRESHOLD = 1e29f;
// The distance of each quad is increased by this ratio, on top of its depth range, to stay conservative.
static constexpr float DISTANCE_MARGIN = 1.02f;

void RendererSceneGPUOcclusionCull::GPUHZBuffer::clear_occluders() {
	for (uint32_t i = 0; i < data.size(); i++) {
		data[i] = FLT_MAX;
	}
	has_occluders = false;
}

void RendererSceneGPUOcclusionCull::GPUHZBuffer::_rasterize_triangle(const Vector2 &p_a, const Vector2 &p_b, const Vector2 &p_c, float p_distance) {
	const float area = (p_b - p_a).cross(p_c - p_a);
	if (Math::abs(area) < 1e-8f) {
		return;
	}

	const Size2i size = sizes[0];
	// Cells are sampled at their centers.
	const int min_x = MAX(0, int(Math::ceil(MIN(p_a.x, MIN(p_b.x, p_c.x)) - 0.5f)));
	const int max_x = MIN(size.x - 1, int(Math::floor(MAX(p_a.x, MAX(p_b.x, p_c.x)) - 0.5f)));
	const int min_y = MAX(0, int(Math::ceil(MIN(p_a.y, MIN(p_b.y, p_c.y)) - 0.5f)));
	const int max_y = MIN(size.y - 1, int(Math::floor(MAX(p_a.y, MAX(p_b.y, p_c.y)) - 0.5f)));
	if (min_x > max_x || min_y > max_y) {
		return;
	}

	// Edge functions with the sign of the area, so that inside is positive. Cells exactly on an edge are included,
	// with a small tolerance, so that adjacent quads leave no cracks.
	const float sign = area > 0.0f ? 1.0f : -1.0f;
	const float tolerance = -1e-3f * Math::abs(area);
	float *mip = mips[0];

	for (int y = min_y; y <= max_y; y++) {
		for (int x = min_x; x <= max_x; x++) {
			const Vector2 p(x + 0.5f, y + 0.5f);
			const float w0 = sign * (p_b - p_a).cross(p - p_a);
			const float w1 = sign * (p_c - p_b).cross(p - p_b);
			const float w2 = sign * (p_a - p_c).cross(p - p_c);
			if (w0 >= tolerance && w1 >= tolerance && w2 >= tolerance) {
				float &depth = mip[y * size.x + x];
				depth = MIN(depth, p_distance);
			}
		}
	}
}

void RendererSceneGPUOcclusionCull::GPUHZBuffer::reproject(const RendererSceneRender::GPUOcclusionDepth &p_depth, const Transform3D &p_cam_transform, const Projection &p_cam_projection, bool p_cam_orthogonal) {
	clear_occluders();
	if (sizes.is_empty() || p_depth.size.x < 2 || p_depth.size.y < 2) {
		return;
	}

	const Size2i source_size = p_depth.size;
	const Size2i size = sizes[0];
	ERR_FAIL_COND(p_depth.depths.size() != uint32_t(source_size.x * source_size.y * 2));

	// Project the center of every cell, at the farthest depth of its pixels, to the current camera.
	projected_cells.resize(source_size.x * source_size.y);
	const Projection inv_gpu_projection = p_depth.gpu_projection.inverse();
	const Transform3D to_view = p_cam_transform.affine_inverse() * p_depth.cam_transform;
	const real_t z_near = p_cam_projection.get_z_near();
	const float *depths = p_depth.depths.ptr();

	for (int y = 0; y < source_size.y; y++) {
		for (int x = 0; x < source_size.x; x++) {
			const int index = y * source_size.x + x;
			ProjectedCell &cell = projected_cells[index];
			cell.distance = -1.0f;

			const float nearest = depths[index * 2 + 0];
			const float farthest = depths[index * 2 + 1];
			if (!(farthest < NO_DEPTH_THRESHOLD) || !(nearest > 0.0f)) {
				continue;
			}

			// Point of the cell center on the near plane of the camera that rendered the depth (reverse Z: 1 is near).
			const Vector2 ndc((x + 0.5f) / source_size.x * 2.0f - 1.0f, (y + 0.5f) / source_size.y * 2.0f - 1.0f);
			const Vector3 on_near = inv_gpu_projection.xform(Vector3(ndc.x, ndc.y, 1.0f));
			Vector3 point;
			if (p_depth.cam_orthogonal) {
				point = Vector3(on_near.x, on_near.y, -farthest);
			} else {
				if (on_near.z >= 0.0f) {
					continue;
				}
				point = on_near * (farthest / -on_near.z);
			}

			const Vector3 view = to_view.xform(point);
			if (-view.z < z_near) {
				continue; // Behind the camera, or too close to project.
			}

			const Vector3 projected = p_cam_projection.xform(view);
			cell.position = Vector2((projected.x * 0.5f + 0.5f) * size.x, (projected.y * 0.5f + 0.5f) * size.y);
			cell.distance = p_cam_orthogonal ? -view.z : view.length();
			cell.nearest_depth = nearest;
			cell.farthest_depth = farthest;
		}
	}

	// Join neighboring cells into quads where their depths are continuous, and rasterize them with their farthest
	// distance. Depth discontinuities (silhouettes) are left empty, as what is behind them is unknown.
	bool rasterized = false;
	for (int y = 0; y < source_size.y - 1; y++) {
		for (int x = 0; x < source_size.x - 1; x++) {
			const ProjectedCell &c00 = projected_cells[y * source_size.x + x];
			const ProjectedCell &c10 = projected_cells[y * source_size.x + x + 1];
			const ProjectedCell &c01 = projected_cells[(y + 1) * source_size.x + x];
			const ProjectedCell &c11 = projected_cells[(y + 1) * source_size.x + x + 1];
			if (c00.distance < 0.0f || c10.distance < 0.0f || c01.distance < 0.0f || c11.distance < 0.0f) {
				continue;
			}

			const float nearest = MIN(MIN(c00.nearest_depth, c10.nearest_depth), MIN(c01.nearest_depth, c11.nearest_depth));
			const float farthest = MAX(MAX(c00.farthest_depth, c10.farthest_depth), MAX(c01.farthest_depth, c11.farthest_depth));
			if (farthest > nearest * (1.0f + CONTINUITY_TOLERANCE)) {
				continue;
			}

			const float distance = MAX(MAX(c00.distance, c10.distance), MAX(c01.distance, c11.distance)) * DISTANCE_MARGIN * (farthest / nearest);
			_rasterize_triangle(c00.position, c10.position, c11.position, distance);
			_rasterize_triangle(c00.position, c11.position, c01.position, distance);
			rasterized = true;
		}
	}

	has_occluders = rasterized;
}

Size2i RendererSceneGPUOcclusionCull::get_buffer_size_for_viewport(const Size2i &p_viewport_size) {
	if (p_viewport_size.x <= 0 || p_viewport_size.y <= 0) {
		return Size2i();
	}
	// About one cell for every 8×8 pixels, with at most 160 rows (enough for 1080p).
	const float aspect = float(p_viewport_size.x) / float(p_viewport_size.y);
	const int height = CLAMP(p_viewport_size.y / 8, MIN(16, p_viewport_size.y), 160);
	const int width = CLAMP(int(Math::round(height * aspect)), 1, 4096);
	return Size2i(width, height);
}

void RendererSceneGPUOcclusionCull::add_buffer(RID p_buffer) {
	ERR_FAIL_COND(buffers.has(p_buffer));
	buffers[p_buffer] = GPUHZBuffer();
}

void RendererSceneGPUOcclusionCull::remove_buffer(RID p_buffer) {
	ERR_FAIL_COND(!buffers.has(p_buffer));
	buffers.erase(p_buffer);
}

void RendererSceneGPUOcclusionCull::buffer_set_size(RID p_buffer, const Size2i &p_size) {
	ERR_FAIL_COND(!buffers.has(p_buffer));
	GPUHZBuffer &buffer = buffers[p_buffer];
	buffer.resize(p_size);
	buffer.has_occluders = false;
}

RendererSceneGPUOcclusionCull::GPUHZBuffer *RendererSceneGPUOcclusionCull::buffer_get_ptr(RID p_buffer) {
	return buffers.getptr(p_buffer);
}

RID RendererSceneGPUOcclusionCull::buffer_get_debug_texture(RID p_buffer) {
	ERR_FAIL_COND_V(!buffers.has(p_buffer), RID());
	return buffers[p_buffer].get_debug_texture();
}

void RendererSceneGPUOcclusionCull::buffer_update(RID p_buffer, const RendererSceneRender::GPUOcclusionDepth *p_depth, uint64_t p_frame, const Transform3D &p_cam_transform, const Projection &p_cam_projection, bool p_cam_orthogonal, const RendererSceneOcclusionCull::HZBuffer *p_baked_occluders) {
	GPUHZBuffer *buffer = buffers.getptr(p_buffer);
	if (buffer == nullptr || buffer->is_empty()) {
		return;
	}

	if (p_depth != nullptr && p_frame <= p_depth->frame + MAX_DEPTH_AGE) {
		buffer->reproject(*p_depth, p_cam_transform, p_cam_projection, p_cam_orthogonal);
	} else {
		buffer->clear_occluders();
	}

	if (p_baked_occluders != nullptr && !p_baked_occluders->is_empty()) {
		buffer->combine_occluders(*p_baked_occluders);
		buffer->has_occluders = true;
	}

	buffer->set_debug_texture_range(p_cam_projection.get_z_far());
	buffer->update_mips();
}

RendererSceneGPUOcclusionCull::RendererSceneGPUOcclusionCull() {
	singleton = this;
}

RendererSceneGPUOcclusionCull::~RendererSceneGPUOcclusionCull() {
	singleton = nullptr;
}
