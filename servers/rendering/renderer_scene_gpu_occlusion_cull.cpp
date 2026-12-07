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

#include "core/object/worker_thread_pool.h"

RendererSceneGPUOcclusionCull *RendererSceneGPUOcclusionCull::singleton = nullptr;

// Depth the GPU writes for cells where any pixel has no geometry.
static constexpr float NO_DEPTH_THRESHOLD = 1e29f;
// The distance of each quad is increased by this ratio, to stay conservative despite the limited precision.
static constexpr float DISTANCE_MARGIN = 1.02f;

void RendererSceneGPUOcclusionCull::GPUHZBuffer::clear_occluders() {
	for (uint32_t i = 0; i < data.size(); i++) {
		data[i] = FLT_MAX;
	}
	has_occluders = false;
}

void RendererSceneGPUOcclusionCull::GPUHZBuffer::_rasterize_triangle(const Vector2 &p_a, const Vector2 &p_b, const Vector2 &p_c, float p_distance, int p_min_row, int p_max_row) {
	const float area = (p_b - p_a).cross(p_c - p_a);
	if (Math::abs(area) < 1e-8f) {
		return;
	}

	const Size2i size = sizes[0];
	// Cells are sampled at their centers.
	const int min_x = MAX(0, int(Math::ceil(MIN(p_a.x, MIN(p_b.x, p_c.x)) - 0.5f)));
	const int max_x = MIN(size.x - 1, int(Math::floor(MAX(p_a.x, MAX(p_b.x, p_c.x)) - 0.5f)));
	const int min_y = MAX(p_min_row, int(Math::ceil(MIN(p_a.y, MIN(p_b.y, p_c.y)) - 0.5f)));
	const int max_y = MIN(p_max_row, int(Math::floor(MAX(p_a.y, MAX(p_b.y, p_c.y)) - 0.5f)));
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

bool RendererSceneGPUOcclusionCull::GPUHZBuffer::_is_planar(const ProjectedCell &p_c00, const ProjectedCell &p_c10, const ProjectedCell &p_c01, const ProjectedCell &p_c11) {
	// On a plane, the depth parameter is an affine function of the screen position. Its gradient is estimated from the
	// centers of the cells. Each cell must then span the range the gradient gives, which isn't the case at silhouettes:
	// there, the cells on either side of the edge span little, and the cells across it span much more.
	const float gradient_x = ((p_c10.center - p_c00.center) + (p_c11.center - p_c01.center)) * 0.5f;
	const float gradient_y = ((p_c01.center - p_c00.center) + (p_c11.center - p_c10.center)) * 0.5f;
	const float expected_spread = Math::abs(gradient_x) + Math::abs(gradient_y);
	const float epsilon = 1e-3f * MAX(MAX(p_c00.center, p_c10.center), MAX(p_c01.center, p_c11.center));

	const float twist = Math::abs((p_c00.center + p_c11.center) - (p_c10.center + p_c01.center));
	if (twist > expected_spread * PLANE_TOLERANCE * 0.5f + epsilon) {
		return false;
	}

	// The depth is sampled at pixel centers, so cells span a bit less than the gradient gives.
	const float min_spread = expected_spread * (1.0f - PLANE_TOLERANCE) * 0.8f - epsilon;
	const float max_spread = expected_spread * (1.0f + PLANE_TOLERANCE) + epsilon;
	const ProjectedCell *cells[4] = { &p_c00, &p_c10, &p_c01, &p_c11 };
	for (const ProjectedCell *cell : cells) {
		if (cell->spread < min_spread || cell->spread > max_spread) {
			return false;
		}
	}
	return true;
}

Vector2 RendererSceneGPUOcclusionCull::GPUHZBuffer::ReprojectData::project(const Vector3 &p_view) const {
	const Vector3 projected = cam_projection.xform(p_view);
	return Vector2((projected.x * 0.5f + 0.5f) * size.x, (projected.y * 0.5f + 0.5f) * size.y);
}

void RendererSceneGPUOcclusionCull::GPUHZBuffer::_project_cells(uint32_t p_row, const ReprojectData *p_data) {
	const Size2i source_size = p_data->depth->size;
	const float *depths = p_data->depth->depths.ptr();
	const bool source_orthogonal = p_data->depth->cam_orthogonal;
	const int y = p_row;

	for (int x = 0; x < source_size.x; x++) {
		const int index = y * source_size.x + x;
		ProjectedCell &cell = projected_cells[index];
		cell.valid = false;

		const float nearest = depths[index * 2 + 0];
		const float farthest = depths[index * 2 + 1];
		if (!(farthest < NO_DEPTH_THRESHOLD) || !(nearest > 0.0f) || nearest > farthest) {
			continue;
		}

		// Line through the center of the cell, from the point on the near plane of the camera that rendered the depth
		// (reverse Z: 1 is near), in its view space.
		const Vector2 ndc((x + 0.5f) / source_size.x * 2.0f - 1.0f, (y + 0.5f) / source_size.y * 2.0f - 1.0f);
		const Vector3 on_near = p_data->inv_gpu_projection.xform(Vector3(ndc.x, ndc.y, 1.0f));
		Vector3 origin;
		Vector3 direction;
		if (source_orthogonal) {
			origin = Vector3(on_near.x, on_near.y, 0.0f);
			direction = Vector3(0.0f, 0.0f, -1.0f);
			cell.center = (nearest + farthest) * 0.5f;
			cell.spread = farthest - nearest;
		} else {
			if (on_near.z >= 0.0f) {
				continue;
			}
			direction = on_near / -on_near.z;
			cell.center = (1.0f / nearest + 1.0f / farthest) * 0.5f;
			cell.spread = 1.0f / nearest - 1.0f / farthest;
		}

		cell.origin = p_data->to_view.xform(origin);
		cell.direction = p_data->to_view.basis.xform(direction);
		cell.nearest_depth = nearest;
		cell.farthest_depth = farthest;

		// The center depth is exact on planes, so that the quads between cells lie on the surface.
		const float center_depth = source_orthogonal ? cell.center : 1.0f / cell.center;
		const Vector3 view = cell.origin + cell.direction * center_depth;
		if (-view.z < p_data->z_near) {
			continue; // Behind the camera, or too close to project.
		}
		cell.position = p_data->project(view);
		cell.valid = true;
	}
}

void RendererSceneGPUOcclusionCull::GPUHZBuffer::_prepare_quads(uint32_t p_row, const ReprojectData *p_data) {
	const Size2i source_size = p_data->depth->size;
	const int y = p_row;

	for (int x = 0; x < source_size.x - 1; x++) {
		float &quad_distance = quad_distances[y * (source_size.x - 1) + x];
		quad_distance = -1.0f;

		const ProjectedCell &c00 = projected_cells[y * source_size.x + x];
		const ProjectedCell &c10 = projected_cells[y * source_size.x + x + 1];
		const ProjectedCell &c01 = projected_cells[(y + 1) * source_size.x + x];
		const ProjectedCell &c11 = projected_cells[(y + 1) * source_size.x + x + 1];
		if (!c00.valid || !c10.valid || !c01.valid || !c11.valid) {
			continue;
		}

		const float nearest = MIN(MIN(c00.nearest_depth, c10.nearest_depth), MIN(c01.nearest_depth, c11.nearest_depth));
		const float farthest = MAX(MAX(c00.farthest_depth, c10.farthest_depth), MAX(c01.farthest_depth, c11.farthest_depth));
		const bool same_surface = farthest <= nearest * (1.0f + CONTINUITY_TOLERANCE) || _is_planar(c00, c10, c01, c11);

		// The surfaces are somewhere between the nearest and farthest depth along the lines through the cells, so
		// their distance to the camera is at most the largest distance of the corners of that volume.
		float distance = 0.0f;
		float max_parallax_squared = 0.0f;
		bool in_front = true;
		const ProjectedCell *cells[4] = { &c00, &c10, &c01, &c11 };
		for (const ProjectedCell *cell : cells) {
			const Vector3 near_point = cell->origin + cell->direction * nearest;
			const Vector3 far_point = cell->origin + cell->direction * farthest;
			if (-near_point.z < p_data->z_near || -far_point.z < p_data->z_near) {
				in_front = false;
				break;
			}
			distance = MAX(distance, p_data->cam_orthogonal ? float(MAX(-near_point.z, -far_point.z)) : float(Math::sqrt(MAX(near_point.length_squared(), far_point.length_squared()))));
			if (!same_surface) {
				// How much the nearer surface moved relative to the farther one in the view, which is how much of
				// the farther one (or of what is behind it) can have been revealed next to the nearer one.
				max_parallax_squared = MAX(max_parallax_squared, p_data->project(near_point).distance_squared_to(p_data->project(far_point)));
			}
		}
		if (!in_front || max_parallax_squared > p_data->parallax_tolerance_squared) {
			continue;
		}

		quad_distance = distance * DISTANCE_MARGIN;
	}
}

void RendererSceneGPUOcclusionCull::GPUHZBuffer::_rasterize_band(uint32_t p_band, const ReprojectData *p_data) {
	// Each band of rows of the buffer is written by one task only.
	const Size2i source_size = p_data->depth->size;
	const int min_row = p_band * p_data->band_rows;
	const int max_row = MIN(p_data->size.y - 1, min_row + p_data->band_rows - 1);
	const float band_min = min_row + 0.5f;
	const float band_max = max_row + 0.5f;

	for (int y = 0; y < source_size.y - 1; y++) {
		for (int x = 0; x < source_size.x - 1; x++) {
			const float distance = quad_distances[y * (source_size.x - 1) + x];
			if (distance < 0.0f) {
				continue;
			}
			const Vector2 &p00 = projected_cells[y * source_size.x + x].position;
			const Vector2 &p10 = projected_cells[y * source_size.x + x + 1].position;
			const Vector2 &p01 = projected_cells[(y + 1) * source_size.x + x].position;
			const Vector2 &p11 = projected_cells[(y + 1) * source_size.x + x + 1].position;
			if (MAX(MAX(p00.y, p10.y), MAX(p01.y, p11.y)) < band_min || MIN(MIN(p00.y, p10.y), MIN(p01.y, p11.y)) > band_max) {
				continue;
			}
			_rasterize_triangle(p00, p10, p11, distance, min_row, max_row);
			_rasterize_triangle(p00, p11, p01, distance, min_row, max_row);
		}
	}
}

void RendererSceneGPUOcclusionCull::GPUHZBuffer::reproject(const RendererSceneRender::GPUOcclusionDepth &p_depth, const Transform3D &p_cam_transform, const Projection &p_cam_projection, bool p_cam_orthogonal) {
	clear_occluders();
	if (sizes.is_empty() || p_depth.size.x < 2 || p_depth.size.y < 2) {
		return;
	}

	const Size2i source_size = p_depth.size;
	ERR_FAIL_COND(p_depth.depths.size() != uint32_t(source_size.x * source_size.y * 2));

	ReprojectData data;
	data.depth = &p_depth;
	data.inv_gpu_projection = p_depth.gpu_projection.inverse();
	data.to_view = p_cam_transform.affine_inverse() * p_depth.cam_transform;
	data.cam_projection = p_cam_projection;
	data.cam_orthogonal = p_cam_orthogonal;
	data.z_near = p_cam_projection.get_z_near();
	data.size = sizes[0];
	const float parallax_tolerance = PARALLAX_TOLERANCE * data.size.y;
	data.parallax_tolerance_squared = parallax_tolerance * parallax_tolerance;

	// Project the cells to the current camera, then evaluate the quads between them, one row per task.
	projected_cells.resize(source_size.x * source_size.y);
	quad_distances.resize((source_size.x - 1) * (source_size.y - 1));
	// Small buffers are faster to process on this thread than to hand over to worker threads.
	const bool threaded = source_size.x * source_size.y >= MIN_CELLS_FOR_THREADS;
	auto run = [&](void (GPUHZBuffer::*p_method)(uint32_t, const ReprojectData *), uint32_t p_count, const StringName &p_name) {
		if (threaded) {
			WorkerThreadPool::GroupID group = WorkerThreadPool::get_singleton()->add_template_group_task(this, p_method, (const ReprojectData *)&data, p_count, -1, true, p_name);
			WorkerThreadPool::get_singleton()->wait_for_group_task_completion(group);
		} else {
			for (uint32_t i = 0; i < p_count; i++) {
				(this->*p_method)(i, &data);
			}
		}
	};
	run(&GPUHZBuffer::_project_cells, source_size.y, SNAME("GPUOcclusionCullProjectCells"));
	run(&GPUHZBuffer::_prepare_quads, source_size.y - 1, SNAME("GPUOcclusionCullPrepareQuads"));

	// Rasterize the quads that can be used, with the farthest distance their surfaces can be at. Quads are only used
	// where what the depth hides can't have come into view since it was rendered: either the cells belong to the same
	// surface, or the camera didn't move enough for anything behind the nearer surfaces to be revealed (always the case
	// when it only rotated). Elsewhere, the quads are left empty.
	bool rasterized = false;
	for (const float distance : quad_distances) {
		if (distance >= 0.0f) {
			rasterized = true;
			break;
		}
	}
	if (rasterized) {
		const int band_count = threaded ? CLAMP(WorkerThreadPool::get_singleton()->get_thread_count(), 1, data.size.y) : 1;
		data.band_rows = (data.size.y + band_count - 1) / band_count;
		run(&GPUHZBuffer::_rasterize_band, (data.size.y + data.band_rows - 1) / data.band_rows, SNAME("GPUOcclusionCullRasterize"));
	}

	has_occluders = rasterized;
}

Size2i RendererSceneGPUOcclusionCull::get_buffer_size_for_viewport(const Size2i &p_viewport_size) {
	if (p_viewport_size.x <= 0 || p_viewport_size.y <= 0) {
		return Size2i();
	}
	// About one cell for every 8×8 pixels, up to a limit that keeps the reprojection cheap on the CPU.
	const float aspect = float(p_viewport_size.x) / float(p_viewport_size.y);
	const int height = CLAMP(p_viewport_size.y / 8, MIN(16, p_viewport_size.y), MAX_ROWS);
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

void RendererSceneGPUOcclusionCull::buffer_set_viewport_size(RID p_buffer, const Size2i &p_viewport_size) {
	ERR_FAIL_COND(!buffers.has(p_buffer));
	GPUHZBuffer &buffer = buffers[p_buffer];
	const Size2i size = get_buffer_size_for_viewport(p_viewport_size);
	buffer.resize(size);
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
