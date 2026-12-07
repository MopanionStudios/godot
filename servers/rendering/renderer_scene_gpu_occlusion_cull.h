/**************************************************************************/
/*  renderer_scene_gpu_occlusion_cull.h                                   */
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

#pragma once

#include "core/templates/hash_map.h"
#include "servers/rendering/renderer_scene_occlusion_cull.h"
#include "servers/rendering/renderer_scene_render.h"

// GPU occlusion culling: uses the depth buffer of previous frames as occluders, so that no occluders need to be baked.
//
// After the opaque pass, the renderer reduces the depth buffer to a small grid that keeps the nearest and farthest
// depth of each cell, and reads it back asynchronously. Before culling, the most recent grid is reprojected to the
// current camera into a hierarchical depth buffer, which is then tested like the one built from baked occluders.
//
// The reprojection is conservative: cells are joined into quads only when their depths are continuous or consistent
// with a plane, or when the camera didn't move enough to reveal what is behind the silhouettes between them, and
// empty areas never hide anything. Parts of the scene that were not visible
// in the previous frames therefore can't be culled. Occluders that moved since the depth was rendered (a few frames
// ago, because the read back is asynchronous) can hide objects for those frames.
class RendererSceneGPUOcclusionCull {
	static RendererSceneGPUOcclusionCull *singleton;

public:
	class GPUHZBuffer : public RendererSceneOcclusionCull::HZBuffer {
		struct ProjectedCell {
			bool valid = false;
			// Points along the center of the cell, in the view space of the current camera: origin + view depth * direction.
			Vector3 origin;
			Vector3 direction;
			// Depth range of the cell when rendered.
			float nearest_depth = 0.0f;
			float farthest_depth = 0.0f;
			// Depth parameter that varies linearly on planes in screen space (inverse depth, or depth when orthogonal):
			// its value at the center of the cell, and the range it spans.
			float center = 0.0f;
			float spread = 0.0f;
			// Center of the cell at its center depth, projected to the current camera, in cells of the buffer from the bottom left.
			Vector2 position;
		};
		LocalVector<ProjectedCell> projected_cells;
		// Farthest distance of the surfaces of each quad between four cells, negative when the quad can't be used.
		LocalVector<float> quad_distances;

		struct ReprojectData {
			const RendererSceneRender::GPUOcclusionDepth *depth = nullptr;
			Projection inv_gpu_projection;
			Transform3D to_view; // From the view space of the depth to the view space of the camera.
			Projection cam_projection;
			bool cam_orthogonal = false;
			real_t z_near = 0.0;
			Size2i size;
			float parallax_tolerance_squared = 0.0f;
			int band_rows = 1;

			// Projects a point in view space to the buffer, in cells from the bottom left.
			Vector2 project(const Vector3 &p_view) const;
		};

		void _project_cells(uint32_t p_row, const ReprojectData *p_data);
		void _prepare_quads(uint32_t p_row, const ReprojectData *p_data);
		void _rasterize_band(uint32_t p_band, const ReprojectData *p_data);
		static bool _is_planar(const ProjectedCell &p_c00, const ProjectedCell &p_c10, const ProjectedCell &p_c01, const ProjectedCell &p_c11);
		void _rasterize_triangle(const Vector2 &p_a, const Vector2 &p_b, const Vector2 &p_c, float p_distance, int p_min_row, int p_max_row);

	public:
		bool has_occluders = false;

		void clear_occluders();
		// Fills the buffer with the depth read back from the GPU, reprojected to the camera.
		void reproject(const RendererSceneRender::GPUOcclusionDepth &p_depth, const Transform3D &p_cam_transform, const Projection &p_cam_projection, bool p_cam_orthogonal);
	};

private:
	HashMap<RID, GPUHZBuffer> buffers;

public:
	static RendererSceneGPUOcclusionCull *get_singleton() { return singleton; }

	// Relative depth difference up to which neighboring cells are considered to belong to the same surface.
	static constexpr float CONTINUITY_TOLERANCE = 0.1f;
	// Neighboring cells with larger depth differences are still considered to belong to the same surface when their
	// depths are consistent with a plane (such as the ground, or walls seen at a grazing angle), up to this tolerance.
	static constexpr float PLANE_TOLERANCE = 0.5f;
	// Elsewhere, neighboring cells are still joined if the nearer surface moved relative to the farther one in the view
	// by less than this fraction of the height of the view since the depth was rendered (not at all when the camera
	// only rotated). This is how much of what was hidden behind the nearer surface can come into view a few frames
	// late, if anything was: about 5 pixels at 1080p.
	static constexpr float PARALLAX_TOLERANCE = 0.005f;
	// Most rows of the buffer (and of the grid the depth is reduced to): 128×72 cells at 16:9.
	static constexpr int MAX_ROWS = 72;
	// Buffers with fewer cells are reprojected on the rendering thread only.
	static constexpr int MIN_CELLS_FOR_THREADS = 4096;
	// Depth read back more than this many frames ago is not used anymore.
	static constexpr uint64_t MAX_DEPTH_AGE = 8;

	static Size2i get_buffer_size_for_viewport(const Size2i &p_viewport_size);

	void add_buffer(RID p_buffer);
	void remove_buffer(RID p_buffer);
	void buffer_set_viewport_size(RID p_buffer, const Size2i &p_viewport_size);
	GPUHZBuffer *buffer_get_ptr(RID p_buffer);
	RID buffer_get_debug_texture(RID p_buffer);

	// Updates the buffer for the camera from the depth read back from the GPU (if any), and combines it with the
	// buffer of baked occluders (if any).
	void buffer_update(RID p_buffer, const RendererSceneRender::GPUOcclusionDepth *p_depth, uint64_t p_frame, const Transform3D &p_cam_transform, const Projection &p_cam_projection, bool p_cam_orthogonal, const RendererSceneOcclusionCull::HZBuffer *p_baked_occluders);

	RendererSceneGPUOcclusionCull();
	~RendererSceneGPUOcclusionCull();
};
