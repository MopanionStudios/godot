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
// The reprojection is conservative: cells are joined into quads only when their depths are continuous, so that the
// gaps behind silhouettes stay empty, and empty areas never hide anything. Parts of the scene that were not visible
// in the previous frames therefore can't be culled. Occluders that moved since the depth was rendered (a few frames
// ago, because the read back is asynchronous) can hide objects for those frames.
class RendererSceneGPUOcclusionCull {
	static RendererSceneGPUOcclusionCull *singleton;

public:
	class GPUHZBuffer : public RendererSceneOcclusionCull::HZBuffer {
		struct ProjectedCell {
			Vector2 position; // In cells of the buffer, from the bottom left.
			float distance = 0.0f; // From the camera; negative when the cell can't be used.
			float nearest_depth = 0.0f; // Depths when rendered, for the continuity test.
			float farthest_depth = 0.0f;
		};
		LocalVector<ProjectedCell> projected_cells;

		void _rasterize_triangle(const Vector2 &p_a, const Vector2 &p_b, const Vector2 &p_c, float p_distance);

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
	// Depth read back more than this many frames ago is not used anymore.
	static constexpr uint64_t MAX_DEPTH_AGE = 8;

	static Size2i get_buffer_size_for_viewport(const Size2i &p_viewport_size);

	void add_buffer(RID p_buffer);
	void remove_buffer(RID p_buffer);
	void buffer_set_size(RID p_buffer, const Size2i &p_size);
	GPUHZBuffer *buffer_get_ptr(RID p_buffer);
	RID buffer_get_debug_texture(RID p_buffer);

	// Updates the buffer for the camera from the depth read back from the GPU (if any), and combines it with the
	// buffer of baked occluders (if any).
	void buffer_update(RID p_buffer, const RendererSceneRender::GPUOcclusionDepth *p_depth, uint64_t p_frame, const Transform3D &p_cam_transform, const Projection &p_cam_projection, bool p_cam_orthogonal, const RendererSceneOcclusionCull::HZBuffer *p_baked_occluders);

	RendererSceneGPUOcclusionCull();
	~RendererSceneGPUOcclusionCull();
};
