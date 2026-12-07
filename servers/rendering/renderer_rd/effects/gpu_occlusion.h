/**************************************************************************/
/*  gpu_occlusion.h                                                       */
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

#include "servers/rendering/renderer_rd/shaders/effects/gpu_occlusion_depth.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_scene_render.h"

#define RB_SCOPE_GPU_OCCLUSION SNAME("rb_gpu_occlusion")

namespace RendererRD {

// Per render buffers state of GPU occlusion culling: the GPU buffer the depth is reduced to,
// and the last reduced depth that was read back.
class GPUOcclusionBuffers : public RenderBufferCustomDataRD {
	GDCLASS(GPUOcclusionBuffers, RenderBufferCustomDataRD);

public:
	// Size of the grid to reduce the depth of the next render to, zero when not requested.
	Size2i requested_size;

	RID cells_buffer;
	Size2i cells_size;

	RendererSceneRender::GPUOcclusionDepth depth;
	bool has_depth = false;

	virtual void configure(RenderSceneBuffersRD *p_render_buffers) override {}
	virtual void free_data() override;

	~GPUOcclusionBuffers();
};

class GPUOcclusion {
	struct PushConstant {
		float inv_projection[16];
		int32_t source_size[2];
		int32_t dest_size[2];
	};

	GpuOcclusionDepthShaderRD depth_shader;
	RID shader_version;
	RID pipeline;

	static void _readback_done(const Vector<uint8_t> &p_data, Object *p_buffers, const Transform3D &p_cam_transform, const Projection &p_gpu_projection, bool p_orthogonal, const Vector2i &p_size, uint64_t p_frame);

public:
	// Reduces the depth texture of the first view of the render buffers, and reads the result back asynchronously.
	// Does nothing unless a reduction was requested for these buffers.
	void process(Ref<RenderSceneBuffersRD> p_render_buffers, const Transform3D &p_cam_transform, const Projection &p_gpu_projection, bool p_orthogonal, uint64_t p_frame);

	GPUOcclusion();
	~GPUOcclusion();
};

} // namespace RendererRD
