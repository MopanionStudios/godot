/**************************************************************************/
/*  gpu_occlusion.cpp                                                     */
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

#include "gpu_occlusion.h"

#include "core/object/callable_mp.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

namespace RendererRD {

void GPUOcclusionBuffers::free_data() {
	if (cells_buffer.is_valid()) {
		RD::get_singleton()->free_rid(cells_buffer);
		cells_buffer = RID();
	}
	cells_size = Size2i();
}

GPUOcclusionBuffers::~GPUOcclusionBuffers() {
	free_data();
}

GPUOcclusion::GPUOcclusion() {
	Vector<String> modes;
	modes.push_back("");

	depth_shader.initialize(modes);
	shader_version = depth_shader.version_create();

	pipeline = RD::get_singleton()->compute_pipeline_create(depth_shader.version_get_shader(shader_version, 0));
}

GPUOcclusion::~GPUOcclusion() {
	depth_shader.version_free(shader_version);
}

void GPUOcclusion::_readback_done(const Vector<uint8_t> &p_data, Object *p_buffers, const Transform3D &p_cam_transform, const Projection &p_gpu_projection, bool p_orthogonal, const Vector2i &p_size, uint64_t p_frame) {
	GPUOcclusionBuffers *buffers = Object::cast_to<GPUOcclusionBuffers>(p_buffers);
	ERR_FAIL_NULL(buffers);

	const uint32_t cell_count = p_size.x * p_size.y;
	ERR_FAIL_COND(uint32_t(p_data.size()) != cell_count * 2 * sizeof(float));

	if (buffers->has_depth && buffers->depth.frame > p_frame) {
		return; // A more recent depth was already received.
	}

	RendererSceneRender::GPUOcclusionDepth &depth = buffers->depth;
	depth.size = p_size;
	depth.depths.resize(cell_count * 2);
	memcpy(depth.depths.ptr(), p_data.ptr(), p_data.size());
	depth.cam_transform = p_cam_transform;
	depth.gpu_projection = p_gpu_projection;
	depth.cam_orthogonal = p_orthogonal;
	depth.frame = p_frame;
	buffers->has_depth = true;
}

void GPUOcclusion::process(Ref<RenderSceneBuffersRD> p_render_buffers, const Transform3D &p_cam_transform, const Projection &p_gpu_projection, bool p_orthogonal, uint64_t p_frame) {
	ERR_FAIL_COND(p_render_buffers.is_null());
	if (!p_render_buffers->has_custom_data(RB_SCOPE_GPU_OCCLUSION)) {
		return;
	}

	Ref<GPUOcclusionBuffers> buffers = p_render_buffers->get_custom_data(RB_SCOPE_GPU_OCCLUSION);
	const Size2i size = buffers->requested_size;
	if (size.x <= 0 || size.y <= 0) {
		return;
	}
	buffers->requested_size = Size2i();

	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);

	if (buffers->cells_size != size) {
		buffers->free_data();
		buffers->cells_buffer = RD::get_singleton()->storage_buffer_create(size.x * size.y * 2 * sizeof(float));
		RD::get_singleton()->set_resource_name(buffers->cells_buffer, "GPU occlusion depth cells");
		buffers->cells_size = size;
	}

	const Size2i internal_size = p_render_buffers->get_internal_size();

	PushConstant push_constant;
	MaterialStorage::store_camera(p_gpu_projection.inverse(), push_constant.inv_projection);
	push_constant.source_size[0] = internal_size.width;
	push_constant.source_size[1] = internal_size.height;
	push_constant.dest_size[0] = size.width;
	push_constant.dest_size[1] = size.height;

	RID shader = depth_shader.version_get_shader(shader_version, 0);
	ERR_FAIL_COND(shader.is_null());

	RID sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ sampler, p_render_buffers->get_depth_texture(0) }));
	RD::Uniform u_cells(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, buffers->cells_buffer);
	RID uniform_set = uniform_set_cache->get_cache(shader, 0, u_depth, u_cells);

	RD::get_singleton()->draw_command_begin_label("GPU Occlusion Depth");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set, 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, size.width, size.height, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();

	// The callback holds a reference to the buffers, so it is safe even if the render buffers are freed in the meantime.
	Callable callback = callable_mp_static(&GPUOcclusion::_readback_done).bind(buffers, p_cam_transform, p_gpu_projection, p_orthogonal, Vector2i(size), p_frame);
	RD::get_singleton()->buffer_get_data_async(buffers->cells_buffer, callback);
}

} // namespace RendererRD
