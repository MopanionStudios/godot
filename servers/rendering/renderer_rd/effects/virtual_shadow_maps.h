/**************************************************************************/
/*  virtual_shadow_maps.h                                                 */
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

#include "core/templates/hash_set.h"
#include "core/templates/local_vector.h"
#include "servers/rendering/renderer_rd/shaders/effects/virtual_shadow_maps.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_scene_render.h"

#define RB_SCOPE_VSM SNAME("virtual_shadow_maps")

namespace RendererRD {

class VirtualShadowMaps;

// The virtual shadow map of a directional light as seen from one viewport (render buffers): its light space and
// clipmap levels, which page of the shared pool each page slot uses, and what the GPU asked for.
class VSMState : public RenderBufferCustomDataRD {
	GDCLASS(VSMState, RenderBufferCustomDataRD);

public:
	struct Slot {
		int32_t phys = -1; // Page of the pool for the static layer, -1: none.
		int32_t dyn_phys = -1; // Page of the pool for the dynamic layer, -1: none.
		Vector2i page; // Absolute page coordinates (in its level).
		bool valid = false; // The static layer has content.
		bool dirty = false; // Its content is out of date.
		bool dyn_valid = false; // The dynamic layer has content.
		bool dyn_wanted = false; // Has casters of the dynamic layer this frame.
		uint64_t last_requested = 0; // Frame.
	};

	struct View {
		int level = 0;
		bool dynamic = false;
		Rect2i pages;
		Transform3D transform;
		Projection projection;
		// Height (toward the light, from the anchor) of the near plane, and the depth range.
		float top = 0.0;
		float range = 0.0;
	};

	VirtualShadowMaps *owner = nullptr;

	RID light_instance;
	// Changes with the light space: requests marked in an older one don't apply.
	uint32_t generation = 0;
	bool has_space = false;
	Vector3 light_x;
	Vector3 light_y;
	Vector3 light_up;
	Vector3 anchor;
	Vector3 camera;
	float first_page_size = 0.5; // World size of a page of level 0.
	float level0_radius = 7.2; // Distance from the camera up to which level 0 is used.
	float level_bias = 0.0;
	float max_distance = 100.0;
	int level_count = 0;
	Vector2i level_origin[16];

	LocalVector<Slot> slots;
	// Bounds of animated shadow casters found by the last cull, invalidated at the next setup.
	LocalVector<AABB> dynamic_bounds;
	// Bounds of casters that moved between the layers at the last cull: the static layer is rendered again there.
	LocalVector<AABB> layer_changes;

	// The last requests read back from the GPU (a bit per slot).
	LocalVector<uint32_t> requests;
	uint32_t requests_generation = UINT32_MAX;
	uint64_t requests_frame = 0;
	bool has_requests = false;

	uint64_t last_setup_frame = UINT64_MAX;

	// This frame: the views to render, and statistics.
	LocalVector<View> views;
	uint32_t stats_resident = 0;
	uint32_t stats_rendered = 0;
	uint32_t stats_dynamic = 0;
	uint32_t stats_requested = 0;

	// GPU.
	RID params_buffer;
	RID page_table_buffer;
	RID request_buffer;
	LocalVector<uint32_t> page_table;

	virtual void configure(RenderSceneBuffersRD *p_render_buffers) override {}
	virtual void free_data() override;

	~VSMState();
};

class VirtualShadowMaps {
public:
	static constexpr int PAGE_SIZE = 128;
	static constexpr int PAGES = 32;
	static constexpr int MAX_LEVELS = 16;
	static constexpr uint32_t SLOT_COUNT = MAX_LEVELS * PAGES * PAGES;
	static constexpr uint32_t PAGE_PHYS_MASK = 0xFFFF;
	static constexpr uint32_t PAGE_VALID = 1 << 16;
	static constexpr uint32_t PAGE_RENDER = 1 << 17;

	// Must match VSMParams in virtual_shadow_maps_inc.glsl.
	struct GPUParams {
		float light_x[4];
		float light_y[4];
		float light_up[4];
		float anchor[4];
		float camera[4];
		int32_t level_origin[MAX_LEVELS][4];
		uint32_t pool[4];
	};

private:
	static VirtualShadowMaps *singleton;

	struct MarkPushConstant {
		float inv_view_projection[16];
		int32_t size[2];
		float margin;
		float pad;
	};

	struct CopyPushConstant {
		int32_t page[2]; // First page of the view (absolute coordinates in its level).
		int32_t size[2]; // In texels.
		int32_t level;
		uint32_t layer_offset; // Of the layer's half of the page table.
		float top;
		float range;
	};

	enum {
		MODE_MARK,
		MODE_COPY,
		MODE_MAX
	};

	VirtualShadowMapsShaderRD shader;
	RID shader_version;
	RID pipelines[MODE_MAX];

	// The physical pool shared by all states.
	RID pool;
	int pool_width = 0; // In pages.
	int pool_height = 0;

	// The depth buffer the views are rendered to (one after the other), grown as needed.
	RID depth_texture;
	RID depth_framebuffer;
	Size2i depth_size;
	RID depth_sampler;
	struct Owner {
		VSMState *state = nullptr;
		uint32_t slot = 0;
		bool dynamic = false;
	};
	LocalVector<Owner> owners;
	LocalVector<uint32_t> free_pages;
	// Pages that may be taken from their state when the pool is full, oldest request last (built when needed).
	LocalVector<uint32_t> evictable;
	uint64_t evictable_frame = UINT64_MAX;
	HashSet<VSMState *> states;

	// Bound in place of a state's when there is none.
	RID default_params_buffer;
	RID default_page_table_buffer;

	// Settings.
	float first_level_size = 16.0;
	float level_bias = 0.0;
	int page_budget = 1024;
	float rotation_threshold = 0.5;
	int pool_pages = 2048;

	Ref<VSMState> current;

	void _update_settings();
	void _create_pool(int p_pages);
	// Frees the pages of a slot (both layers), or only its dynamic layer's.
	void _free_page(VSMState *p_state, uint32_t p_slot);
	void _free_dynamic_page(VSMState *p_state, uint32_t p_slot);
	int _alloc_page(VSMState *p_state, uint32_t p_slot, uint64_t p_frame, bool p_dynamic = false);
	void _release_all(VSMState *p_state);
	Vector2 _light_xy(const VSMState *p_state, const Vector3 &p_world) const;
	float _page_world_size(const VSMState *p_state, int p_level) const;
	float _level_radius(const VSMState *p_state, int p_level) const;
	void _request_frustum(VSMState *p_state, const RendererSceneRender::VSMSetup &p_setup, int p_from_level, int p_to_level, LocalVector<uint32_t> &r_want) const;
	void _invalidate(VSMState *p_state, const AABB &p_aabb);
	void _mark_dynamic(VSMState *p_state, const AABB &p_aabb);
	void _ensure_gpu(VSMState *p_state);
	static void _requests_received(const Vector<uint8_t> &p_data, Object *p_state, uint32_t p_generation, uint64_t p_frame);

	friend class VSMState;

public:
	static VirtualShadowMaps *get_singleton() { return singleton; }

	VirtualShadowMaps();
	~VirtualShadowMaps();

	// See RendererSceneRender::vsm_setup().
	int setup(const RendererSceneRender::VSMSetup &p_setup, RendererSceneRender::VSMView *r_views);
	void add_dynamic_bounds(RID p_light_instance, const Ref<RenderSceneBuffers> &p_render_buffers, const AABB *p_bounds, uint32_t p_count, const AABB *p_layer_changes, uint32_t p_layer_change_count);

	// The state set up for the render in progress (null if none), and whether a light uses it.
	Ref<VSMState> get_current() const { return current; }
	// Forgets the state of the previous render (see RendererSceneRender::vsm_begin_render()).
	void begin_render() { current.unref(); }
	bool is_light_virtual(RID p_light_instance) const;
	// Level of a view of the current state (RenderShadowData::pass - VSM_PASS_BASE).
	// The views of the current state (index: RenderShadowData::pass - VSM_PASS_BASE).
	const VSMState::View *get_view(int p_view) const;

	// A framebuffer with a depth buffer at least this big, to render a view to (at the top left).
	RID get_render_framebuffer(const Size2i &p_size);
	// Copies the pages of a view from the depth buffer it was just rendered to (see get_render_framebuffer()).
	void resolve_view(int p_view);
	// Marks the pages the depth buffer needs and reads them back (call after the depth pre-pass).
	void mark(const Ref<RenderSceneBuffersRD> &p_render_buffers, const Transform3D &p_cam_transform, const Projection &p_gpu_projection);

	RID get_pool() const { return pool; }
	RID get_params_buffer() const;
	RID get_page_table_buffer() const;
};

} // namespace RendererRD
