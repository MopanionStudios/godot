/**************************************************************************/
/*  virtual_shadow_maps.cpp                                               */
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

#include "virtual_shadow_maps.h"

#include "core/config/project_settings.h"
#include "core/object/callable_mp.h"
#include "core/templates/sort_array.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/renderer_compositor.h"
#include "servers/rendering/rendering_server_globals.h"

namespace RendererRD {

VirtualShadowMaps *VirtualShadowMaps::singleton = nullptr;

/* VSMState */

void VSMState::free_data() {
	if (owner) {
		owner->_release_all(this);
	}
	RID *rids[] = { &params_buffer, &page_table_buffer, &request_buffer };
	for (RID *rid : rids) {
		if (rid->is_valid()) {
			RD::get_singleton()->free_rid(*rid);
			*rid = RID();
		}
	}
	has_space = false;
	has_requests = false;
	requests_generation = UINT32_MAX;
}

VSMState::~VSMState() {
	free_data();
	if (owner) {
		owner->states.erase(this);
	}
}

/* VirtualShadowMaps */

VirtualShadowMaps::VirtualShadowMaps() {
	singleton = this;

	Vector<String> modes;
	modes.push_back("\n#define MODE_MARK\n");
	modes.push_back("\n#define MODE_COPY\n");
	shader.initialize(modes);
	shader_version = shader.version_create();
	for (int i = 0; i < MODE_MAX; i++) {
		pipelines[i] = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, i));
	}

	GPUParams params = {};
	params.pool[0] = 1;
	default_params_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(GPUParams), Span<uint8_t>((const uint8_t *)&params, sizeof(GPUParams)));
	RD::get_singleton()->set_resource_name(default_params_buffer, "VSM default parameters");
	Vector<uint8_t> zeros;
	zeros.resize_initialized(SLOT_COUNT * 2 * sizeof(uint32_t));
	default_page_table_buffer = RD::get_singleton()->storage_buffer_create(zeros.size(), zeros);
	RD::get_singleton()->set_resource_name(default_page_table_buffer, "VSM default page table");

	// A pool of one page until a light uses virtual shadow maps.
	_create_pool(1);
}

VirtualShadowMaps::~VirtualShadowMaps() {
	for (VSMState *state : states) {
		state->owner = nullptr;
	}
	if (pool.is_valid()) {
		RD::get_singleton()->free_rid(pool);
	}
	if (depth_texture.is_valid()) {
		RD::get_singleton()->free_rid(depth_texture); // Frees its framebuffer.
	}
	if (depth_sampler.is_valid()) {
		RD::get_singleton()->free_rid(depth_sampler);
	}
	RD::get_singleton()->free_rid(default_params_buffer);
	RD::get_singleton()->free_rid(default_page_table_buffer);
	shader.version_free(shader_version);
	singleton = nullptr;
}

void VirtualShadowMaps::_update_settings() {
	first_level_size = MAX(1.0f, (float)GLOBAL_GET_CACHED(float, "rendering/lights_and_shadows/virtual_shadow_maps/first_level_size"));
	level_bias = CLAMP((float)GLOBAL_GET_CACHED(float, "rendering/lights_and_shadows/virtual_shadow_maps/level_bias"), -4.0f, 4.0f);
	page_budget = MAX(16, (int)GLOBAL_GET_CACHED(int, "rendering/lights_and_shadows/virtual_shadow_maps/max_pages_per_frame"));
	rotation_threshold = MAX(0.0f, (float)GLOBAL_GET_CACHED(float, "rendering/lights_and_shadows/virtual_shadow_maps/light_rotation_threshold"));
	pool_pages = CLAMP((int)GLOBAL_GET_CACHED(int, "rendering/lights_and_shadows/virtual_shadow_maps/page_pool_size"), 64, 16384);
}

void VirtualShadowMaps::_create_pool(int p_pages) {
	for (VSMState *state : states) {
		_release_all(state);
	}
	if (pool.is_valid()) {
		RD::get_singleton()->free_rid(pool);
	}
	// As square as possible, at most 128 pages (16384 texels) wide.
	pool_width = 1;
	while (pool_width * pool_width < p_pages && pool_width < 128) {
		pool_width *= 2;
	}
	pool_height = (p_pages + pool_width - 1) / pool_width;

	RD::TextureFormat tf;
	tf.format = RD::DATA_FORMAT_R32_UINT;
	tf.width = pool_width * PAGE_SIZE;
	tf.height = pool_height * PAGE_SIZE;
	tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_STORAGE_ATOMIC_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	pool = RD::get_singleton()->texture_create(tf, RD::TextureView());
	RD::get_singleton()->set_resource_name(pool, "VSM page pool");
	RD::get_singleton()->texture_clear(pool, Color(0, 0, 0, 0), 0, 1, 0, 1);

	const int count = pool_width * pool_height;
	owners.resize(count);
	free_pages.clear();
	for (int i = count - 1; i >= 0; i--) {
		owners[i] = Owner();
		free_pages.push_back(i);
	}
	evictable.clear();
	evictable_frame = UINT64_MAX;
}

void VirtualShadowMaps::_free_page(VSMState *p_state, uint32_t p_slot) {
	_free_dynamic_page(p_state, p_slot);
	VSMState::Slot &slot = p_state->slots[p_slot];
	if (slot.phys >= 0) {
		owners[slot.phys] = Owner();
		free_pages.push_back(slot.phys);
	}
	slot.phys = -1;
	slot.valid = false;
	slot.dirty = false;
}

void VirtualShadowMaps::_free_dynamic_page(VSMState *p_state, uint32_t p_slot) {
	VSMState::Slot &slot = p_state->slots[p_slot];
	if (slot.dyn_phys >= 0) {
		owners[slot.dyn_phys] = Owner();
		free_pages.push_back(slot.dyn_phys);
	}
	slot.dyn_phys = -1;
	slot.dyn_valid = false;
}

int VirtualShadowMaps::_alloc_page(VSMState *p_state, uint32_t p_slot, uint64_t p_frame, bool p_dynamic) {
	if (free_pages.is_empty()) {
		// Take the page asked for the longest time ago, from any state, if nobody asked for it lately.
		if (evictable_frame != p_frame) {
			evictable_frame = p_frame;
			evictable.clear();
			for (uint32_t i = 0; i < owners.size(); i++) {
				if (owners[i].state) {
					evictable.push_back(i);
				}
			}
			struct Newer {
				const LocalVector<Owner> *owners;
				bool operator()(uint32_t a, uint32_t b) const {
					const Owner &oa = (*owners)[a];
					const Owner &ob = (*owners)[b];
					return oa.state->slots[oa.slot].last_requested > ob.state->slots[ob.slot].last_requested;
				}
			};
			SortArray<uint32_t, Newer> sorter;
			sorter.compare.owners = &owners;
			sorter.sort(evictable.ptr(), evictable.size());
		}
		while (!evictable.is_empty()) {
			const uint32_t page = evictable[evictable.size() - 1];
			evictable.resize(evictable.size() - 1);
			Owner o = owners[page];
			if (o.state == nullptr) {
				continue;
			}
			if (o.state->slots[o.slot].last_requested + 2 >= p_frame) {
				// Everything left was asked for lately.
				evictable.clear();
				break;
			}
			if (o.dynamic) {
				_free_dynamic_page(o.state, o.slot);
			} else {
				_free_page(o.state, o.slot);
			}
			break;
		}
		if (free_pages.is_empty()) {
			return -1;
		}
	}
	const uint32_t page = free_pages[free_pages.size() - 1];
	free_pages.resize(free_pages.size() - 1);
	owners[page].state = p_state;
	owners[page].slot = p_slot;
	owners[page].dynamic = p_dynamic;
	return int(page);
}

void VirtualShadowMaps::_release_all(VSMState *p_state) {
	for (uint32_t i = 0; i < p_state->slots.size(); i++) {
		if (p_state->slots[i].phys >= 0 || p_state->slots[i].dyn_phys >= 0) {
			_free_page(p_state, i);
		}
	}
}

Vector2 VirtualShadowMaps::_light_xy(const VSMState *p_state, const Vector3 &p_world) const {
	const Vector3 rel = p_world - p_state->anchor;
	return Vector2(rel.dot(p_state->light_x), rel.dot(p_state->light_y));
}

float VirtualShadowMaps::_page_world_size(const VSMState *p_state, int p_level) const {
	return p_state->first_page_size * float(1 << p_level);
}

float VirtualShadowMaps::_level_radius(const VSMState *p_state, int p_level) const {
	// The level of a distance d is ceil(log2(d / level0_radius) + level_bias).
	return p_state->level0_radius * Math::pow(2.0f, float(p_level) - p_state->level_bias);
}

void VirtualShadowMaps::_request_frustum(VSMState *p_state, const RendererSceneRender::VSMSetup &p_setup, int p_from_level, int p_to_level, LocalVector<uint32_t> &r_want) const {
	const Projection &cam = p_setup.cam_projection;
	const float z_near = cam.get_z_near();
	for (int level = MAX(p_from_level, 0); level <= p_to_level && level < p_state->level_count; level++) {
		const float from = level == 0 ? z_near : MAX(z_near, _level_radius(p_state, level - 1) * 0.5f);
		const float to = MIN(_level_radius(p_state, level), p_state->max_distance);
		if (from >= to) {
			continue;
		}
		Projection slice;
		if (p_setup.cam_orthogonal) {
			Vector2 he = cam.get_viewport_half_extents();
			slice.set_orthogonal(he.y * 2.0, cam.get_aspect(), from, to, false);
		} else {
			slice.set_perspective(cam.get_fov(), cam.get_aspect(), from, to, true);
		}
		Vector3 corners[8];
		if (!slice.get_endpoints(p_setup.cam_transform, corners)) {
			continue;
		}
		Vector2 lo = _light_xy(p_state, corners[0]);
		Vector2 hi = lo;
		for (int i = 1; i < 8; i++) {
			const Vector2 p = _light_xy(p_state, corners[i]);
			lo = lo.min(p);
			hi = hi.max(p);
		}
		const float s = _page_world_size(p_state, level);
		const Vector2i origin = p_state->level_origin[level];
		const Vector2i a = (Vector2i(Math::floor(lo.x / s), Math::floor(lo.y / s)) - Vector2i(1, 1)).max(origin);
		const Vector2i b = (Vector2i(Math::floor(hi.x / s), Math::floor(hi.y / s)) + Vector2i(1, 1)).min(origin + Vector2i(PAGES - 1, PAGES - 1));
		for (int y = a.y; y <= b.y; y++) {
			for (int x = a.x; x <= b.x; x++) {
				const uint32_t slot = (level * PAGES + (y & (PAGES - 1))) * PAGES + (x & (PAGES - 1));
				r_want[slot >> 5] |= 1u << (slot & 31);
			}
		}
	}
}

void VirtualShadowMaps::_invalidate(VSMState *p_state, const AABB &p_aabb) {
	// A caster's shadow falls inside its own outline as seen from the light.
	Vector2 lo = _light_xy(p_state, p_aabb.get_endpoint(0));
	Vector2 hi = lo;
	for (int i = 1; i < 8; i++) {
		const Vector2 p = _light_xy(p_state, p_aabb.get_endpoint(i));
		lo = lo.min(p);
		hi = hi.max(p);
	}
	for (int level = 0; level < p_state->level_count; level++) {
		const float s = _page_world_size(p_state, level);
		const float texel = s / PAGE_SIZE;
		const Vector2i origin = p_state->level_origin[level];
		const Vector2i a = Vector2i(Math::floor((lo.x - texel) / s), Math::floor((lo.y - texel) / s)).max(origin);
		const Vector2i b = Vector2i(Math::floor((hi.x + texel) / s), Math::floor((hi.y + texel) / s)).min(origin + Vector2i(PAGES - 1, PAGES - 1));
		for (int y = a.y; y <= b.y; y++) {
			for (int x = a.x; x <= b.x; x++) {
				VSMState::Slot &slot = p_state->slots[(level * PAGES + (y & (PAGES - 1))) * PAGES + (x & (PAGES - 1))];
				if (slot.phys >= 0) {
					slot.dirty = true;
				}
			}
		}
	}
}

void VirtualShadowMaps::_mark_dynamic(VSMState *p_state, const AABB &p_aabb) {
	// The pages a caster of the dynamic layer covers (with some room, as it was culled a frame ago), on the levels
	// its distance uses and where its shadow reaches. Its shadow on coarser levels and on levels other distances use
	// isn't visible: none there.
	const AABB aabb = p_aabb.grow(p_aabb.size.length() * 0.05f);
	Vector2 lo = _light_xy(p_state, aabb.get_endpoint(0));
	Vector2 hi = lo;
	for (int i = 1; i < 8; i++) {
		const Vector2 p = _light_xy(p_state, aabb.get_endpoint(i));
		lo = lo.min(p);
		hi = hi.max(p);
	}
	const Vector3 cam = p_state->camera;
	const float near = cam.distance_to(cam.clamp(aabb.position, aabb.position + aabb.size));
	float far = 0.0;
	for (int i = 0; i < 8; i++) {
		far = MAX(far, cam.distance_to(aabb.get_endpoint(i)));
	}
	far += aabb.size.length() * 2.0f;
	const float l2 = Math::log(2.0f);
	const int from_level = MAX(0, int(Math::ceil(Math::log(MAX(near, 1e-4f) / p_state->level0_radius) / l2 + p_state->level_bias)));
	const int to_level = MIN(p_state->level_count - 1, MAX(0, int(Math::ceil(Math::log(MAX(far, 1e-4f) / p_state->level0_radius) / l2 + p_state->level_bias))));
	for (int level = from_level; level <= to_level; level++) {
		const float s = _page_world_size(p_state, level);
		const float texel = s / PAGE_SIZE;
		const Vector2i origin = p_state->level_origin[level];
		const Vector2i a = Vector2i(Math::floor((lo.x - texel) / s), Math::floor((lo.y - texel) / s)).max(origin);
		const Vector2i b = Vector2i(Math::floor((hi.x + texel) / s), Math::floor((hi.y + texel) / s)).min(origin + Vector2i(PAGES - 1, PAGES - 1));
		for (int y = a.y; y <= b.y; y++) {
			for (int x = a.x; x <= b.x; x++) {
				VSMState::Slot &slot = p_state->slots[(level * PAGES + (y & (PAGES - 1))) * PAGES + (x & (PAGES - 1))];
				if (slot.phys >= 0) {
					slot.dyn_wanted = true;
				}
			}
		}
	}
}

void VirtualShadowMaps::_ensure_gpu(VSMState *p_state) {
	if (p_state->params_buffer.is_null()) {
		p_state->params_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(GPUParams));
		RD::get_singleton()->set_resource_name(p_state->params_buffer, "VSM parameters");
	}
	if (p_state->page_table_buffer.is_null()) {
		p_state->page_table_buffer = RD::get_singleton()->storage_buffer_create(SLOT_COUNT * 2 * sizeof(uint32_t)); // Static and dynamic layers.
		RD::get_singleton()->set_resource_name(p_state->page_table_buffer, "VSM page table");
	}
	if (p_state->request_buffer.is_null()) {
		p_state->request_buffer = RD::get_singleton()->storage_buffer_create(SLOT_COUNT / 8);
		RD::get_singleton()->set_resource_name(p_state->request_buffer, "VSM page requests");
	}
	if (p_state->slots.size() != SLOT_COUNT) {
		p_state->slots.resize(SLOT_COUNT);
		for (VSMState::Slot &slot : p_state->slots) {
			slot = VSMState::Slot();
		}
	}
}

int VirtualShadowMaps::setup(const RendererSceneRender::VSMSetup &p_setup, RendererSceneRender::VSMView *r_views) {
	current.unref();
	Ref<RenderSceneBuffersRD> rb = p_setup.render_buffers;
	if (rb.is_null() || rb->get_view_count() > 1) {
		return -1; // Reflection probes and XR use cascades.
	}

	_update_settings();
	if (pool_width * pool_height < pool_pages) {
		_create_pool(pool_pages);
	}

	Ref<VSMState> state;
	if (rb->has_custom_data(RB_SCOPE_VSM)) {
		state = rb->get_custom_data(RB_SCOPE_VSM);
	} else {
		state.instantiate();
		state->owner = this;
		states.insert(state.ptr());
		rb->set_custom_data(RB_SCOPE_VSM, state);
	}
	VSMState *s = state.ptr();
	_ensure_gpu(s);

	const uint64_t frame = RSG::rasterizer->get_frame_number();
	if (s->light_instance != p_setup.light_instance) {
		_release_all(s);
		s->light_instance = p_setup.light_instance;
		s->has_space = false;
		s->dynamic_bounds.clear();
	}

	// Light space: rebuilt when the light turned more than the threshold, or the levels changed.
	const Vector3 up = p_setup.light_transform.basis.get_column(Vector3::AXIS_Z).normalized();
	const float first_page = first_level_size / PAGES;
	// Up to which distance level 0 is used: where its texels are about as large as a pixel (from 0.7 to 1.4 pixels in
	// each level), so the resolution follows the view's (level_bias shifts it). Within its window of pages.
	float level0_radius = first_level_size * 0.45f;
	if (!p_setup.cam_orthogonal) {
		const float pixel_scale = 2.0f / MAX(1e-6f, float(Math::abs(p_setup.cam_projection.columns[1][1])) * float(MAX(rb->get_internal_size().y, 1))); // Pixel size at a distance of 1.
		const float texel0 = first_page / PAGE_SIZE;
		level0_radius = CLAMP(Math::SQRT2 * texel0 / pixel_scale, first_level_size * 0.05f, first_level_size * 0.45f);
	}
	const float max_distance = MAX(p_setup.max_distance, 0.01f);
	const int level_count = CLAMP(int(Math::ceil(Math::log(max_distance / level0_radius) / Math::log(2.0f) + level_bias)) + 1, 1, MAX_LEVELS);
	const Vector3 cam_pos = p_setup.cam_transform.origin;

	bool rebuild = !s->has_space || s->first_page_size != first_page || s->level_count != level_count || s->level_bias != level_bias ||
			up.dot(s->light_up) < Math::cos(Math::deg_to_rad(rotation_threshold));
	// After a jump of the camera, the requests read back are for somewhere else.
	const bool jumped = s->has_space && cam_pos.distance_to(s->camera) > level0_radius;
	// The requests in the old light space, to carry over into the new one (the GPU's next ones come a few frames later).
	struct OldSpace {
		Vector3 anchor, x, y, up;
		float first_page = 0.0;
		int level_count = 0;
		Vector2i origin[MAX_LEVELS];
	} old;
	LocalVector<uint32_t> old_requests;
	if (rebuild && s->has_space && s->has_requests && s->requests_generation == s->generation && s->requests.size() == SLOT_COUNT / 32) {
		old.anchor = s->anchor;
		old.x = s->light_x;
		old.y = s->light_y;
		old.up = s->light_up;
		old.first_page = s->first_page_size;
		old.level_count = s->level_count;
		for (int i = 0; i < MAX_LEVELS; i++) {
			old.origin[i] = s->level_origin[i];
		}
		old_requests = s->requests;
	}
	if (rebuild) {
		_release_all(s);
		s->light_up = up;
		const Vector3 ref = Math::abs(up.y) < 0.99f ? Vector3(0, 1, 0) : Vector3(1, 0, 0);
		s->light_x = ref.cross(up).normalized();
		s->light_y = up.cross(s->light_x).normalized();
		s->anchor = cam_pos.snappedf(1.0);
		s->generation++;
		s->has_space = true;
		for (int i = 0; i < MAX_LEVELS; i++) {
			s->level_origin[i] = Vector2i(INT32_MIN / 2, INT32_MIN / 2);
		}
	}
	s->first_page_size = first_page;
	s->level0_radius = level0_radius;
	s->level_bias = level_bias;
	s->max_distance = max_distance;
	s->level_count = level_count;
	s->camera = cam_pos;

	// Each level's window of pages follows the camera; pages that leave it are freed.
	const Vector2 cam_xy = _light_xy(s, cam_pos);
	for (int level = 0; level < MAX_LEVELS; level++) {
		Vector2i origin(INT32_MIN / 2, INT32_MIN / 2);
		if (level < level_count) {
			const float ps = _page_world_size(s, level);
			origin = Vector2i(Math::floor(cam_xy.x / ps), Math::floor(cam_xy.y / ps)) - Vector2i(PAGES / 2, PAGES / 2);
		}
		if (origin == s->level_origin[level]) {
			continue;
		}
		s->level_origin[level] = origin;
		for (uint32_t i = level * PAGES * PAGES; i < uint32_t(level + 1) * PAGES * PAGES; i++) {
			const VSMState::Slot &slot = s->slots[i];
			if (slot.phys >= 0 && (level >= level_count || slot.page.x < origin.x || slot.page.y < origin.y || slot.page.x >= origin.x + PAGES || slot.page.y >= origin.y + PAGES)) {
				_free_page(s, i);
			}
		}
	}

	// The pages wanted: what the GPU found in the depth buffer, and the camera frustum where that isn't known yet
	// (and always on the coarsest level, as a fallback).
	LocalVector<uint32_t> want;
	want.resize(SLOT_COUNT / 32);
	memset(want.ptr(), 0, want.size() * sizeof(uint32_t));
	if (!old_requests.is_empty()) {
		// Each page asked for in the old space, at the camera's height, into the new one (and the pages around it).
		const float old_cam_height = (cam_pos - old.anchor).dot(old.up);
		for (uint32_t index = 0; index < SLOT_COUNT; index++) {
			if (!(old_requests[index >> 5] & (1u << (index & 31)))) {
				continue;
			}
			const int level = index / (PAGES * PAGES);
			if (level >= old.level_count || level >= level_count) {
				continue;
			}
			const int sx = index % PAGES;
			const int sy = (index / PAGES) % PAGES;
			const Vector2i o = old.origin[level];
			const Vector2 page(o.x + ((sx - o.x) & (PAGES - 1)) + 0.5f, o.y + ((sy - o.y) & (PAGES - 1)) + 0.5f);
			const float old_size = old.first_page * float(1 << level);
			const Vector3 world = old.anchor + old.x * (page.x * old_size) + old.y * (page.y * old_size) + old.up * old_cam_height;
			const Vector2 xy = _light_xy(s, world);
			const float ps = _page_world_size(s, level);
			const Vector2i center(Math::floor(xy.x / ps), Math::floor(xy.y / ps));
			const Vector2i origin = s->level_origin[level];
			for (int y = center.y - 1; y <= center.y + 1; y++) {
				for (int x = center.x - 1; x <= center.x + 1; x++) {
					if (x < origin.x || y < origin.y || x >= origin.x + PAGES || y >= origin.y + PAGES) {
						continue;
					}
					const uint32_t slot = (level * PAGES + (y & (PAGES - 1))) * PAGES + (x & (PAGES - 1));
					want[slot >> 5] |= 1u << (slot & 31);
				}
			}
		}
		s->requests = want;
		s->requests_generation = s->generation;
		s->has_requests = true;
	} else if (s->has_requests && s->requests_generation == s->generation && !jumped && s->requests.size() == want.size()) {
		for (uint32_t i = 0; i < want.size(); i++) {
			want[i] = s->requests[i];
		}
	}
	// The coarsest level over the whole frustum, as a fallback where finer pages aren't there yet.
	_request_frustum(s, p_setup, level_count - 1, level_count - 1, want);

	uint32_t requested = 0;
	for (uint32_t w = 0; w < want.size(); w++) {
		const uint32_t bits = want[w];
		if (bits == 0) {
			continue;
		}
		for (uint32_t bit = 0; bit < 32; bit++) {
			if (!(bits & (1u << bit))) {
				continue;
			}
			const uint32_t index = w * 32 + bit;
			const int level = index / (PAGES * PAGES);
			if (level >= level_count) {
				continue;
			}
			const int sx = index % PAGES;
			const int sy = (index / PAGES) % PAGES;
			const Vector2i origin = s->level_origin[level];
			const Vector2i page(origin.x + ((sx - origin.x) & (PAGES - 1)), origin.y + ((sy - origin.y) & (PAGES - 1)));
			VSMState::Slot &slot = s->slots[index];
			slot.last_requested = frame;
			requested++;
			if (slot.phys < 0) {
				slot.phys = _alloc_page(s, index, frame);
				slot.page = page;
				slot.valid = false;
				slot.dirty = true;
			}
		}
	}

	// The static layer is out of date where objects moved, appeared or went away, and where casters moved between
	// the layers.
	for (uint32_t i = 0; i < p_setup.invalidation_count; i++) {
		_invalidate(s, p_setup.invalidations[i]);
	}
	for (const AABB &aabb : s->layer_changes) {
		_invalidate(s, aabb);
	}
	s->layer_changes.clear();

	// The dynamic layer: the pages the casters that move or animate near the camera cover (found by the last cull).
	const uint32_t level_slots = uint32_t(level_count) * PAGES * PAGES;
	for (uint32_t i = 0; i < level_slots; i++) {
		s->slots[i].dyn_wanted = false;
	}
	for (const AABB &aabb : s->dynamic_bounds) {
		_mark_dynamic(s, aabb);
	}
	s->dynamic_bounds.clear();

	// The pages to render this frame. Static layer: wanted lately and out of date; pages without content first,
	// finer levels first, within the budget. Dynamic layer: every page with dynamic casters, every frame.
	LocalVector<uint32_t> render;
	LocalVector<uint32_t> render_dynamic;
	uint32_t resident = 0;
	for (uint32_t i = 0; i < level_slots; i++) {
		VSMState::Slot &slot = s->slots[i];
		const bool recent = slot.last_requested + 2 >= frame;
		if (slot.dyn_phys >= 0 && (!slot.dyn_wanted || !recent || slot.phys < 0)) {
			_free_dynamic_page(s, i);
		}
		if (slot.phys < 0) {
			continue;
		}
		resident++;
		if ((slot.dirty || !slot.valid) && recent) {
			render.push_back(i);
		}
	}
	if (render.size() > uint32_t(page_budget)) {
		struct Priority {
			const LocalVector<VSMState::Slot> *slots;
			bool operator()(uint32_t a, uint32_t b) const {
				const bool va = (*slots)[a].valid;
				const bool vb = (*slots)[b].valid;
				if (va != vb) {
					return !va;
				}
				return a < b; // Finer levels have lower indices.
			}
		};
		SortArray<uint32_t, Priority> sorter;
		sorter.compare.slots = &s->slots;
		sorter.sort(render.ptr(), render.size());
		render.resize(page_budget);
	}
	for (uint32_t i = 0; i < level_slots; i++) {
		VSMState::Slot &slot = s->slots[i];
		if (!slot.dyn_wanted || slot.phys < 0 || slot.last_requested + 2 < frame) {
			continue;
		}
		if (slot.dyn_phys < 0) {
			slot.dyn_phys = _alloc_page(s, i, frame, true);
			if (slot.dyn_phys < 0) {
				WARN_PRINT_ONCE("Virtual shadow maps: the page pool is full, some shadows of moving and animated objects are missing. Increase rendering/lights_and_shadows/virtual_shadow_maps/page_pool_size.");
				continue;
			}
		}
		render_dynamic.push_back(i);
	}

	// One view per level and layer, over the pages rendered in it.
	s->views.clear();
	Rect2i level_rect[2][MAX_LEVELS];
	bool level_used[2][MAX_LEVELS] = {};
	for (int layer = 0; layer < 2; layer++) {
		for (uint32_t index : (layer ? render_dynamic : render)) {
			VSMState::Slot &slot = s->slots[index];
			const int level = index / (PAGES * PAGES);
			const Rect2i r(slot.page, Vector2i(1, 1));
			level_rect[layer][level] = level_used[layer][level] ? level_rect[layer][level].merge(r) : r;
			level_used[layer][level] = true;
		}
	}

	// The page table (static layer, then dynamic layer): rendered pages are valid once this frame's shadows are drawn.
	s->page_table.resize(SLOT_COUNT * 2);
	memset(s->page_table.ptr(), 0, SLOT_COUNT * 2 * sizeof(uint32_t));
	for (uint32_t index : render) {
		s->page_table[index] = PAGE_RENDER;
		VSMState::Slot &slot = s->slots[index];
		slot.valid = true;
		slot.dirty = false;
	}
	for (uint32_t index : render_dynamic) {
		s->page_table[SLOT_COUNT + index] = PAGE_RENDER;
		s->slots[index].dyn_valid = true;
	}
	for (uint32_t i = 0; i < level_slots; i++) {
		const VSMState::Slot &slot = s->slots[i];
		if (slot.phys >= 0 && slot.valid) {
			s->page_table[i] |= uint32_t(slot.phys) | PAGE_VALID;
		} else {
			s->page_table[i] = 0;
		}
		if (slot.dyn_phys >= 0 && slot.dyn_valid) {
			s->page_table[SLOT_COUNT + i] |= uint32_t(slot.dyn_phys) | PAGE_VALID;
		} else {
			s->page_table[SLOT_COUNT + i] = 0;
		}
	}
	RD::get_singleton()->buffer_update(s->page_table_buffer, 0, SLOT_COUNT * 2 * sizeof(uint32_t), s->page_table.ptr());

	GPUParams params = {};
	const Vector3 axes[3] = { s->light_x, s->light_y, s->light_up };
	float *dst[3] = { params.light_x, params.light_y, params.light_up };
	for (int i = 0; i < 3; i++) {
		dst[i][0] = axes[i].x;
		dst[i][1] = axes[i].y;
		dst[i][2] = axes[i].z;
	}
	params.light_x[3] = s->first_page_size;
	params.light_y[3] = s->max_distance;
	params.light_up[3] = s->level0_radius;
	params.anchor[0] = s->anchor.x;
	params.anchor[1] = s->anchor.y;
	params.anchor[2] = s->anchor.z;
	params.anchor[3] = s->level_bias;
	params.camera[0] = cam_pos.x;
	params.camera[1] = cam_pos.y;
	params.camera[2] = cam_pos.z;
	params.camera[3] = float(level_count);
	for (int i = 0; i < MAX_LEVELS; i++) {
		params.level_origin[i][0] = s->level_origin[i].x;
		params.level_origin[i][1] = s->level_origin[i].y;
	}
	params.pool[0] = pool_width;
	params.pool[1] = uint32_t(frame);
	RD::get_singleton()->buffer_update(s->params_buffer, 0, sizeof(GPUParams), &params);

	// The views: an orthogonal light camera over each level's rectangle of pages (with half a texel more around).
	const float cam_height = (cam_pos - s->anchor).dot(s->light_up);
	const Basis light_basis(s->light_x, s->light_y, s->light_up);
	int view_count = 0;
	for (int layer = 0; layer < 2; layer++) {
		for (int level = 0; level < level_count && view_count < RendererSceneRender::VSM_MAX_VIEWS; level++) {
			if (!level_used[layer][level]) {
				continue;
			}
			const Rect2i &r = level_rect[layer][level];
			const float ps = _page_world_size(s, level);
			const float half_texel = ps / PAGE_SIZE * 0.5f;
			const float extent = ps * PAGES;
			const float up_range = extent;
			const float down_range = extent;
			const Vector2 lo = Vector2(r.position) * ps;
			const Vector2 hi = Vector2(r.position + r.size) * ps;
			const Vector2 center = (lo + hi) * 0.5f;
			const Vector2 half = (hi - lo) * 0.5f;

			RendererSceneRender::VSMView &v = r_views[view_count];
			v.transform = Transform3D(light_basis, s->anchor + s->light_x * center.x + s->light_y * center.y + s->light_up * (cam_height + up_range));
			v.projection.set_orthogonal(-half.x, half.x, -half.y, half.y, 0.0, up_range + down_range);
			v.dynamic = layer == 1;

			const float ax = s->anchor.dot(s->light_x);
			const float ay = s->anchor.dot(s->light_y);
			const float az = s->anchor.dot(s->light_up);
			v.planes[0] = Plane(s->light_x, ax + hi.x + half_texel);
			v.planes[1] = Plane(-s->light_x, -(ax + lo.x - half_texel));
			v.planes[2] = Plane(s->light_y, ay + hi.y + half_texel);
			v.planes[3] = Plane(-s->light_y, -(ay + lo.y - half_texel));
			v.planes[4] = Plane(s->light_up, az + cam_height + 1e6); // Every caster toward the light (they are pancaked).
			v.planes[5] = Plane(-s->light_up, -(az + cam_height - down_range));

			VSMState::View view;
			view.level = level;
			view.dynamic = layer == 1;
			view.pages = r;
			view.transform = v.transform;
			view.projection = v.projection;
			view.top = cam_height + up_range;
			view.range = up_range + down_range;
			s->views.push_back(view);
			view_count++;
		}
	}

	s->stats_resident = resident;
	s->stats_rendered = render.size();
	s->stats_dynamic = render_dynamic.size();
	s->stats_requested = requested;
	if (GLOBAL_GET_CACHED(bool, "rendering/lights_and_shadows/virtual_shadow_maps/print_statistics") && (frame % 30 == 0 || render.size() > 0)) {
		print_line(vformat("VSM frame %d: %d levels, %d pages wanted, %d resident (pool %d/%d free), %d rendered + %d dynamic in %d views%s.",
				frame, level_count, requested, resident, free_pages.size(), owners.size(), render.size(), render_dynamic.size(), view_count, rebuild ? " (light space rebuilt)" : ""));
	}
	s->last_setup_frame = frame;
	current = state;
	return view_count;
}

void VirtualShadowMaps::add_dynamic_bounds(RID p_light_instance, const Ref<RenderSceneBuffers> &p_render_buffers, const AABB *p_bounds, uint32_t p_count, const AABB *p_layer_changes, uint32_t p_layer_change_count) {
	Ref<RenderSceneBuffersRD> rb = p_render_buffers;
	if (rb.is_null() || !rb->has_custom_data(RB_SCOPE_VSM)) {
		return;
	}
	Ref<VSMState> state = rb->get_custom_data(RB_SCOPE_VSM);
	if (state->light_instance != p_light_instance) {
		return;
	}
	for (uint32_t i = 0; i < p_count; i++) {
		state->dynamic_bounds.push_back(p_bounds[i]);
	}
	for (uint32_t i = 0; i < p_layer_change_count; i++) {
		state->layer_changes.push_back(p_layer_changes[i]);
	}
}

bool VirtualShadowMaps::is_light_virtual(RID p_light_instance) const {
	return current.is_valid() && current->light_instance == p_light_instance && current->last_setup_frame == RSG::rasterizer->get_frame_number();
}

const VSMState::View *VirtualShadowMaps::get_view(int p_view) const {
	if (current.is_null() || p_view < 0 || p_view >= (int)current->views.size()) {
		return nullptr;
	}
	return &current->views[p_view];
}

RID VirtualShadowMaps::get_params_buffer() const {
	return current.is_valid() && current->params_buffer.is_valid() ? current->params_buffer : default_params_buffer;
}

RID VirtualShadowMaps::get_page_table_buffer() const {
	return current.is_valid() && current->page_table_buffer.is_valid() ? current->page_table_buffer : default_page_table_buffer;
}

RID VirtualShadowMaps::get_render_framebuffer(const Size2i &p_size) {
	if (depth_texture.is_null() || p_size.x > depth_size.x || p_size.y > depth_size.y) {
		if (depth_texture.is_valid()) {
			RD::get_singleton()->free_rid(depth_texture); // Frees its framebuffer.
		}
		depth_size = depth_size.max(p_size);
		RD::TextureFormat tf;
		tf.format = RD::DATA_FORMAT_D32_SFLOAT;
		tf.width = depth_size.x;
		tf.height = depth_size.y;
		tf.usage_bits = RD::TEXTURE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
		depth_texture = RD::get_singleton()->texture_create(tf, RD::TextureView());
		RD::get_singleton()->set_resource_name(depth_texture, "VSM render depth");
		depth_framebuffer = RD::get_singleton()->framebuffer_create({ depth_texture });
	}
	return depth_framebuffer;
}

void VirtualShadowMaps::resolve_view(int p_view) {
	const VSMState::View *view = get_view(p_view);
	if (view == nullptr || depth_texture.is_null()) {
		return;
	}
	VSMState *s = current.ptr();
	if (depth_sampler.is_null()) {
		RD::SamplerState ss;
		depth_sampler = RD::get_singleton()->sampler_create(ss);
	}

	RID shader_rd = shader.version_get_shader(shader_version, MODE_COPY);
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ depth_sampler, depth_texture }));
	RD::Uniform u_pool(RD::UNIFORM_TYPE_IMAGE, 1, pool);
	RD::Uniform u_table(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, s->page_table_buffer);
	RD::Uniform u_params(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 3, s->params_buffer);
	RID uniform_set = UniformSetCacheRD::get_singleton()->get_cache(shader_rd, 0, u_depth, u_pool, u_table, u_params);

	const Size2i size = view->pages.size * PAGE_SIZE;
	CopyPushConstant pc = {};
	pc.page[0] = view->pages.position.x;
	pc.page[1] = view->pages.position.y;
	pc.size[0] = size.x;
	pc.size[1] = size.y;
	pc.level = view->level;
	pc.layer_offset = view->dynamic ? SLOT_COUNT : 0;
	pc.top = view->top;
	pc.range = view->range;

	RD::get_singleton()->draw_command_begin_label("VSM Copy Pages");
	RD::ComputeListID list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(list, pipelines[MODE_COPY]);
	RD::get_singleton()->compute_list_bind_uniform_set(list, uniform_set, 0);
	RD::get_singleton()->compute_list_set_push_constant(list, &pc, sizeof(CopyPushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(list, size.x, size.y, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}

void VirtualShadowMaps::_requests_received(const Vector<uint8_t> &p_data, Object *p_state, uint32_t p_generation, uint64_t p_frame) {
	VSMState *s = Object::cast_to<VSMState>(p_state);
	ERR_FAIL_NULL(s);
	if (p_generation != s->generation || (s->has_requests && s->requests_frame > p_frame) || p_data.size() != int(SLOT_COUNT / 8)) {
		return;
	}
	s->requests.resize(SLOT_COUNT / 32);
	memcpy(s->requests.ptr(), p_data.ptr(), p_data.size());
	s->requests_generation = p_generation;
	s->requests_frame = p_frame;
	s->has_requests = true;
}

void VirtualShadowMaps::mark(const Ref<RenderSceneBuffersRD> &p_render_buffers, const Transform3D &p_cam_transform, const Projection &p_gpu_projection) {
	if (current.is_null() || p_render_buffers.is_null() || !p_render_buffers->has_custom_data(RB_SCOPE_VSM)) {
		return;
	}
	Ref<VSMState> state = p_render_buffers->get_custom_data(RB_SCOPE_VSM);
	if (state != current) {
		return;
	}
	VSMState *s = state.ptr();
	const Size2i size = p_render_buffers->get_internal_size();

	RD::get_singleton()->buffer_clear(s->request_buffer, 0, SLOT_COUNT / 8);

	MarkPushConstant pc = {};
	const Projection inv_view_projection = (p_gpu_projection * Projection(p_cam_transform.affine_inverse())).inverse();
	MaterialStorage::store_camera(inv_view_projection, pc.inv_view_projection);
	pc.size[0] = size.width;
	pc.size[1] = size.height;
	pc.margin = 4.0;

	RID shader_rd = shader.version_get_shader(shader_version, MODE_MARK);
	RID sampler = MaterialStorage::get_singleton()->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ sampler, p_render_buffers->get_depth_texture(0) }));
	RD::Uniform u_params(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 1, s->params_buffer);
	RD::Uniform u_requests(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, s->request_buffer);
	RID uniform_set = UniformSetCacheRD::get_singleton()->get_cache(shader_rd, 0, u_depth, u_params, u_requests);

	RD::get_singleton()->draw_command_begin_label("VSM Mark Pages");
	RD::ComputeListID list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(list, pipelines[MODE_MARK]);
	RD::get_singleton()->compute_list_bind_uniform_set(list, uniform_set, 0);
	RD::get_singleton()->compute_list_set_push_constant(list, &pc, sizeof(MarkPushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(list, size.width, size.height, 1);
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();

	// The callback holds a reference to the state.
	Callable callback = callable_mp_static(&VirtualShadowMaps::_requests_received).bind(s, s->generation, RSG::rasterizer->get_frame_number());
	RD::get_singleton()->buffer_get_data_async(s->request_buffer, callback);
}

} // namespace RendererRD
