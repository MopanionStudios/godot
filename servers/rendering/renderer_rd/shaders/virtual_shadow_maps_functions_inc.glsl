// Virtual shadow map functions (see virtual_shadow_maps_inc.glsl). They read the light's VSMParams as VSM_PARAMS
// (#defined by the includer).

// The level a point at a distance from the camera uses (may be >= the level count: no shadow there).
int vsm_level_for_distance(float p_distance) {
	float l = log2(max(p_distance, 1e-6) / VSM_PARAMS.light_up.w) + VSM_PARAMS.anchor.w;
	return max(0, int(ceil(l)));
}

vec2 vsm_light_xy(vec3 p_world) {
	vec3 rel = p_world - VSM_PARAMS.anchor.xyz;
	return vec2(dot(rel, VSM_PARAMS.light_x.xyz), dot(rel, VSM_PARAMS.light_y.xyz));
}

float vsm_height(vec3 p_world) {
	return dot(p_world - VSM_PARAMS.anchor.xyz, VSM_PARAMS.light_up.xyz);
}

// Size of a texel of a level (world units).
float vsm_texel_size(int p_level) {
	return VSM_PARAMS.light_x.w * exp2(float(p_level)) / float(VSM_PAGE_SIZE);
}

// Page table index of a page (absolute page coordinates) of a level, or -1 if the level's window doesn't have it.
int vsm_slot(int p_level, ivec2 p_page) {
	ivec2 rel = p_page - VSM_PARAMS.level_origin[p_level].xy;
	if (any(lessThan(rel, ivec2(0))) || any(greaterThanEqual(rel, ivec2(VSM_PAGES)))) {
		return -1;
	}
	ivec2 s = p_page & ivec2(VSM_PAGES - 1);
	return (p_level * VSM_PAGES + s.y) * VSM_PAGES + s.x;
}

// Where a physical page starts in the pool (texels).
ivec2 vsm_phys_origin(uint p_phys) {
	uint w = VSM_PARAMS.pool.x;
	return ivec2(int(p_phys % w), int(p_phys / w)) << VSM_PAGE_SHIFT;
}

// Order preserving float <-> uint, for atomicMax (0 is below everything: no caster).
uint vsm_encode_height(float p_height) {
	uint u = floatBitsToUint(p_height);
	return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

float vsm_decode_height(uint p_value) {
	uint u = (p_value & 0x80000000u) != 0u ? (p_value & 0x7FFFFFFFu) : ~p_value;
	return uintBitsToFloat(u);
}

#ifdef VSM_SAMPLING
// For includers that declare the page table (vsm_page_table.data[]) and the pool (vsm_pool, r32ui).

// Height of the caster nearest to the light at a texel of a level, from both layers (-1e30: none, or the page isn't
// there).
float vsm_caster_height(int p_level, ivec2 p_texel) {
	int slot = vsm_slot(p_level, p_texel >> VSM_PAGE_SHIFT);
	if (slot < 0) {
		return -1e30;
	}
	ivec2 in_page = p_texel & ivec2(VSM_PAGE_SIZE - 1);
	uint best = 0u;
	uint entry = vsm_page_table.data[slot];
	if ((entry & VSM_PAGE_VALID) != 0u) {
		best = imageLoad(vsm_pool, vsm_phys_origin(entry & VSM_PAGE_PHYS_MASK) + in_page).r;
	}
	entry = vsm_page_table.data[VSM_SLOT_COUNT + slot];
	if ((entry & VSM_PAGE_VALID) != 0u) {
		best = max(best, imageLoad(vsm_pool, vsm_phys_origin(entry & VSM_PAGE_PHYS_MASK) + in_page).r);
	}
	return best == 0u ? -1e30 : vsm_decode_height(best);
}
#endif // VSM_SAMPLING
