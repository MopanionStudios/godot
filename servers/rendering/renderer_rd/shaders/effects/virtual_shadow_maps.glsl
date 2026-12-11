#[compute]

#version 450

#VERSION_DEFINES

// Virtual shadow maps (see virtual_shadow_maps_inc.glsl and RendererRD::VirtualShadowMaps):
//  MODE_MARK: for each pixel of the depth buffer, marks the page its shadow is read from (and the ones its filter
//             reaches into, and a coarser one to fall back on) in a bit mask that is read back on the CPU.
//  MODE_COPY: copies the pages rendered this frame in a view from the depth buffer it was rendered to, as the height
//             (toward the light) of the caster nearest to the light.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "../virtual_shadow_maps_inc.glsl"

#ifdef MODE_MARK

layout(set = 0, binding = 0) uniform sampler2D depth_texture;

layout(set = 0, binding = 1, std140) uniform VSMParamsBlock {
	VSMParams params;
}
vsm_block;

#define VSM_PARAMS vsm_block.params

layout(set = 0, binding = 2, std430) restrict buffer Requests {
	uint bits[];
}
requests;

layout(push_constant, std430) uniform Params {
	mat4 inv_view_projection; // Clip space (with the depth texture's depth) to world.
	ivec2 size;
	float margin; // How far (texels) the filter reaches.
	float pad;
}
params;

#endif // MODE_MARK

#ifdef MODE_COPY

layout(set = 0, binding = 0) uniform sampler2D depth_texture;

layout(r32ui, set = 0, binding = 1) uniform restrict writeonly uimage2D pool;

layout(set = 0, binding = 2, std430) restrict readonly buffer PageTable {
	uint data[];
}
page_table;

layout(set = 0, binding = 3, std140) uniform VSMParamsBlock {
	VSMParams params;
}
vsm_block;

#define VSM_PARAMS vsm_block.params

layout(push_constant, std430) uniform Params {
	ivec2 page; // First page of the view (absolute coordinates in its level).
	ivec2 size; // In texels.
	int level;
	uint layer_offset; // Of the layer's half of the page table.
	float top; // Height of the near plane.
	float range; // Depth range.
}
params;

#endif // MODE_COPY

#include "../virtual_shadow_maps_functions_inc.glsl"

#ifdef MODE_MARK

void mark(int p_level, vec2 p_xy, float p_margin) {
	if (p_level >= int(VSM_PARAMS.camera.w)) {
		return;
	}
	float page_world = VSM_PARAMS.light_x.w * exp2(float(p_level));
	vec2 lo = (p_xy - p_margin * page_world / float(VSM_PAGE_SIZE)) / page_world;
	vec2 hi = (p_xy + p_margin * page_world / float(VSM_PAGE_SIZE)) / page_world;
	ivec2 a = ivec2(floor(lo));
	ivec2 b = ivec2(floor(hi));
	for (int y = a.y; y <= b.y; y++) {
		for (int x = a.x; x <= b.x; x++) {
			int slot = vsm_slot(p_level, ivec2(x, y));
			if (slot >= 0) {
				atomicOr(requests.bits[slot >> 5], 1u << uint(slot & 31));
			}
		}
	}
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, params.size))) {
		return;
	}
	float depth = texelFetch(depth_texture, px, 0).r;
	if (depth <= 0.0) {
		return; // Sky.
	}
	vec2 uv = (vec2(px) + 0.5) / vec2(params.size);
	vec4 p = params.inv_view_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	vec3 world = p.xyz / p.w;
	float dist = distance(world, VSM_PARAMS.camera.xyz);
	if (dist > VSM_PARAMS.light_y.w) {
		return; // Beyond the shadow distance.
	}
	int level = vsm_level_for_distance(dist);
	vec2 xy = vsm_light_xy(world);
	mark(level, xy, params.margin);
	// A coarser page to fall back on while a new one is rendered.
	mark(level + 2, xy, 1.0);
}

#endif // MODE_MARK

#ifdef MODE_COPY

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(px, params.size))) {
		return;
	}
	ivec2 texel = params.page * VSM_PAGE_SIZE + px;
	int slot = vsm_slot(params.level, texel >> VSM_PAGE_SHIFT);
	if (slot < 0) {
		return;
	}
	uint entry = page_table.data[params.layer_offset + uint(slot)];
	if ((entry & VSM_PAGE_RENDER) == 0u) {
		return; // Not rendered this frame.
	}
	// Reverse Z, orthogonal: 1 at the near plane, 0 (cleared) at the far one, nothing there.
	float depth = texelFetch(depth_texture, px, 0).r;
	uint value = depth > 0.0 ? vsm_encode_height(params.top - (1.0 - depth) * params.range) : 0u;
	imageStore(pool, vsm_phys_origin(entry & VSM_PAGE_PHYS_MASK) + (texel & ivec2(VSM_PAGE_SIZE - 1)), uvec4(value));
}

#endif // MODE_COPY
