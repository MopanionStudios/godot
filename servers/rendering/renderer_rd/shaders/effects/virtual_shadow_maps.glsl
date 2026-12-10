#[compute]

#version 450

#VERSION_DEFINES

// Virtual shadow maps (see virtual_shadow_maps_inc.glsl and RendererRD::VirtualShadowMaps):
//  MODE_MARK: for each pixel of the depth buffer, marks the page its shadow is read from (and the ones its filter
//             reaches into, and a coarser one to fall back on) in a bit mask that is read back on the CPU.
//  MODE_CLEAR: clears the physical pages that are rendered this frame.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#ifdef MODE_MARK

layout(set = 0, binding = 0) uniform sampler2D depth_texture;

#include "../virtual_shadow_maps_inc.glsl"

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

#include "../virtual_shadow_maps_functions_inc.glsl"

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

#ifdef MODE_CLEAR

layout(r32ui, set = 0, binding = 0) uniform restrict writeonly uimage2D pool;

layout(set = 0, binding = 1, std430) restrict readonly buffer Pages {
	uint data[];
}
pages;

layout(push_constant, std430) uniform Params {
	uint pool_width; // In pages.
	uint count;
	uint pad0;
	uint pad1;
}
params;

void main() {
	uint index = gl_GlobalInvocationID.z;
	if (index >= params.count) {
		return;
	}
	uint phys = pages.data[index];
	ivec2 origin = ivec2(int(phys % params.pool_width), int(phys / params.pool_width)) * 128;
	imageStore(pool, origin + ivec2(gl_GlobalInvocationID.xy), uvec4(0u));
}

#endif // MODE_CLEAR
