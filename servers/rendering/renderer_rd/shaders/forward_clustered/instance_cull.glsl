#[compute]

#version 450

#VERSION_DEFINES

// Instance culling: the instances of a multimesh (whose mesh is too small for meshlets) are culled one by one, each
// invocation one instance. The visible ones are listed (in the instance remap buffer the vertex shader reads), and
// counted in the instance count of the multimesh's indirect draw: one instanced draw per phase.
//
// MODE_EARLY: frustum culling, then occlusion against the depth of the previous frame. Instances that were only
//             occluded are remembered for the late pass.
// MODE_LATE:  the remembered instances are tested again against the depth of the early pass of this frame.
//
// Reverse Z is used: larger depth is closer.

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

// Must match InstanceData in scene_forward_clustered_inc.glsl.
struct InstanceData {
	mat3x4 transform;
	vec3 compressed_aabb_position;
	uint deferred_id_base;
	vec3 compressed_aabb_size_pad;
	uint material_feedback_index;
	vec4 uv_scale;
	uint flags;
	uint instance_uniforms_ofs;
	uint gi_offset;
	uint layer_mask;
	mat3x4 prev_transform;
	vec4 lightmap_uv_scale;
#ifdef USE_DOUBLE_PRECISION
	vec4 model_precision;
	vec4 prev_model_precision;
#endif
};

layout(set = 0, binding = 0, std430) restrict readonly buffer Instances {
	InstanceData data[];
}
instances;

// Must match InstanceCullJob in render_forward_clustered.h.
struct Job {
	vec4 sphere; // Bounds of the mesh (center and radius, in mesh space), grown by the extra cull margin.
	uint instance_index; // Render list instance of the multimesh (its transform).
	uint instance_count;
	uint command; // The early draw; the late one is next.
	uint remap_offset; // The early list; the late one is instance_count after it.
	uint pending_offset; // In bits.
	uint pad0;
	uint pad1;
	uint pad2;
};

layout(set = 0, binding = 1, std430) restrict readonly buffer Jobs {
	Job data[];
}
jobs;

// VkDrawIndexedIndirectCommand: index count, instance count, first index, vertex offset, first instance.
layout(set = 0, binding = 2, std430) restrict coherent buffer Commands {
	uint data[];
}
commands;

layout(set = 0, binding = 3, std430) restrict writeonly buffer Remap {
	uint data[];
}
remap;

layout(set = 0, binding = 4, std430) restrict coherent buffer Pending {
	uint data[];
}
pending;

#define STATE_VISIBLE_EARLY 0
#define STATE_VISIBLE_LATE 1
#define STATE_CULLED_FRUSTUM 2
#define STATE_OCCLUDED_EARLY 3
#define STATE_OCCLUDED_LATE 4

// Statistics (debugging), after the meshlet ones.
layout(set = 0, binding = 5, std430) restrict coherent buffer State {
	uint data[];
}
state;

// Farthest depth pyramid (reverse Z: the minimum), every level one after the other (see meshlet_hzb.glsl).
layout(set = 0, binding = 6, std430) restrict readonly buffer Hzb {
	float data[];
}
hzb;

#define FLAG_OCCLUSION (1u << 0)
#define FLAG_ORTHOGONAL (1u << 1)
#define FLAG_STATS (1u << 2)
#define FLAG_DEBUG_IDS (1u << 3)

layout(set = 0, binding = 7, std140) uniform Params {
	mat4 view_projection; // World to clip space of this frame.
	mat4 occlusion_view_projection; // World to clip space the depth pyramid was rendered with.
	vec4 frustum_planes[6]; // World space, normals pointing out.
	vec4 camera_position; // World space.
	vec4 camera_forward; // World space, for orthogonal projections.
	uvec4 hzb_levels[16]; // Offset, width and height of every level of the depth pyramid.
	vec2 hzb_size;
	uint hzb_level_count;
	uint flags;
	uint index_capacity;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

// The instance transforms of the multimesh (rows of 3x4 matrices, see the scene shader).
layout(set = 0, binding = 8, std430) restrict readonly buffer MultimeshTransforms {
	vec4 data[];
}
multimesh;

layout(push_constant, std430) uniform PushConstant {
	uint job;
	uint state_offset; // Where the instance statistics start in the state buffer.
	uint multimesh_stride; // In vec4.
	uint multimesh_offset; // In instances.
}
push_constant;

// Tests a world space sphere against a depth pyramid rendered with p_view_projection.
bool is_occluded(vec3 p_center, float p_radius, mat4 p_view_projection) {
	vec2 uv_min = vec2(1.0);
	vec2 uv_max = vec2(0.0);
	float nearest = 0.0;
	for (uint i = 0; i < 8; i++) {
		vec3 corner = p_center + vec3((i & 1u) != 0u ? p_radius : -p_radius, (i & 2u) != 0u ? p_radius : -p_radius, (i & 4u) != 0u ? p_radius : -p_radius);
		vec4 clip = p_view_projection * vec4(corner, 1.0);
		if (clip.w <= 1e-5) {
			return false; // Crosses the plane of the camera.
		}
		vec3 ndc = clip.xyz / clip.w;
		vec2 uv = ndc.xy * 0.5 + 0.5;
		uv_min = min(uv_min, uv);
		uv_max = max(uv_max, uv);
		nearest = max(nearest, ndc.z);
	}

	if (nearest >= 1.0 || any(greaterThanEqual(uv_min, vec2(1.0))) || any(lessThanEqual(uv_max, vec2(0.0)))) {
		return false; // In front of the near plane, or outside of the pyramid (nothing is known there).
	}
	uv_min = clamp(uv_min, vec2(0.0), vec2(1.0));
	uv_max = clamp(uv_max, vec2(0.0), vec2(1.0));

	// The level where the rectangle covers at most 2x2 texels.
	vec2 size = (uv_max - uv_min) * params.hzb_size;
	int level = int(ceil(log2(max(max(size.x, size.y), 1.0))));
	level = clamp(level, 0, int(params.hzb_level_count) - 1);

	uvec4 info = params.hzb_levels[level];
	ivec2 level_size = ivec2(info.yz);
	ivec2 p0 = clamp(ivec2(uv_min * vec2(level_size)), ivec2(0), level_size - 1);
	ivec2 p1 = clamp(ivec2(uv_max * vec2(level_size)), ivec2(0), level_size - 1);

	uint row0 = info.x + uint(p0.y * level_size.x);
	uint row1 = info.x + uint(p1.y * level_size.x);
	float farthest = min(min(hzb.data[row0 + uint(p0.x)], hzb.data[row0 + uint(p1.x)]), min(hzb.data[row1 + uint(p0.x)], hzb.data[row1 + uint(p1.x)]));

	return nearest < farthest;
}

void main() {
	Job job = jobs.data[push_constant.job];
	uint k = gl_GlobalInvocationID.x;
	if (k >= job.instance_count) {
		return;
	}
	bool stats = (params.flags & FLAG_STATS) != 0u;

	// The bounds in the space of the multimesh, then in world space.
	uint base = (k + push_constant.multimesh_offset) * push_constant.multimesh_stride;
	vec4 row0 = multimesh.data[base];
	vec4 row1 = multimesh.data[base + 1u];
	vec4 row2 = multimesh.data[base + 2u];
	vec4 c = vec4(job.sphere.xyz, 1.0);
	vec3 local_center = vec3(dot(row0, c), dot(row1, c), dot(row2, c));
	float local_scale = max(max(length(vec3(row0.x, row1.x, row2.x)), length(vec3(row0.y, row1.y, row2.y))), length(vec3(row0.z, row1.z, row2.z)));

	mat3x4 xform = instances.data[job.instance_index].transform;
	vec4 lc = vec4(local_center, 1.0);
	vec3 center = vec3(dot(xform[0], lc), dot(xform[1], lc), dot(xform[2], lc));
	vec3 basis_x = vec3(xform[0].x, xform[1].x, xform[2].x);
	vec3 basis_y = vec3(xform[0].y, xform[1].y, xform[2].y);
	vec3 basis_z = vec3(xform[0].z, xform[1].z, xform[2].z);
	float scale = sqrt(max(max(dot(basis_x, basis_x), dot(basis_y, basis_y)), dot(basis_z, basis_z)));
	float radius = job.sphere.w * local_scale * scale;

	uint pending_bit = job.pending_offset + k;

#ifdef MODE_EARLY
	for (uint i = 0; i < 6; i++) {
		if (dot(params.frustum_planes[i].xyz, center) - params.frustum_planes[i].w > radius) {
			if (stats) {
				atomicAdd(state.data[push_constant.state_offset + STATE_CULLED_FRUSTUM], 1u);
			}
			return;
		}
	}
	if ((params.flags & FLAG_OCCLUSION) != 0u && is_occluded(center, radius, params.occlusion_view_projection)) {
		atomicOr(pending.data[pending_bit >> 5], 1u << (pending_bit & 31u));
		if (stats) {
			atomicAdd(state.data[push_constant.state_offset + STATE_OCCLUDED_EARLY], 1u);
		}
		return;
	}
	uint slot = atomicAdd(commands.data[job.command * 5u + 1u], 1u);
	remap.data[job.remap_offset + slot] = k;
	if (stats) {
		atomicAdd(state.data[push_constant.state_offset + STATE_VISIBLE_EARLY], 1u);
	}
#else
	if ((pending.data[pending_bit >> 5] & (1u << (pending_bit & 31u))) == 0u) {
		return;
	}
	if (is_occluded(center, radius, params.occlusion_view_projection)) {
		if (stats) {
			atomicAdd(state.data[push_constant.state_offset + STATE_OCCLUDED_LATE], 1u);
		}
		return;
	}
	uint slot = atomicAdd(commands.data[(job.command + 1u) * 5u + 1u], 1u);
	remap.data[job.remap_offset + job.instance_count + slot] = k;
	if (stats) {
		atomicAdd(state.data[push_constant.state_offset + STATE_VISIBLE_LATE], 1u);
	}
#endif
}
