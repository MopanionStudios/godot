#[compute]

#version 450

#VERSION_DEFINES

// Meshlet culling: every job is a chunk of up to 64 meshlets of one instance. The meshlets that pass are copied
// into a single index buffer, and the chunk gets an indirect draw of its visible triangles.
//
// MODE_EARLY: frustum and backface (normal cone) culling, then occlusion against the depth of the previous frame.
//             Meshlets that were only occluded are remembered for the late pass.
// MODE_LATE:  the remembered meshlets are tested again against the depth of the early pass of this frame,
//             so nothing that became visible is missing.
//
// Reverse Z is used: larger depth is closer.
//
// Cluster LOD (JOB_FLAG_CLUSTER_LOD): the meshlets of the job are part of a hierarchy (see MeshletBuilder::ClusterLOD in
// meshlet_builder.h), only those at the right level are drawn: their own error (that of the group they were made from)
// is small enough on screen, and the error of the group they belong to (simplified into coarser meshlets) isn't.

#define CHUNK_SIZE 64

layout(local_size_x = CHUNK_SIZE, local_size_y = 1, local_size_z = 1) in;

// Must match MeshletData in mesh_storage.h.
struct Meshlet {
	vec4 sphere; // Center and radius, in mesh space.
	uint cone; // Axis (xyz) and cutoff (w) as snorm8.
	uint first_index; // In the index pool of the surface.
	uint index_count;
	uint lod_level;
	vec4 lod_sphere; // Bounds of the group the meshlet was made from (cluster LOD).
	vec4 parent_sphere; // Bounds of the group the meshlet belongs to.
	float lod_error;
	float parent_error;
	uint pad0;
	uint pad1;
};

layout(set = 0, binding = 0, std430) restrict readonly buffer Meshlets {
	Meshlet data[];
}
meshlets;

layout(set = 0, binding = 1, std430) restrict readonly buffer Indices16 {
	uint data[];
}
indices16;

layout(set = 0, binding = 2, std430) restrict readonly buffer Indices32 {
	uint data[];
}
indices32;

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

layout(set = 0, binding = 3, std430) restrict readonly buffer Instances {
	InstanceData data[];
}
instances;

#define JOB_COUNT_MASK 0xFFu
#define JOB_FLAG_INDEX_16 (1u << 8)
#define JOB_FLAG_CONE_CULL (1u << 9)
#define JOB_FLAG_MULTIMESH (1u << 10)
#define JOB_FLAG_CLUSTER_LOD (1u << 11)

// Must match MeshletJob in render_forward_clustered.h.
struct Job {
	uint instance_index;
	uint meshlet_offset;
	uint count_and_flags;
	uint command; // Draw of the early pass, the draw of the late pass is phase_stride after it.
	uint first_instance; // Same for the first instance of the draw.
	uint phase_stride;
	float margin; // Extra cull margin of the instance, for shaders that move vertices.
	uint multimesh_instance;
	float lod_bias;
};

layout(set = 0, binding = 4, std430) restrict readonly buffer Jobs {
	Job data[];
}
jobs;

// VkDrawIndexedIndirectCommand: index count, instance count, first index, vertex offset, first instance.
layout(set = 0, binding = 5, std430) restrict writeonly buffer Commands {
	uint data[];
}
commands;

layout(set = 0, binding = 6, std430) restrict writeonly buffer OutIndices {
	uint data[];
}
out_indices;

#define STATE_INDEX_COUNT 0
#define STATE_VISIBLE_EARLY 1
#define STATE_VISIBLE_LATE 2
#define STATE_CULLED_FRUSTUM 3
#define STATE_CULLED_CONE 4
#define STATE_OCCLUDED_EARLY 5
#define STATE_OCCLUDED_LATE 6
#define STATE_OVERFLOW 7
#define STATE_LOD_SKIPPED 13

layout(set = 0, binding = 7, std430) restrict coherent buffer State {
	uint data[];
}
state;

// Per job, the meshlets the late pass must test again.
layout(set = 0, binding = 8, std430) restrict buffer Pending {
	uvec2 data[];
}
pending;

// Farthest depth pyramid (reverse Z: the minimum), every level one after the other (see meshlet_hzb.glsl).
layout(set = 0, binding = 9, std430) restrict readonly buffer Hzb {
	float data[];
}
hzb;

#define FLAG_OCCLUSION (1u << 0)
#define FLAG_ORTHOGONAL (1u << 1)
#define FLAG_STATS (1u << 2)
#define FLAG_DEBUG_IDS (1u << 3)

// For the meshlet debug view: the meshlet IDs also hold the level of cluster LOD meshlets.
#define DEBUG_ID_CLUSTER_LOD (1u << 31)
#define DEBUG_ID_LEVEL_SHIFT 26u
#define DEBUG_ID_MESHLET_MASK ((1u << DEBUG_ID_LEVEL_SHIFT) - 1u)

layout(set = 0, binding = 10, std140) uniform Params {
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
	float lod_error_scale; // The largest error drawn at a distance of 1 (anywhere, orthogonal).
	uint pad1;
	uint pad2;
}
params;

// The instance transforms of the multimesh of the dispatch, if any (rows of 3x4 matrices, see the scene shader).
layout(set = 0, binding = 11, std430) restrict readonly buffer MultimeshTransforms {
	vec4 data[];
}
multimesh;

// For the meshlet debug view: the meshlet (index in the meshlet pool) of every triangle copied to out_indices.
layout(set = 0, binding = 12, std430) restrict writeonly buffer OutMeshletIDs {
	uint data[];
}
out_meshlet_ids;

layout(push_constant, std430) uniform PushConstant {
	uint job_offset;
	uint job_count;
	uint multimesh_stride; // In vec4.
	uint multimesh_offset; // In instances.
}
push_constant;

shared uint s_scan[CHUNK_SIZE];
shared uint s_first[CHUNK_SIZE];
shared uint s_count[CHUNK_SIZE];
shared uint s_base;
shared uint s_total;
shared uint s_pending[2];

// From mesh space to world space: through the transform of the multimesh instance (rows), if any, and of the instance.
vec3 to_world(vec3 p_point, bool p_multimesh, vec4 p_row0, vec4 p_row1, vec4 p_row2, mat3x4 p_xform) {
	vec4 p = vec4(p_point, 1.0);
	if (p_multimesh) {
		p = vec4(dot(p_row0, p), dot(p_row1, p), dot(p_row2, p), 1.0);
	}
	return vec3(dot(p_xform[0], p), dot(p_xform[1], p), dot(p_xform[2], p));
}

uint read_index(uint p_position, bool p_index_16) {
	if (p_index_16) {
		uint word = indices16.data[p_position >> 1];
		return (p_position & 1u) != 0u ? (word >> 16) : (word & 0xFFFFu);
	}
	return indices32.data[p_position];
}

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
	uint job_index = gl_WorkGroupID.y * 65535u + gl_WorkGroupID.x;
	if (job_index >= push_constant.job_count) {
		return; // Uniform for the whole group.
	}
	Job job = jobs.data[push_constant.job_offset + job_index];

	uint t = gl_LocalInvocationID.x;
	uint count = job.count_and_flags & JOB_COUNT_MASK;
	bool index_16 = (job.count_and_flags & JOB_FLAG_INDEX_16) != 0u;

	if (t < 2u) {
		s_pending[t] = 0u;
	}
	barrier();

	bool visible = false;
	uint index_count = 0u;
	uint first_index = 0u;

	bool lod_selected = true;
	if (t < count) {
		Meshlet meshlet = meshlets.data[job.meshlet_offset + t];
		first_index = meshlet.first_index;
		index_count = meshlet.index_count;

		// From mesh space to the space of the instance (through the multimesh instance transform, if any) and to world
		// space. Spheres are scaled by the largest scale of each.
		vec4 cone = unpackSnorm4x8(meshlet.cone);
		bool cone_valid = (job.count_and_flags & JOB_FLAG_CONE_CULL) != 0u && cone.w < 1.0;
		bool is_multimesh = (job.count_and_flags & JOB_FLAG_MULTIMESH) != 0u;
		vec4 row0 = vec4(1.0, 0.0, 0.0, 0.0);
		vec4 row1 = vec4(0.0, 1.0, 0.0, 0.0);
		vec4 row2 = vec4(0.0, 0.0, 1.0, 0.0);
		float multimesh_scale = 1.0;
		if (is_multimesh) {
			uint base = (job.multimesh_instance + push_constant.multimesh_offset) * push_constant.multimesh_stride;
			row0 = multimesh.data[base];
			row1 = multimesh.data[base + 1u];
			row2 = multimesh.data[base + 2u];
			vec3 mx = vec3(row0.x, row1.x, row2.x);
			vec3 my = vec3(row0.y, row1.y, row2.y);
			vec3 mz = vec3(row0.z, row1.z, row2.z);
			vec3 lengths = vec3(length(mx), length(my), length(mz));
			multimesh_scale = max(max(lengths.x, lengths.y), lengths.z);
			// Normal cones need a rotation with a uniform scale.
			bool uniform_scale = all(lessThan(abs(lengths - lengths.x), vec3(lengths.x * 1e-3))) && dot(cross(mx, my), mz) > 0.0;
			cone_valid = cone_valid && uniform_scale;
			cone.xyz = mx * cone.x + my * cone.y + mz * cone.z;
		}

		mat3x4 xform = instances.data[job.instance_index].transform;
		// Rows of the transform are stored, the columns of the basis are its scale.
		vec3 basis_x = vec3(xform[0].x, xform[1].x, xform[2].x);
		vec3 basis_y = vec3(xform[0].y, xform[1].y, xform[2].y);
		vec3 basis_z = vec3(xform[0].z, xform[1].z, xform[2].z);
		float scale = sqrt(max(max(dot(basis_x, basis_x), dot(basis_y, basis_y)), dot(basis_z, basis_z)));

#define TO_WORLD(m_point) to_world(m_point, is_multimesh, row0, row1, row2, xform)

		// The bounds grown by the extra cull margin of the instance (in the space of the instance).
		vec3 center = TO_WORLD(meshlet.sphere.xyz);
		float radius = (meshlet.sphere.w * multimesh_scale + job.margin) * scale;

#ifdef MODE_EARLY
		// The late pass only tests the meshlets the early pass remembered, which were selected.
		if ((job.count_and_flags & JOB_FLAG_CLUSTER_LOD) != 0u) {
			// Drawn if its error is small enough on screen, and the error of its parents isn't. Both groups are seen at
			// the distance of their bounds (as the error can be anywhere in them). The clusters made from a group, and those
			// it was made from, test the same bounds and error: either the ones or the others are drawn.
			float error_scale = max(scale * multimesh_scale * job.lod_bias, 1e-6);
			float lod_distance = 1.0;
			float parent_distance = 1.0;
			if ((params.flags & FLAG_ORTHOGONAL) == 0u) {
				lod_distance = max(distance(TO_WORLD(meshlet.lod_sphere.xyz), params.camera_position.xyz) - meshlet.lod_sphere.w * multimesh_scale * scale, 1e-4);
				parent_distance = max(distance(TO_WORLD(meshlet.parent_sphere.xyz), params.camera_position.xyz) - meshlet.parent_sphere.w * multimesh_scale * scale, 1e-4);
			}
			lod_selected = meshlet.lod_error * error_scale <= lod_distance * params.lod_error_scale && meshlet.parent_error * error_scale > parent_distance * params.lod_error_scale;
			if (!lod_selected && (params.flags & FLAG_STATS) != 0u) {
				atomicAdd(state.data[STATE_LOD_SKIPPED], 1u);
			}
		}

		visible = lod_selected;
		if (!lod_selected) {
			// Not counted as culled.
		} else {
			for (uint i = 0; i < 6; i++) {
				if (dot(params.frustum_planes[i].xyz, center) - params.frustum_planes[i].w > radius) {
					visible = false;
				}
			}
		}

		if (!visible) {
			if (lod_selected && (params.flags & FLAG_STATS) != 0u) {
				atomicAdd(state.data[STATE_CULLED_FRUSTUM], 1u);
			}
		} else if (cone_valid) {
			{
				// Only used with uniform scale and no mirroring, so the basis is a rotation times a scale.
				vec3 axis = normalize(basis_x * cone.x + basis_y * cone.y + basis_z * cone.z);
				bool backfacing;
				if ((params.flags & FLAG_ORTHOGONAL) != 0u) {
					backfacing = dot(params.camera_forward.xyz, axis) >= cone.w;
				} else {
					vec3 to_center = center - params.camera_position.xyz;
					backfacing = dot(to_center, axis) >= cone.w * length(to_center) + radius;
				}
				if (backfacing) {
					visible = false;
					if ((params.flags & FLAG_STATS) != 0u) {
						atomicAdd(state.data[STATE_CULLED_CONE], 1u);
					}
				}
			}
		}

		if (visible && (params.flags & FLAG_OCCLUSION) != 0u) {
			if (is_occluded(center, radius, params.occlusion_view_projection)) {
				visible = false;
				atomicOr(s_pending[t >> 5], 1u << (t & 31u));
				if ((params.flags & FLAG_STATS) != 0u) {
					atomicAdd(state.data[STATE_OCCLUDED_EARLY], 1u);
				}
			}
		}
#else
		uvec2 mask = pending.data[push_constant.job_offset + job_index];
		if (((t < 32u ? mask.x : mask.y) & (1u << (t & 31u))) != 0u) {
			visible = !is_occluded(center, radius, params.occlusion_view_projection);
			if (!visible && (params.flags & FLAG_STATS) != 0u) {
				atomicAdd(state.data[STATE_OCCLUDED_LATE], 1u);
			}
		}
#endif
	}

	uint my_count = visible ? index_count : 0u;
	s_scan[t] = my_count;
	s_first[t] = first_index;
	barrier();

	// Inclusive prefix sum of the index counts.
	for (uint offset = 1u; offset < CHUNK_SIZE; offset <<= 1u) {
		uint value = t >= offset ? s_scan[t - offset] : 0u;
		barrier();
		s_scan[t] += value;
		barrier();
	}

	if (t == 0u) {
		uint total = s_scan[CHUNK_SIZE - 1u];
		uint base = 0u;
		if (total > 0u) {
			base = atomicAdd(state.data[STATE_INDEX_COUNT], total);
			if (base + total > params.index_capacity) {
				// Can't happen as long as the capacity covers every triangle of every job.
				atomicAdd(state.data[STATE_OVERFLOW], 1u);
				total = 0u;
			}
		}
		s_base = base;
		s_total = total;

#ifdef MODE_EARLY
		uint command = job.command;
		uint first_instance = job.first_instance;
#else
		uint command = job.command + job.phase_stride;
		uint first_instance = job.first_instance + job.phase_stride;
#endif
		commands.data[command * 5u + 0u] = total;
		commands.data[command * 5u + 1u] = total > 0u ? 1u : 0u;
		commands.data[command * 5u + 2u] = base;
		commands.data[command * 5u + 3u] = 0u;
		commands.data[command * 5u + 4u] = first_instance;

#ifdef MODE_EARLY
		// The late pass overwrites this when it runs.
		uint late = job.command + job.phase_stride;
		commands.data[late * 5u + 0u] = 0u;
		commands.data[late * 5u + 1u] = 0u;
		commands.data[late * 5u + 2u] = 0u;
		commands.data[late * 5u + 3u] = 0u;
		commands.data[late * 5u + 4u] = job.first_instance + job.phase_stride;
#endif
	}
	barrier();

#ifdef MODE_EARLY
	if (t == 0u) {
		pending.data[push_constant.job_offset + job_index] = uvec2(s_pending[0], s_pending[1]);
	}
#endif

	if (s_total == 0u) {
		return; // Uniform.
	}

	if (visible && (params.flags & FLAG_STATS) != 0u) {
#ifdef MODE_EARLY
		atomicAdd(state.data[STATE_VISIBLE_EARLY], 1u);
#else
		atomicAdd(state.data[STATE_VISIBLE_LATE], 1u);
#endif
	}

	// Copy the visible meshlets one after the other, all threads together.
	s_count[t] = my_count;
	barrier();
	for (uint m = 0u; m < count; m++) {
		uint n = s_count[m];
		if (n == 0u) {
			continue; // Uniform.
		}
		uint src = s_first[m];
		uint dst = s_base + s_scan[m] - n;
		for (uint i = t; i < n; i += CHUNK_SIZE) {
			out_indices.data[dst + i] = read_index(src + i, index_16);
		}
		if ((params.flags & FLAG_DEBUG_IDS) != 0u) {
			uint id = (job.meshlet_offset + m) & DEBUG_ID_MESHLET_MASK;
			if ((job.count_and_flags & JOB_FLAG_CLUSTER_LOD) != 0u) {
				id |= DEBUG_ID_CLUSTER_LOD | (min(meshlets.data[job.meshlet_offset + m].lod_level, 31u) << DEBUG_ID_LEVEL_SHIFT);
			}
			for (uint i = t; i < n / 3u; i += CHUNK_SIZE) {
				out_meshlet_ids.data[dst / 3u + i] = id;
			}
		}
	}
}
