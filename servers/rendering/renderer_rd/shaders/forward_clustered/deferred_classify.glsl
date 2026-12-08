#[vertex]

#version 450

#VERSION_DEFINES

// Deferred texturing: writes which resolve batch owns each pixel into a depth buffer, so that the resolve of a batch
// can test depth for equality and the GPU skips the pixels of other batches before running the material.

void main() {
	// A triangle covering the screen.
	const vec2 positions[3] = vec2[](vec2(-1.0, -1.0), vec2(-1.0, 3.0), vec2(3.0, -1.0));
	gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
}

#[fragment]

#version 450

#VERSION_DEFINES

layout(set = 0, binding = 0) uniform usampler2D visibility_buffer;

// First visibility ID of each batch, in increasing order.
layout(set = 0, binding = 1, std430) restrict readonly buffer Batches {
	uint id_first[];
}
batches;

layout(push_constant, std430) uniform Params {
	uint batch_count;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

// Must match the depth written by the resolve's vertex shader (scene_forward_clustered.glsl).
#define DEFERRED_BATCH_DEPTH(m_batch) (float(min((m_batch) + 1u, 65535u)) / 65535.0)

void main() {
	uint id = texelFetch(visibility_buffer, ivec2(gl_FragCoord.xy), 0).x;
	if (id == 0u) {
		discard; // No deferred surface here.
	}
	id -= 1u;

	// The last batch that starts at or before this ID. Batches without IDs start where the next one does, so they
	// are never picked.
	uint lo = 0u;
	uint hi = params.batch_count;
	while (hi - lo > 1u) {
		uint mid = (lo + hi) / 2u;
		if (batches.id_first[mid] <= id) {
			lo = mid;
		} else {
			hi = mid;
		}
	}
	gl_FragDepth = DEFERRED_BATCH_DEPTH(lo);
}
