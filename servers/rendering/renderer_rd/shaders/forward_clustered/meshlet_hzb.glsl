#[compute]

#version 450

#VERSION_DEFINES

// Builds the depth pyramid used for meshlet occlusion culling. Every texel stores the farthest depth of the
// area it covers (reverse Z: the minimum), so a meshlet behind it is hidden for sure.
// MODE_FROM_DEPTH builds the first level from the depth buffer, MODE_DOWNSAMPLE every next level.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#ifdef MODE_FROM_DEPTH
layout(set = 0, binding = 0) uniform sampler2D source_depth;
#endif

// Every level one after the other, row by row.
layout(set = 0, binding = 1, std430) restrict buffer Pyramid {
	float data[];
}
pyramid;

layout(push_constant, std430) uniform Params {
	ivec2 source_size;
	ivec2 dest_size;
	int source_offset;
	int dest_offset;
	ivec2 pad;
}
params;

float read_source(ivec2 p_pos) {
#ifdef MODE_FROM_DEPTH
	return texelFetch(source_depth, p_pos, 0).r;
#else
	return pyramid.data[params.source_offset + p_pos.y * params.source_size.x + p_pos.x];
#endif
}

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.dest_size))) {
		return;
	}

	// Every source texel the destination texel overlaps, even partially.
	ivec2 from = (pos * params.source_size) / params.dest_size;
	ivec2 to = ((pos + 1) * params.source_size + params.dest_size - 1) / params.dest_size;
	to = clamp(to, from + 1, params.source_size);

	float farthest = 1.0;
	for (int y = from.y; y < to.y; y++) {
		for (int x = from.x; x < to.x; x++) {
			farthest = min(farthest, read_source(ivec2(x, y)));
		}
	}

	pyramid.data[params.dest_offset + pos.y * params.dest_size.x + pos.x] = farthest;
}
