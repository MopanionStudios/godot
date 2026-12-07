#[compute]

#version 450

#VERSION_DEFINES

// Reduces the depth buffer to a small grid for GPU occlusion culling. For each cell, stores the nearest and
// farthest view-space depth of the pixels it covers. Cells with any pixel without geometry get an infinite
// farthest depth, so that they never hide anything.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_depth;

layout(set = 0, binding = 1, std430) restrict writeonly buffer DepthCells {
	vec2 data[];
}
depth_cells;

layout(push_constant, std430) uniform Params {
	mat4 inv_projection;
	ivec2 source_size;
	ivec2 dest_size;
}
params;

const float NO_DEPTH = 1e30;

void main() {
	ivec2 cell = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(cell, params.dest_size))) {
		return;
	}

	ivec2 from = (cell * params.source_size) / params.dest_size;
	ivec2 to = max(((cell + 1) * params.source_size) / params.dest_size, from + 1);
	to = min(to, params.source_size);

	vec2 pixel_size = 1.0 / vec2(params.source_size);
	float nearest = NO_DEPTH;
	float farthest = 0.0;

	for (int y = from.y; y < to.y; y++) {
		for (int x = from.x; x < to.x; x++) {
			float depth = texelFetch(source_depth, ivec2(x, y), 0).r;
			if (depth <= 0.0) {
				// Reverse Z: nothing was rendered at this pixel.
				farthest = NO_DEPTH;
				continue;
			}
			vec2 ndc = (vec2(x, y) + 0.5) * pixel_size * 2.0 - 1.0;
			vec4 view = params.inv_projection * vec4(ndc, depth, 1.0);
			float view_depth = -view.z / view.w;
			nearest = min(nearest, view_depth);
			farthest = max(farthest, view_depth);
		}
	}

	depth_cells.data[cell.y * params.dest_size.x + cell.x] = vec2(nearest, farthest);
}
