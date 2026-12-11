#[compute]

#version 450

#VERSION_DEFINES

// Screen space contact shadows: a depth-aware blur (one direction per pass), so their edges are smooth without TAA.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D depth_buffer;
layout(r8, set = 0, binding = 1) uniform restrict readonly image2D source_shadow;
layout(r8, set = 0, binding = 2) uniform restrict writeonly image2D dest_shadow;

layout(push_constant, std430) uniform Params {
	ivec2 screen_size;
	ivec2 direction; // (1, 0) or (0, 1).
	vec4 depth_params; // Linear depth from device depth: -(x * d + y) / (z * d + w).
}
params;

#define RADIUS 3

float linear_depth(float p_depth) {
	return -(params.depth_params.x * p_depth + params.depth_params.y) / (params.depth_params.z * p_depth + params.depth_params.w);
}

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.screen_size))) {
		return;
	}
	float center_shadow = imageLoad(source_shadow, pos).r;
	float center_device_depth = texelFetch(depth_buffer, pos, 0).r;
	if (center_device_depth <= 0.0) {
		imageStore(dest_shadow, pos, vec4(center_shadow));
		return; // Sky.
	}
	float center_depth = linear_depth(center_device_depth);
	float tolerance = center_depth * 0.02 + 0.01;

	const float gauss[RADIUS + 1] = float[](1.0, 0.8, 0.41, 0.135);
	float sum = center_shadow;
	float weight_sum = 1.0;
	for (int i = 1; i <= RADIUS; i++) {
		for (int s = -1; s <= 1; s += 2) {
			ivec2 p = pos + params.direction * (i * s);
			if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, params.screen_size))) {
				continue;
			}
			float d = texelFetch(depth_buffer, p, 0).r;
			if (d <= 0.0) {
				continue;
			}
			float w = gauss[i] * exp(-abs(linear_depth(d) - center_depth) / tolerance);
			sum += imageLoad(source_shadow, p).r * w;
			weight_sum += w;
		}
	}
	imageStore(dest_shadow, pos, vec4(sum / weight_sum));
}
