/* Deferred texturing (visibility buffer) resolve helpers. */

// The visibility pass stores, for every pixel covered by a deferred surface, the visibility ID of the
// instance (offset by one, zero means empty) and the primitive ID of the triangle. The resolve pass
// draws the screen tiles where its batch is visible, reconstructs the triangle from the mesh buffers, runs the
// material's vertex shader for its three vertices and interpolates the varyings with perspective-correct
// barycentrics before running the regular fragment shader.

// The globals used here are declared in scene_forward_clustered.glsl, before the material code.

uint deferred_read_index(uint p_index) {
	if (bool(draw_call.deferred_surface_format & DEFERRED_SURFACE_INDEX_16)) {
		uint packed = deferred_indices.data[p_index >> 1];
		return (p_index & 1u) != 0u ? (packed >> 16) : (packed & 0xFFFFu);
	}
	return deferred_indices.data[p_index];
}

vec2 deferred_unorm16x2(uint p_value) {
	return unpackUnorm2x16(p_value);
}

vec4 deferred_read_attribute(uint p_offset, uint p_format) {
	// p_offset is in bytes and always 4-byte aligned, as every attribute is a multiple of 4 bytes.
	uint w = p_offset >> 2;
	switch (p_format) {
		case 0: // RGBA8 unorm
			return unpackUnorm4x8(deferred_attributes.data[w]);
		case 1: // RGBA8 snorm
			return unpackSnorm4x8(deferred_attributes.data[w]);
		case 2: // RG half
			return vec4(unpackHalf2x16(deferred_attributes.data[w]), 0.0, 1.0);
		case 3: // RGBA half
			return vec4(unpackHalf2x16(deferred_attributes.data[w]), unpackHalf2x16(deferred_attributes.data[w + 1]));
		case 4: // R float
			return vec4(uintBitsToFloat(deferred_attributes.data[w]), 0.0, 0.0, 1.0);
		case 5: // RG float
			return vec4(uintBitsToFloat(deferred_attributes.data[w]), uintBitsToFloat(deferred_attributes.data[w + 1]), 0.0, 1.0);
		case 6: // RGB float
			return vec4(uintBitsToFloat(deferred_attributes.data[w]), uintBitsToFloat(deferred_attributes.data[w + 1]), uintBitsToFloat(deferred_attributes.data[w + 2]), 1.0);
		default: // RGBA float
			return vec4(uintBitsToFloat(deferred_attributes.data[w]), uintBitsToFloat(deferred_attributes.data[w + 1]), uintBitsToFloat(deferred_attributes.data[w + 2]), uintBitsToFloat(deferred_attributes.data[w + 3]));
	}
}

uint deferred_custom_size(uint p_format) {
	const uint sizes[8] = uint[](4, 4, 4, 8, 4, 8, 12, 16);
	return sizes[p_format & 7u];
}

// Fetches the attributes of a vertex, matching what the vertex input stage would provide.
// See MeshStorage::_mesh_surface_generate_vertex_format() for the layout of the buffers.
void deferred_load_vertex(uint p_vertex, out vec4 r_vertex_in, out vec4 r_normal_in) {
	uint format = draw_call.deferred_surface_format;
	bool compressed = bool(format & DEFERRED_SURFACE_COMPRESSED);

	// Position stream, followed by the normal/tangent stream.
	uint position_stride = compressed ? 8u : 12u;
	if (compressed) {
		uint w = (p_vertex * position_stride) >> 2;
		r_vertex_in = vec4(deferred_unorm16x2(deferred_vertices.data[w]), deferred_unorm16x2(deferred_vertices.data[w + 1]));
	} else {
		uint w = (p_vertex * position_stride) >> 2;
		r_vertex_in = vec4(uintBitsToFloat(deferred_vertices.data[w]), uintBitsToFloat(deferred_vertices.data[w + 1]), uintBitsToFloat(deferred_vertices.data[w + 2]), 1.0);
	}

	if (bool(format & DEFERRED_SURFACE_HAS_NORMAL)) {
		uint normal_base = (draw_call.deferred_vertex_count * position_stride) >> 2;
		if (compressed) {
			r_normal_in = vec4(deferred_unorm16x2(deferred_vertices.data[normal_base + p_vertex]), 0.0, 1.0);
		} else if (bool(format & DEFERRED_SURFACE_HAS_TANGENT)) {
			uint w = normal_base + p_vertex * 2u;
			r_normal_in = vec4(deferred_unorm16x2(deferred_vertices.data[w]), deferred_unorm16x2(deferred_vertices.data[w + 1]));
		} else {
			// Normals without tangents use a stride of 4 bytes but are read as 4 components,
			// so the next normal ends up in zw (the buffer is padded for the last vertex).
			uint w = normal_base + p_vertex;
			r_normal_in = vec4(deferred_unorm16x2(deferred_vertices.data[w]), deferred_unorm16x2(deferred_vertices.data[w + 1]));
		}
	} else {
		r_normal_in = vec4(1.0, 0.0, 0.0, 1.0);
	}

	// Interleaved attribute stream.
	uint uv_size = compressed ? 4u : 8u;
	uint attribute_stride = 0;
	if (bool(format & DEFERRED_SURFACE_HAS_COLOR)) {
		attribute_stride += 4u;
	}
	if (bool(format & DEFERRED_SURFACE_HAS_UV)) {
		attribute_stride += uv_size;
	}
	if (bool(format & DEFERRED_SURFACE_HAS_UV2)) {
		attribute_stride += uv_size;
	}
	for (uint i = 0; i < 4; i++) {
		if (bool(format & (DEFERRED_SURFACE_HAS_CUSTOM0 << i))) {
			attribute_stride += deferred_custom_size(format >> (DEFERRED_SURFACE_CUSTOM_FORMAT_SHIFT + i * 3));
		}
	}

	uint offset = p_vertex * attribute_stride;

	vec4 color = vec4(1.0);
	if (bool(format & DEFERRED_SURFACE_HAS_COLOR)) {
		color = unpackUnorm4x8(deferred_attributes.data[offset >> 2]);
		offset += 4u;
	}
#if defined(COLOR_USED)
	color_attrib = color;
#endif

	vec2 uv = vec2(0.0);
	if (bool(format & DEFERRED_SURFACE_HAS_UV)) {
		uv = compressed ? deferred_unorm16x2(deferred_attributes.data[offset >> 2]) : vec2(uintBitsToFloat(deferred_attributes.data[offset >> 2]), uintBitsToFloat(deferred_attributes.data[(offset >> 2) + 1]));
		offset += uv_size;
	}
#ifdef UV_USED
	uv_attrib = uv;
#endif

	vec2 uv2 = vec2(0.0);
	if (bool(format & DEFERRED_SURFACE_HAS_UV2)) {
		uv2 = compressed ? deferred_unorm16x2(deferred_attributes.data[offset >> 2]) : vec2(uintBitsToFloat(deferred_attributes.data[offset >> 2]), uintBitsToFloat(deferred_attributes.data[(offset >> 2) + 1]));
		offset += uv_size;
	}
#if defined(UV2_USED) || defined(USE_LIGHTMAP)
	uv2_attrib = uv2;
#endif

	vec4 custom[4] = vec4[](vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
	for (uint i = 0; i < 4; i++) {
		if (bool(format & (DEFERRED_SURFACE_HAS_CUSTOM0 << i))) {
			uint custom_format = (format >> (DEFERRED_SURFACE_CUSTOM_FORMAT_SHIFT + i * 3)) & 7u;
			custom[i] = deferred_read_attribute(offset, custom_format);
			offset += deferred_custom_size(custom_format);
		}
	}
#if defined(CUSTOM0_USED)
	custom0_attrib = custom[0];
#endif
#if defined(CUSTOM1_USED)
	custom1_attrib = custom[1];
#endif
#if defined(CUSTOM2_USED)
	custom2_attrib = custom[2];
#endif
#if defined(CUSTOM3_USED)
	custom3_attrib = custom[3];
#endif
}

// Perspective-correct barycentrics of the pixel, computed in homogeneous clip space so that triangles
// crossing the near plane are handled correctly (no division by the vertex W is needed).
vec3 deferred_barycentrics(vec4 p_clip0, vec4 p_clip1, vec4 p_clip2, vec2 p_ndc, out float r_determinant) {
	vec3 c0 = p_clip0.xyw;
	vec3 c1 = p_clip1.xyw;
	vec3 c2 = p_clip2.xyw;
	vec3 p = vec3(p_ndc, 1.0);
	vec3 e = vec3(dot(cross(c1, c2), p), dot(cross(c2, c0), p), dot(cross(c0, c1), p));
	r_determinant = dot(c0, cross(c1, c2));
	float sum = e.x + e.y + e.z;
	return e / (abs(sum) > 1e-30 ? sum : 1e-30);
}

#define DEFERRED_INTERPOLATE(m_values, m_bary) ((m_values)[0] * (m_bary).x + (m_values)[1] * (m_bary).y + (m_values)[2] * (m_bary).z)

// Sets up all varyings (built-in and user ones) for the given triangle as seen from the current pixel.
// p_local is the instance relative to the batch, p_primitive the triangle index within the draw.
void deferred_setup_triangle(uint p_local, uint p_primitive) {
	// Position of the first index of the triangle.
	uint first_index = draw_call.deferred_index_offset + p_primitive * 3u;
	if (draw_call.meshlet_chunks != 0u) {
		// Meshlet batches have one ID per draw, and the triangles of each draw were copied to the meshlet index buffer.
		first_index = deferred_meshlet_commands.data[(draw_call.deferred_meshlet_command_base + p_local) * 5u + 2u] + p_primitive * 3u;
		p_local = (p_local % draw_call.meshlet_phase_stride) / draw_call.meshlet_chunks;
	}

	// Same as gl_InstanceIndex in the regular passes: the instance within the multimesh,
	// or the repeat within a group of instanced draws.
	uint instance_index = draw_call.instance_index;
	if (!sc_multimesh()) {
		instance_index += p_local;
	}
	instance_index_interp = instance_index;
	deferred_instance_index = int(p_local);

	vec4 clip[3];
	vec3 vertex_v[3];
#ifdef NORMAL_USED
	vec3 normal_v[3];
#endif
#if defined(COLOR_USED)
	vec4 color_v[3];
#endif
#ifdef UV_USED
	vec2 uv_v[3];
#endif
#if defined(UV2_USED) || defined(USE_LIGHTMAP)
	vec2 uv2_v[3];
#endif
#ifdef TANGENT_USED
	vec3 tangent_v[3];
	vec3 binormal_v[3];
#endif
#ifdef MOTION_VECTORS
	vec4 screen_position_v[3];
	vec4 prev_screen_position_v[3];
#endif

	vec3 compressed_aabb_position = instances.data[instance_index].compressed_aabb_position;
	vec3 compressed_aabb_size = instances.data[instance_index].compressed_aabb_size_pad;

	for (uint v = 0; v < 3; v++) {
		uint vertex_index = deferred_read_index(first_index + v);
		deferred_vertex_index = int(vertex_index);

		vec4 vertex_in;
		vec4 normal_in;
		deferred_load_vertex(vertex_index, vertex_in, normal_in);

		vec3 vertex;
#ifdef NORMAL_USED
		vec3 normal;
#endif
#if defined(NORMAL_USED) || defined(TANGENT_USED)
		vec3 tangent;
		vec3 binormal;
#endif
		_unpack_vertex_attributes(
				vertex_in,
				compressed_aabb_position,
				compressed_aabb_size,
#if defined(NORMAL_USED) || defined(TANGENT_USED)
				normal_in,
#ifdef NORMAL_USED
				normal,
#endif
				tangent,
				binormal,
#endif
				vertex);

		vec4 screen_pos;

#ifdef MOTION_VECTORS
		// Previous frame. Skinned meshes are not supported, so the previous vertex is the same.
		global_time = scene_data_block.prev_data.time;
		vertex_shader(vertex,
#ifdef NORMAL_USED
				normal,
#endif
#ifdef TANGENT_USED
				tangent,
				binormal,
#endif
				instance_index, draw_call.multimesh_motion_vectors_previous_offset, scene_data_block.prev_data, instances.data[instance_index].prev_transform,
#ifdef USE_DOUBLE_PRECISION
				instances.data[instance_index].prev_model_precision.xyz,
#endif
				screen_pos);
		prev_screen_position_v[v] = screen_pos;
#endif

		global_time = scene_data_block.data.time;
		vertex_shader(vertex,
#ifdef NORMAL_USED
				normal,
#endif
#ifdef TANGENT_USED
				tangent,
				binormal,
#endif
				instance_index, draw_call.multimesh_motion_vectors_current_offset, scene_data_block.data, instances.data[instance_index].transform,
#ifdef USE_DOUBLE_PRECISION
				instances.data[instance_index].model_precision.xyz,
#endif
				screen_pos);

		clip[v] = deferred_vertex_position;
		vertex_v[v] = vertex_interp;
#ifdef NORMAL_USED
		normal_v[v] = normal_interp;
#endif
#if defined(COLOR_USED)
		color_v[v] = color_interp;
#endif
#ifdef UV_USED
		uv_v[v] = uv_interp;
#endif
#if defined(UV2_USED) || defined(USE_LIGHTMAP)
		uv2_v[v] = uv2_interp;
#endif
#ifdef TANGENT_USED
		tangent_v[v] = tangent_interp;
		binormal_v[v] = binormal_interp;
#endif
#ifdef MOTION_VECTORS
		screen_position_v[v] = screen_pos;
#endif
		deferred_capture_user_varyings(v);
	}

	vec2 ndc = gl_FragCoord.xy * scene_data_block.data.screen_pixel_size * 2.0 - 1.0;
	float determinant;
	vec3 bary = deferred_barycentrics(clip[0], clip[1], clip[2], ndc, determinant);

	// Pipelines use a clockwise front face, which maps to a positive determinant.
	deferred_front_facing = determinant > 0.0;

	vec4 position = DEFERRED_INTERPOLATE(clip, bary);
	deferred_frag_coord = vec4(gl_FragCoord.xy, position.z / position.w, 1.0 / position.w);

	vertex_interp = DEFERRED_INTERPOLATE(vertex_v, bary);
#ifdef NORMAL_USED
	normal_interp = DEFERRED_INTERPOLATE(normal_v, bary);
#endif
#if defined(COLOR_USED)
	color_interp = DEFERRED_INTERPOLATE(color_v, bary);
#endif
#ifdef UV_USED
	uv_interp = DEFERRED_INTERPOLATE(uv_v, bary);
#endif
#if defined(UV2_USED) || defined(USE_LIGHTMAP)
	uv2_interp = DEFERRED_INTERPOLATE(uv2_v, bary);
#endif
#ifdef TANGENT_USED
	tangent_interp = DEFERRED_INTERPOLATE(tangent_v, bary);
	binormal_interp = DEFERRED_INTERPOLATE(binormal_v, bary);
#endif
#ifdef MOTION_VECTORS
	screen_position = DEFERRED_INTERPOLATE(screen_position_v, bary);
	prev_screen_position = DEFERRED_INTERPOLATE(prev_screen_position_v, bary);
#endif
	deferred_interpolate_user_varyings(bary);

#ifdef DEFERRED_ANALYTIC_DERIVATIVES
	// The same triangle at the next pixel to the right and below, which the material code takes derivatives from.
	vec2 ndc_step = 2.0 * scene_data_block.data.screen_pixel_size;
	float shifted_determinant;
	vec3 bary_x = deferred_barycentrics(clip[0], clip[1], clip[2], ndc + vec2(ndc_step.x, 0.0), shifted_determinant);
	vec3 bary_y = deferred_barycentrics(clip[0], clip[1], clip[2], ndc + vec2(0.0, ndc_step.y), shifted_determinant);
	vec4 position_x = DEFERRED_INTERPOLATE(clip, bary_x);
	vec4 position_y = DEFERRED_INTERPOLATE(clip, bary_y);
	deferred_frag_coord_dsx = vec4(gl_FragCoord.xy + vec2(1.0, 0.0), position_x.z / position_x.w, 1.0 / position_x.w);
	deferred_frag_coord_dsy = vec4(gl_FragCoord.xy + vec2(0.0, 1.0), position_y.z / position_y.w, 1.0 / position_y.w);

	vertex_interp_dsx = DEFERRED_INTERPOLATE(vertex_v, bary_x);
	vertex_interp_dsy = DEFERRED_INTERPOLATE(vertex_v, bary_y);
#ifdef NORMAL_USED
	normal_interp_dsx = DEFERRED_INTERPOLATE(normal_v, bary_x);
	normal_interp_dsy = DEFERRED_INTERPOLATE(normal_v, bary_y);
#endif
#if defined(COLOR_USED)
	color_interp_dsx = DEFERRED_INTERPOLATE(color_v, bary_x);
	color_interp_dsy = DEFERRED_INTERPOLATE(color_v, bary_y);
#endif
#ifdef UV_USED
	uv_interp_dsx = DEFERRED_INTERPOLATE(uv_v, bary_x);
	uv_interp_dsy = DEFERRED_INTERPOLATE(uv_v, bary_y);
#endif
#if defined(UV2_USED) || defined(USE_LIGHTMAP)
	uv2_interp_dsx = DEFERRED_INTERPOLATE(uv2_v, bary_x);
	uv2_interp_dsy = DEFERRED_INTERPOLATE(uv2_v, bary_y);
#endif
#ifdef TANGENT_USED
	tangent_interp_dsx = DEFERRED_INTERPOLATE(tangent_v, bary_x);
	tangent_interp_dsy = DEFERRED_INTERPOLATE(tangent_v, bary_y);
	binormal_interp_dsx = DEFERRED_INTERPOLATE(binormal_v, bary_x);
	binormal_interp_dsy = DEFERRED_INTERPOLATE(binormal_v, bary_y);
#endif
	deferred_interpolate_user_varyings_shifted(bary_x, bary_y);
#endif

	global_time = scene_data_block.data.time;
}
