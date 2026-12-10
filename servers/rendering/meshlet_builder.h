/**************************************************************************/
/*  meshlet_builder.h                                                     */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#pragma once

#include "core/templates/local_vector.h"

#include <cstdint>

// Splits triangle lists into meshlets: small clusters of triangles that are culled together on the GPU.
// Implemented by the meshoptimizer module, the renderer can't depend on modules directly.
class MeshletBuilder {
public:
	struct Meshlet {
		// Bounding sphere, in mesh space.
		float center[3] = {};
		float radius = 0.0;
		// Normal cone for backface culling, quantized conservatively. A cutoff of 127 means the cone can't be culled.
		// The axis is oriented for Godot's clockwise front faces.
		int8_t cone_axis[3] = {};
		int8_t cone_cutoff = 127;
		// Range of the meshlet's triangles in the reordered index array.
		uint32_t first_index = 0;
		uint32_t index_count = 0;
	};

	// Reorders the triangles of p_indices (a triangle list) so that each meshlet is a contiguous range, and
	// returns the meshlets. p_positions are tightly packed float3 positions.
	typedef void (*BuildFunc)(uint32_t *p_indices, uint32_t p_index_count, const float *p_positions, uint32_t p_vertex_count, uint32_t p_max_vertices, uint32_t p_max_triangles, LocalVector<Meshlet> &r_meshlets);

	static BuildFunc build_func;

	static bool is_available() { return build_func != nullptr; }
};
