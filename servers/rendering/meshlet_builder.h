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

	// A cluster of a cluster LOD hierarchy (like Nanite): the meshlets of the full mesh (level 0), then, level after level,
	// groups of neighbor clusters simplified to about half their triangles (with the vertices they share with other groups
	// locked, so groups simplified on their own still meet), split into new clusters.
	// A cluster is drawn when its own simplification error (that of the group it was made from) is small enough on screen,
	// and the error of the group it belongs to (simplified into its parents) isn't: as both use the bounds and error of the
	// same group, either all the clusters of a group are drawn or all the clusters made from it, without cracks.
	struct ClusterLOD {
		Meshlet meshlet; // first_index is in r_indices.
		// The group this cluster was made from: bounds and simplification error (0 for level 0, mesh space).
		float lod_center[3] = {};
		float lod_radius = 0.0;
		float lod_error = 0.0;
		// The group this cluster belongs to, which is simplified into coarser clusters (FLT_MAX error if it's not).
		float parent_center[3] = {};
		float parent_radius = 0.0;
		float parent_error = 0.0;
		uint32_t level = 0;
	};

	// Builds the hierarchy of a triangle list. r_indices starts with p_indices reordered into the level 0 clusters (as
	// BuildFunc does, same size), followed by the indices of the coarser clusters; r_clusters starts with the level 0
	// clusters. p_attributes (p_attribute_count floats per vertex, can be null) guide the simplification.
	typedef void (*BuildClusterLODFunc)(const uint32_t *p_indices, uint32_t p_index_count, const float *p_positions, uint32_t p_vertex_count, const float *p_attributes, const float *p_attribute_weights, uint32_t p_attribute_count, uint32_t p_max_vertices, uint32_t p_max_triangles, LocalVector<uint32_t> &r_indices, LocalVector<ClusterLOD> &r_clusters);

	static BuildClusterLODFunc build_cluster_lod_func;

	static bool is_available() { return build_func != nullptr; }
};
