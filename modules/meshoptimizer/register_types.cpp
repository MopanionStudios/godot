/**************************************************************************/
/*  register_types.cpp                                                    */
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

#include "register_types.h"

#include "scene/resources/surface_tool.h"
#include "servers/rendering/meshlet_builder.h"

#include <thirdparty/meshoptimizer/meshoptimizer.h>

#include <cfloat>

static void _build_meshlets(uint32_t *p_indices, uint32_t p_index_count, const float *p_positions, uint32_t p_vertex_count, uint32_t p_max_vertices, uint32_t p_max_triangles, LocalVector<MeshletBuilder::Meshlet> &r_meshlets) {
	r_meshlets.clear();
	if (p_index_count < 3) {
		return;
	}

	const size_t max_meshlets = meshopt_buildMeshletsBound(p_index_count, p_max_vertices, p_max_triangles);
	LocalVector<meshopt_Meshlet> meshlets;
	LocalVector<unsigned int> meshlet_vertices;
	LocalVector<unsigned char> meshlet_triangles;
	meshlets.resize(max_meshlets);
	meshlet_vertices.resize(p_index_count);
	meshlet_triangles.resize(p_index_count);

	// The cone weight favors meshlets whose triangles face the same way, so more of them can be backface culled.
	const size_t meshlet_count = meshopt_buildMeshlets(meshlets.ptr(), meshlet_vertices.ptr(), meshlet_triangles.ptr(), p_indices, p_index_count, p_positions, p_vertex_count, sizeof(float) * 3, p_max_vertices, p_max_triangles, 0.25f);

	r_meshlets.resize(meshlet_count);
	uint32_t write = 0;
	for (size_t i = 0; i < meshlet_count; i++) {
		// Not optimized with meshopt_optimizeMeshlet(): it rotates the vertices of triangles, which changes which vertex
		// provokes flat varyings and can change the rounding of interpolated values.
		const meshopt_Meshlet &m = meshlets[i];

		const meshopt_Bounds bounds = meshopt_computeMeshletBounds(&meshlet_vertices[m.vertex_offset], &meshlet_triangles[m.triangle_offset], m.triangle_count, p_positions, p_vertex_count, sizeof(float) * 3);

		MeshletBuilder::Meshlet &out = r_meshlets[i];
		out.center[0] = bounds.center[0];
		out.center[1] = bounds.center[1];
		out.center[2] = bounds.center[2];
		out.radius = bounds.radius;
		// meshoptimizer assumes counter-clockwise front faces, Godot uses clockwise ones: flip the cone.
		out.cone_axis[0] = int8_t(-bounds.cone_axis_s8[0]);
		out.cone_axis[1] = int8_t(-bounds.cone_axis_s8[1]);
		out.cone_axis[2] = int8_t(-bounds.cone_axis_s8[2]);
		out.cone_cutoff = bounds.cone_cutoff_s8;
		out.first_index = write;
		out.index_count = m.triangle_count * 3;

		for (uint32_t t = 0; t < m.triangle_count * 3; t++) {
			p_indices[write++] = meshlet_vertices[m.vertex_offset + meshlet_triangles[m.triangle_offset + t]];
		}
	}
	// Triangles that reference the same vertex twice are dropped by the builder: they never cover any pixel,
	// pad the index array with degenerate triangles so its size doesn't change.
	for (uint32_t i = write; i < p_index_count; i++) {
		p_indices[i] = p_indices[0];
	}
}

// Clusters per group simplified together: larger groups simplify better (fewer locked borders), smaller ones give finer
// transitions between levels.
static constexpr uint32_t CLUSTER_LOD_GROUP_SIZE = 8;
// A group that can't lose at least this much of its triangles stays as it is (the coarsest version of its part).
static constexpr float CLUSTER_LOD_MIN_REDUCTION = 0.85f;
static constexpr uint32_t CLUSTER_LOD_MAX_LEVELS = 32;

static void _build_cluster_lod(const uint32_t *p_indices, uint32_t p_index_count, const float *p_positions, uint32_t p_vertex_count, const float *p_attributes, const float *p_attribute_weights, uint32_t p_attribute_count, uint32_t p_max_vertices, uint32_t p_max_triangles, LocalVector<uint32_t> &r_indices, LocalVector<MeshletBuilder::ClusterLOD> &r_clusters) {
	r_indices.clear();
	r_clusters.clear();
	if (p_index_count < 3) {
		return;
	}

	// Level 0: the meshlets of the full mesh.
	r_indices.resize(p_index_count);
	memcpy(r_indices.ptr(), p_indices, p_index_count * sizeof(uint32_t));
	LocalVector<MeshletBuilder::Meshlet> split;
	_build_meshlets(r_indices.ptr(), p_index_count - p_index_count % 3, p_positions, p_vertex_count, p_max_vertices, p_max_triangles, split);
	r_clusters.resize(split.size());
	for (uint32_t i = 0; i < split.size(); i++) {
		MeshletBuilder::ClusterLOD &c = r_clusters[i];
		c.meshlet = split[i];
		for (int k = 0; k < 3; k++) {
			c.lod_center[k] = split[i].center[k];
			c.parent_center[k] = split[i].center[k];
		}
		c.lod_radius = split[i].radius;
		c.parent_radius = split[i].radius;
		c.lod_error = 0.0f;
		c.parent_error = FLT_MAX;
		c.level = 0;
	}
	if (r_clusters.size() < 2) {
		return;
	}

	// Vertices at the same position (split by seams) are the same for grouping and locking.
	LocalVector<uint32_t> position_remap;
	position_remap.resize(p_vertex_count);
	meshopt_generatePositionRemap(position_remap.ptr(), p_positions, p_vertex_count, sizeof(float) * 3);

	// Meshes made of separate small pieces (such as foliage cards or leaves, with more positions than triangles) can't be
	// simplified without removing pieces: they keep only level 0.
	{
		uint32_t positions = 0;
		for (uint32_t i = 0; i < p_vertex_count; i++) {
			positions += position_remap[i] == i ? 1 : 0;
		}
		if (positions > p_index_count / 3) {
			return;
		}
	}

	LocalVector<uint32_t> pending;
	pending.resize(r_clusters.size());
	for (uint32_t i = 0; i < pending.size(); i++) {
		pending[i] = i;
	}

	LocalVector<uint32_t> vertex_group;
	LocalVector<uint8_t> shared;
	LocalVector<unsigned char> vertex_lock;
	vertex_group.resize(p_vertex_count);
	shared.resize(p_vertex_count);
	vertex_lock.resize(p_vertex_count);
	LocalVector<uint32_t> cluster_vertices;
	LocalVector<uint32_t> cluster_vertex_counts;
	LocalVector<uint32_t> partition;
	LocalVector<LocalVector<uint32_t>> groups;
	LocalVector<uint32_t> merged;
	LocalVector<uint32_t> simplified;
	LocalVector<float> sphere_centers;
	LocalVector<float> sphere_radii;
	LocalVector<uint32_t> next;
	LocalVector<uint32_t> unique;

	const unsigned int options = meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute | (p_attribute_count ? meshopt_SimplifyErrorClamped : 0u);

	for (uint32_t level = 1; pending.size() > 1 && level < CLUSTER_LOD_MAX_LEVELS; level++) {
		// Group neighbor clusters (sharing vertices, or close).
		cluster_vertices.clear();
		cluster_vertex_counts.clear();
		for (uint32_t c : pending) {
			const MeshletBuilder::Meshlet &m = r_clusters[c].meshlet;
			unique.clear();
			for (uint32_t i = 0; i < m.index_count; i++) {
				unique.push_back(position_remap[r_indices[m.first_index + i]]);
			}
			unique.sort();
			uint32_t written = 0;
			for (uint32_t i = 0; i < unique.size(); i++) {
				if (i == 0 || unique[i] != unique[i - 1]) {
					cluster_vertices.push_back(unique[i]);
					written++;
				}
			}
			cluster_vertex_counts.push_back(written);
		}
		partition.resize(pending.size());
		const size_t group_count = meshopt_partitionClusters(partition.ptr(), cluster_vertices.ptr(), cluster_vertices.size(), cluster_vertex_counts.ptr(), pending.size(), p_positions, p_vertex_count, sizeof(float) * 3, CLUSTER_LOD_GROUP_SIZE);
		groups.clear();
		groups.resize(group_count);
		for (uint32_t i = 0; i < pending.size(); i++) {
			groups[partition[i]].push_back(pending[i]);
		}

		// Lock the vertices that groups share, so the groups (simplified on their own) still meet.
		for (uint32_t v = 0; v < p_vertex_count; v++) {
			vertex_group[v] = UINT32_MAX;
			shared[v] = 0;
		}
		for (uint32_t g = 0; g < groups.size(); g++) {
			for (uint32_t c : groups[g]) {
				const MeshletBuilder::Meshlet &m = r_clusters[c].meshlet;
				for (uint32_t i = 0; i < m.index_count; i++) {
					const uint32_t v = position_remap[r_indices[m.first_index + i]];
					if (vertex_group[v] == UINT32_MAX) {
						vertex_group[v] = g;
					} else if (vertex_group[v] != g) {
						shared[v] = 1;
					}
				}
			}
		}
		for (uint32_t v = 0; v < p_vertex_count; v++) {
			vertex_lock[v] = shared[position_remap[v]] ? meshopt_SimplifyVertex_Lock : 0;
		}

		next.clear();
		uint32_t level_indices = 0;
		uint32_t next_indices = 0;
		for (const LocalVector<uint32_t> &group : groups) {
			if (group.is_empty()) {
				continue;
			}
			merged.clear();
			float child_error = 0.0f;
			sphere_centers.clear();
			sphere_radii.clear();
			for (uint32_t c : group) {
				const MeshletBuilder::ClusterLOD &cl = r_clusters[c];
				for (uint32_t i = 0; i < cl.meshlet.index_count; i++) {
					merged.push_back(r_indices[cl.meshlet.first_index + i]);
				}
				child_error = MAX(child_error, cl.lod_error);
				sphere_centers.push_back(cl.lod_center[0]);
				sphere_centers.push_back(cl.lod_center[1]);
				sphere_centers.push_back(cl.lod_center[2]);
				sphere_radii.push_back(cl.lod_radius);
			}

			level_indices += merged.size();
			const size_t target = MAX(size_t((merged.size() / 3) / 2) * 3, size_t(3));
			simplified.resize(merged.size());
			float error = 0.0f;
			const size_t count = meshopt_simplifyWithAttributes(simplified.ptr(), merged.ptr(), merged.size(), p_positions, p_vertex_count, sizeof(float) * 3, p_attributes, sizeof(float) * p_attribute_count, p_attribute_weights, p_attribute_count, vertex_lock.ptr(), target, FLT_MAX, options, &error);
			if (count == 0 || float(count) > float(merged.size()) * CLUSTER_LOD_MIN_REDUCTION) {
				next_indices += merged.size();
				continue; // Its clusters stay the coarsest version of this part of the mesh.
			}
			next_indices += count;

			// The bounds of the group enclose those of its clusters and its error is larger, so that from anywhere, a group
			// looks coarser on screen than the groups its clusters were made from.
			const meshopt_Bounds bounds = meshopt_computeSphereBounds(sphere_centers.ptr(), group.size(), sizeof(float) * 3, sphere_radii.ptr(), sizeof(float));
			const float group_error = child_error + error;
			for (uint32_t c : group) {
				MeshletBuilder::ClusterLOD &cl = r_clusters[c];
				for (int k = 0; k < 3; k++) {
					cl.parent_center[k] = bounds.center[k];
				}
				cl.parent_radius = bounds.radius;
				cl.parent_error = group_error;
			}

			_build_meshlets(simplified.ptr(), count, p_positions, p_vertex_count, p_max_vertices, p_max_triangles, split);
			for (const MeshletBuilder::Meshlet &m : split) {
				MeshletBuilder::ClusterLOD cl;
				cl.meshlet = m;
				cl.meshlet.first_index = r_indices.size();
				for (uint32_t i = 0; i < m.index_count; i++) {
					r_indices.push_back(simplified[m.first_index + i]);
				}
				for (int k = 0; k < 3; k++) {
					cl.lod_center[k] = bounds.center[k];
					cl.parent_center[k] = bounds.center[k];
				}
				cl.lod_radius = bounds.radius;
				cl.parent_radius = bounds.radius;
				cl.lod_error = group_error;
				cl.parent_error = FLT_MAX;
				cl.level = level;
				next.push_back(r_clusters.size());
				r_clusters.push_back(cl);
			}
		}
		pending = next;
		if (float(next_indices) > float(level_indices) * 0.9f) {
			break; // Coarser levels wouldn't be any smaller.
		}
	}
}

void initialize_meshoptimizer_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SERVERS) {
		// Before the renderer is created, it checks whether meshes can be split into meshlets.
		MeshletBuilder::build_func = _build_meshlets;
		MeshletBuilder::build_cluster_lod_func = _build_cluster_lod;
		return;
	}
	if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
		return;
	}

	SurfaceTool::optimize_vertex_cache_func = meshopt_optimizeVertexCache;
	SurfaceTool::optimize_vertex_fetch_remap_func = meshopt_optimizeVertexFetchRemap;
	SurfaceTool::simplify_func = meshopt_simplify;
	SurfaceTool::simplify_with_attrib_func = meshopt_simplifyWithAttributes;
	SurfaceTool::simplify_scale_func = meshopt_simplifyScale;
	SurfaceTool::generate_remap_func = meshopt_generateVertexRemap;
	SurfaceTool::remap_vertex_func = meshopt_remapVertexBuffer;
	SurfaceTool::remap_index_func = meshopt_remapIndexBuffer;
	SurfaceTool::generate_tangents_func = meshopt_generateTangents;
}

void uninitialize_meshoptimizer_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SERVERS) {
		MeshletBuilder::build_func = nullptr;
		MeshletBuilder::build_cluster_lod_func = nullptr;
		return;
	}
	if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
		return;
	}

	SurfaceTool::optimize_vertex_cache_func = nullptr;
	SurfaceTool::optimize_vertex_fetch_remap_func = nullptr;
	SurfaceTool::simplify_func = nullptr;
	SurfaceTool::simplify_scale_func = nullptr;
	SurfaceTool::simplify_with_attrib_func = nullptr;
	SurfaceTool::generate_remap_func = nullptr;
	SurfaceTool::remap_vertex_func = nullptr;
	SurfaceTool::remap_index_func = nullptr;
	SurfaceTool::generate_tangents_func = nullptr;
}
