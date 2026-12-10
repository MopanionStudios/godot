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

void initialize_meshoptimizer_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SERVERS) {
		// Before the renderer is created, it checks whether meshes can be split into meshlets.
		MeshletBuilder::build_func = _build_meshlets;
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
