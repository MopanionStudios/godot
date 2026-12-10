// Virtual shadow maps (directional lights): a clipmap of levels around the camera, each twice the size of the previous
// one, of VSM_PAGES x VSM_PAGES pages of VSM_PAGE_SIZE x VSM_PAGE_SIZE texels. Only the pages the camera sees have
// memory (a page of the physical pool) and they keep their content until something in them changes. Each texel holds
// the height (toward the light) of the nearest shadow caster, so pages drawn in different frames agree.
// See RendererRD::VirtualShadowMaps.
//
// This file has the constants and the parameter block; virtual_shadow_maps_functions_inc.glsl the functions, which
// read the parameters as VSM_PARAMS (the includer #defines it).

#define VSM_PAGE_SIZE 128
#define VSM_PAGE_SHIFT 7
#define VSM_PAGES 32
#define VSM_MAX_LEVELS 16

// The page table has two halves: the static layer (casters that don't move, rendered when something changes) and,
// after VSM_SLOT_COUNT entries, the dynamic layer (casters that move or animate near the camera, rendered every
// frame). The shadow at a texel comes from the nearest caster of both.
#define VSM_SLOT_COUNT (VSM_MAX_LEVELS * VSM_PAGES * VSM_PAGES)

#define VSM_PAGE_PHYS_MASK 0xFFFFu
#define VSM_PAGE_VALID (1u << 16) // Has content: can be sampled.
#define VSM_PAGE_RENDER (1u << 17) // Rendered this frame.

struct VSMParams {
	vec4 light_x; // xyz: light space x axis. w: size of a page of level 0 (world units).
	vec4 light_y; // xyz: light space y axis. w: shadow max distance.
	vec4 light_up; // xyz: toward the light. w: distance from the camera up to which level 0 is used.
	vec4 anchor; // xyz: world origin of light space. w: level bias.
	vec4 camera; // xyz: camera position. w: level count.
	ivec4 level_origin[VSM_MAX_LEVELS]; // xy: page coordinates of the first page of each level's window.
	uvec4 pool; // x: pool width in pages. y: frame.
};
