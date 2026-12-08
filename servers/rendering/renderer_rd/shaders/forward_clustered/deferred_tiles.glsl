#[compute]

#version 450

#VERSION_DEFINES

// Deferred texturing: lists the 8x8 pixel tiles where each resolve batch is visible, so that the resolve of a batch
// only draws those tiles. Three passes:
//  MODE_COUNT:   counts the tiles of each batch.
//  MODE_OFFSETS: turns the counts into the indirect draw arguments of each batch (one quad per tile, starting at
//                the offset of the batch in the tile list), and resets the counts to use them as cursors.
//  MODE_FILL:    writes the tiles of each batch to the tile list.
// The visibility pass writes the batch of each pixel (plus one, zero is empty): its first render list element.

#define TILE_SIZE 8
#define DRAW_ARGS_STRIDE 8u // Must match DEFERRED_DRAW_ARGS_STRIDE in render_forward_clustered.h.

#ifdef MODE_OFFSETS
#define GROUP_SIZE 256
layout(local_size_x = GROUP_SIZE, local_size_y = 1, local_size_z = 1) in;
#else
layout(local_size_x = TILE_SIZE, local_size_y = TILE_SIZE, local_size_z = 1) in;
#endif

// Each pass only declares what it uses: the renderer binds exactly these.
#if defined(MODE_COUNT) || defined(MODE_FILL)
layout(set = 0, binding = 0) uniform usampler2D batch_buffer;
#endif

layout(set = 0, binding = 1, std430) restrict buffer Counts {
	uint data[];
}
counts;

#if defined(MODE_OFFSETS) || defined(MODE_FILL)
// Per batch, DRAW_ARGS_STRIDE uints: the indirect draw arguments (vertex count 6, instance count = tiles, first vertex
// 0, first instance 0), then the offset of its tiles in the tile list. The resolve reads the offset from here, because
// the instance index doesn't include the first instance on every platform.
layout(set = 0, binding = 2, std430) restrict buffer DrawArgs {
	uint data[];
}
args;
#endif

#ifdef MODE_FILL
// Per batch, from its offset: tile x | tile y << 16.
layout(set = 0, binding = 3, std430) restrict writeonly buffer Tiles {
	uint data[];
}
tiles;
#endif

layout(push_constant, std430) uniform Params {
	ivec2 size;
	uint batch_count;
	uint pad;
}
params;

#ifdef MODE_OFFSETS

shared uint scan[GROUP_SIZE];

void main() {
	uint lane = gl_LocalInvocationID.x;
	uint total = 0u;
	for (uint base = 0u; base < params.batch_count; base += GROUP_SIZE) {
		uint index = base + lane;
		uint count = index < params.batch_count ? counts.data[index] : 0u;
		scan[lane] = count;
		barrier();
		// Inclusive prefix sum.
		for (uint step = 1u; step < GROUP_SIZE; step <<= 1u) {
			uint add = lane >= step ? scan[lane - step] : 0u;
			barrier();
			scan[lane] += add;
			barrier();
		}
		if (index < params.batch_count) {
			uint at = index * DRAW_ARGS_STRIDE;
			args.data[at + 0u] = 6u;
			args.data[at + 1u] = count;
			args.data[at + 2u] = 0u;
			args.data[at + 3u] = 0u;
			args.data[at + 4u] = total + scan[lane] - count;
			counts.data[index] = 0u;
		}
		total += scan[GROUP_SIZE - 1u];
		barrier();
	}
}

#else // MODE_COUNT or MODE_FILL

#define TABLE_SIZE (TILE_SIZE * TILE_SIZE)

// The batches of the tile, as a hash table (0 is empty).
shared uint table[TABLE_SIZE];

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	uint lane = gl_LocalInvocationIndex;
	uint key = all(lessThan(pixel, params.size)) ? texelFetch(batch_buffer, pixel, 0).x : 0u;
	table[lane] = 0u;
	barrier();

	// One lane per distinct batch of the tile does the work: the one that adds it to the table.
	if (key == 0u || key > params.batch_count) {
		return;
	}
	uint entry = (key * 2654435761u) >> 26u; // 0 to 63.
	for (uint i = 0u; i < TABLE_SIZE; i++) {
		uint previous = atomicCompSwap(table[entry], 0u, key);
		if (previous == key) {
			return; // Another lane has it.
		}
		if (previous == 0u) {
			break;
		}
		entry = (entry + 1u) % TABLE_SIZE;
	}

	uint batch = key - 1u;
#ifdef MODE_COUNT
	atomicAdd(counts.data[batch], 1u);
#else
	uint slot = atomicAdd(counts.data[batch], 1u);
	uvec2 tile = gl_WorkGroupID.xy;
	tiles.data[args.data[batch * DRAW_ARGS_STRIDE + 4u] + slot] = tile.x | (tile.y << 16u);
#endif
}

#endif
