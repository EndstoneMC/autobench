import { system, world } from "@minecraft/server";

const CHUNK_BLOCKS = 16;
const MARKER = "minecraft:stone";
const PREGEN_AREA = "autobench:pregen";

let first;
let start;
let last;
let deltas = [];

system.runInterval(() => {
  const now = Date.now();
  if (first === undefined) {
    first = system.currentTick;
    start = now;
  } else {
    deltas.push(now - last);
  }
  last = now;
  if (now - start < 1000) return;
  console.log(`autobench ticks ${first} ${start} ${deltas.join(" ")}`);
  first = undefined;
  deltas = [];
}, 1);

function spawnChunk() {
  const { x, z } = world.getDefaultSpawnLocation();
  return [Math.floor(x / CHUNK_BLOCKS), Math.floor(z / CHUNK_BLOCKS)];
}

function area(dimension, [x0, z0], [x1, z1]) {
  return {
    dimension,
    from: { x: x0 * CHUNK_BLOCKS, y: 0, z: z0 * CHUNK_BLOCKS },
    to: { x: x1 * CHUNK_BLOCKS + CHUNK_BLOCKS - 1, y: 0, z: z1 * CHUNK_BLOCKS + CHUNK_BLOCKS - 1 },
  };
}

// Sets and restores one block in every chunk within `radius` of the spawn chunk, so the server saves each one.
async function pregen({ radius }) {
  const dimension = world.getDimension("overworld");
  const manager = world.tickingAreaManager;
  const [sx, sz] = spawnChunk();
  const side = Math.floor(Math.sqrt(manager.maxChunkCount));
  const y = dimension.heightRange.min;
  for (let x0 = -radius; x0 <= radius; x0 += side) {
    for (let z0 = -radius; z0 <= radius; z0 += side) {
      const [x1, z1] = [Math.min(x0 + side - 1, radius), Math.min(z0 + side - 1, radius)];
      await manager.createTickingArea(PREGEN_AREA, area(dimension, [sx + x0, sz + z0], [sx + x1, sz + z1]));
      for (let dx = x0; dx <= x1; dx++) {
        for (let dz = z0; dz <= z1; dz++) {
          if (dx * dx + dz * dz > radius * radius) continue;
          const block = dimension.getBlock({ x: (sx + dx) * CHUNK_BLOCKS, y, z: (sz + dz) * CHUNK_BLOCKS });
          const permutation = block.permutation;
          block.setType(MARKER);
          block.setPermutation(permutation);
        }
      }
      manager.removeTickingArea(PREGEN_AREA);
    }
  }
  console.log("autobench pregen done");
}

system.afterEvents.scriptEventReceive.subscribe(({ id, message }) => {
  if (id === "autobench:pregen") pregen(JSON.parse(message));
});
