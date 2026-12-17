import { system, world } from "@minecraft/server";

const CHUNK_BLOCKS = 16;
const MARKER = "minecraft:stone";
const PREGEN = "autobench:pregen";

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

function area(dimension, [x0, z0], [x1, z1]) {
  return {
    dimension,
    from: { x: x0 * CHUNK_BLOCKS, y: 0, z: z0 * CHUNK_BLOCKS },
    to: { x: x1 * CHUNK_BLOCKS + CHUNK_BLOCKS - 1, y: 0, z: z1 * CHUNK_BLOCKS + CHUNK_BLOCKS - 1 },
  };
}

function surface(dimension, cx, cz) {
  const heights = [];
  for (let x = cx * CHUNK_BLOCKS; x < (cx + 1) * CHUNK_BLOCKS; x++) {
    for (let z = cz * CHUNK_BLOCKS; z < (cz + 1) * CHUNK_BLOCKS; z++) {
      heights.push(dimension.getTopmostBlock({ x, z }).y);
    }
  }
  return heights;
}

// Sets and restores one block in every chunk within `radius` of chunk (0, 0), so the server saves each one, and
// logs the chunk's surface heights.
async function pregen({ radius }) {
  const dimension = world.getDimension("overworld");
  await world.tickingAreaManager.createTickingArea(PREGEN, area(dimension, [-radius, -radius], [radius, radius]));
  const y = dimension.heightRange.min;
  for (let dx = -radius; dx <= radius; dx++) {
    for (let dz = -radius; dz <= radius; dz++) {
      if (dx * dx + dz * dz > radius * radius) continue;
      const block = dimension.getBlock({ x: dx * CHUNK_BLOCKS, y, z: dz * CHUNK_BLOCKS });
      const permutation = block.permutation;
      block.setType(MARKER);
      block.setPermutation(permutation);
      console.log(`autobench surface ${dx} ${dz} ${surface(dimension, dx, dz).join(" ")}`);
    }
  }
  console.log("autobench pregen done");
}

system.afterEvents.scriptEventReceive.subscribe(({ id, message }) => {
  if (id !== PREGEN) return;
  pregen(JSON.parse(message)).catch((error) => console.log(`autobench pregen failed: ${error}`));
});
