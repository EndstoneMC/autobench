import { system, world } from "@minecraft/server";

const CHUNK_BLOCKS = 16;
const MARKER = "minecraft:stone";
const FNV_OFFSET = 2166136261;
const FNV_PRIME = 16777619;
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

function fnv(hash, text) {
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), FNV_PRIME) >>> 0;
  return hash;
}

function hex(hash) {
  return hash.toString(16).padStart(8, "0");
}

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

// Each sample chunk's hash over its columns' topmost block and height, after loading the samples, offsets from spawn.
async function digest(samples) {
  const dimension = world.getDimension("overworld");
  const manager = world.tickingAreaManager;
  const [sx, sz] = spawnChunk();
  const chunks = samples.map(([dx, dz]) => [sx + dx, sz + dz]);
  const ids = chunks.map(([x, z]) => `autobench:digest_${x}_${z}`);
  await Promise.all(chunks.map((chunk, i) => manager.createTickingArea(ids[i], area(dimension, chunk, chunk))));
  const hashes = chunks.map(([cx, cz]) => {
    let hash = FNV_OFFSET;
    for (let x = cx * CHUNK_BLOCKS; x < (cx + 1) * CHUNK_BLOCKS; x++) {
      for (let z = cz * CHUNK_BLOCKS; z < (cz + 1) * CHUNK_BLOCKS; z++) {
        const top = dimension.getTopmostBlock({ x, z });
        hash = fnv(hash, `${top.typeId} ${top.y};`);
      }
    }
    return hex(hash);
  });
  ids.forEach((id) => manager.removeTickingArea(id));
  console.log(`autobench digest ${hashes.join(" ")}`);
}

// Sets and restores one block in every chunk within `radius` of the spawn chunk, so the server saves each one.
async function pregen({ radius, samples }) {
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
  await digest(samples);
}

const placed = [];

// Spawns each mob on the topmost block at its (x, z) offset from the player.
function place(player, { mob, at }) {
  const { dimension } = player;
  const [px, pz] = [Math.floor(player.location.x), Math.floor(player.location.z)];
  for (const [dx, dz] of at) {
    const [x, z] = [px + dx, pz + dz];
    const y = dimension.getTopmostBlock({ x, z }).y + 1;
    dimension.spawnEntity(mob, { x: x + 0.5, y, z: z + 0.5 });
    placed.push(`${mob} ${x} ${y} ${z}`);
  }
}

function census() {
  console.log(`autobench census ${placed.length} ${hex(fnv(FNV_OFFSET, placed.sort().join(";")))}`);
}

const handlers = {
  "autobench:pregen": ({ message }) => pregen(JSON.parse(message)),
  "autobench:digest": ({ message }) => digest(JSON.parse(message).samples),
  "autobench:mobs": ({ sourceEntity, message }) => place(sourceEntity, JSON.parse(message)),
  "autobench:census": census,
};

system.afterEvents.scriptEventReceive.subscribe((event) => handlers[event.id]?.(event));
