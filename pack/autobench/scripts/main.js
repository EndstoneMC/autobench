import { system, world } from "@minecraft/server";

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
  for (const player of world.getAllPlayers()) {
    const { x, y, z } = player.location;
    console.log(`autobench player ${first + deltas.length} ${x.toFixed(2)} ${y.toFixed(2)} ${z.toFixed(2)} ${player.name}`);
  }
  first = undefined;
  deltas = [];
}, 1);
