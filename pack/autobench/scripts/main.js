import { system } from "@minecraft/server";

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
