// Independent, bounded walk of the V2 Wasm code section. V8 checks the
// original and each mutation. Never search for opcode bytes in immediates.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";

function storeLoops(binary) {
  let pos = 8;
  const byte = () => {
    if (pos >= binary.length) throw Error("truncated Wasm");
    return binary[pos++];
  };
  const leb = () => {
    let n = 0;
    for (let i = 0; i < 10; i++) {
      const b = byte();
      n += (b & 127) * 2 ** (7 * i);
      if (b < 128) return n;
    }
    throw Error("unterminated LEB");
  };
  const loops = [];
  while (pos < binary.length) {
    const section = byte(), length = leb(), end = pos + length;
    if (section !== 10) {
      pos = end;
      continue;
    }
    for (let bodies = leb(); bodies; bodies--) {
      const size = leb(), stop = pos + size;
      for (let n = leb(); n; n--) { leb(); byte(); }
      const stack = [];
      while (pos < stop) {
        const start = pos, op = byte();
        if ([2, 3, 4].includes(op)) {
          if (byte() !== 0x40) throw Error("unsupported block signature");
          if (op === 3) {
            const loop = {start, stores: [], alu: []};
            loops.push(loop);
            stack.push(loop);
          } else stack.push(stack.at(-1));
        } else if (op === 11) {
          stack.pop();
        } else if ([12, 13, 32, 33, 34, 65, 66].includes(op)) {
          leb();
        } else if (op >= 0x28 && op <= 0x3e) {
          leb(); leb();
        } else if (op === 0xfd) {
          const kind = leb();
          if (kind === 0 || kind === 11) {
            leb(); leb();
            if (kind === 11) stack.at(-1)?.stores.push([start, pos]);
          } else if (kind === 12) {
            pos += 16;
          } else if ([0x4e, 0x50, 0x51, 0xae, 0xb1, 0xb5].includes(kind)) {
            stack.at(-1)?.alu.push([start + 1, kind]);
          } else if (![0x11, 0x4d].includes(kind)) {
            throw Error("unsupported vector opcode " + kind);
          }
        } else if (![1, 5, 15, 26, 27].includes(op) && !(op >= 0x45 && op <= 0xad)) {
          throw Error("unsupported opcode " + op);
        }
      }
      if (pos !== stop || stack.length) throw Error("invalid body boundary");
    }
    if (pos !== end) throw Error("invalid code section boundary");
  }
  return loops.filter(l => l.stores.length);
}

const [file, stateFile, steps] = process.argv.slice(2);
const binary = readFileSync(file), initial = readFileSync(stateFile);
const ticks = Number(steps);
if (!Number.isSafeInteger(ticks) || ticks < 1) throw Error("expected positive steps");
function execute(bytes) {
  const {memory, step} = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
  const state = Buffer.from(memory.buffer, 0, initial.length);
  state.set(initial);
  const tick = state.readUInt32LE();
  const frames = [];
  for (let i = 0; i < ticks; i++) {
    if (step(tick + i) !== 0 || state.readUInt32LE() !== ((tick + i + 1) >>> 0))
      throw Error("failed or missing transition");
    frames.push(Buffer.from(state));
  }
  return frames;
}

const baseline = execute(binary);
const loops = storeLoops(binary).map(({start, stores, alu}) => {
  // Consume the address and vector without storing, preserving all byte offsets.
  const mutant = Buffer.from(binary);
  for (const [begin, end] of stores) {
    mutant.fill(1, begin, end);
    mutant[begin] = mutant[begin + 1] = 0x1a;
  }
  const frames = execute(mutant);
  const i = frames.findIndex((f, i) => !f.equals(baseline[i]));
  const diff = i < 0 ? null : frames[i].findIndex((b, k) => b !== baseline[i][k]);
  // Demonstrate a live arithmetic/bitwise result separately from copies.
  // Each replacement is a well-typed binary operation of the same width.
  let operation = null;
  for (const [offset, kind] of alu) {
    const variants = kind < 128 ? [0x4e, 0x50, 0x51] : [0xae, 0xb1, 0xb5];
    for (const replacement of variants) {
      if (replacement === kind) continue;
      const variant = Buffer.from(binary);
      variant[offset] = replacement;
      const changed = execute(variant);
      const at = changed.findIndex((f, i) => !f.equals(baseline[i]));
      if (at < 0) continue;
      operation = {offset, kind, replacement, step: at + 1,
        byte: changed[at].findIndex((b, k) => b !== baseline[at][k])};
      break;
    }
    if (operation) break;
  }
  return {start, stores: stores.length, operation, firstChangedStep: i < 0 ? null : i + 1, byte: diff};
});
const sha = b => createHash("sha256").update(b).digest("hex");
console.log(JSON.stringify({binary: sha(binary), state: sha(baseline.at(-1)), loops}));
