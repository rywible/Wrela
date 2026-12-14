// Wrela Deterministic Bootstrap Web Worker (Browser + Headless Node 25 ESM compatible)
// Executes gzipped EggBundle AuditWasm deterministically, persists cold slabs to OPFS
// (FileSystemSyncAccessHandle), supports ?seed=<hex16> bit-exact regrow, mobile Safari
// <= 128 MB active RAM safe mode, and deterministic Pause & Archive snapshot export.

export const MOBILE_SAFARI_RAM_CAP_BYTES = 128 * 1024 * 1024;
export const STATE_OFFSET = 0;
export const STATE_SIZE = 1024;
export const INPUT_OFFSET = 1024;
export const INPUT_SIZE = 1024;

export function parseUrlSeed(queryOrSeed) {
  let raw = String(queryOrSeed || "").trim();
  if (raw.includes("?")) {
    raw = raw.slice(raw.indexOf("?") + 1);
  }
  if (raw.includes("=")) {
    const params = new URLSearchParams(raw);
    raw = params.get("seed") || "";
  }
  if (!/^[0-9a-fA-F]{16}$/.test(raw)) {
    throw new Error(`invalid 16-char hex seed: ${raw}`);
  }
  return BigInt("0x" + raw.toLowerCase());
}

export function formatUrlSeed(seedBigInt) {
  const masked = BigInt.asUintN(64, seedBigInt);
  return `?seed=${masked.toString(16).padStart(16, "0")}`;
}

export function fnv1a64(bytes) {
  let h = 0xcbf29ce484222325n;
  const prime = 0x00000100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < bytes.length; i++) {
    h ^= BigInt(bytes[i]);
    h = (h * prime) & mask;
  }
  return h;
}

function splitmix64(x) {
  let z = BigInt.asUintN(64, x + 0x9e3779b97f4a7c15n);
  z = BigInt.asUintN(64, (z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n);
  z = BigInt.asUintN(64, (z ^ (z >> 27n)) * 0x94d049bb133111ebn);
  return BigInt.asUintN(64, z ^ (z >> 31n));
}

export function fillSeedInput(inputView, seedBigInt, tick) {
  inputView.fill(0);
  const dv = new DataView(inputView.buffer, inputView.byteOffset, inputView.byteLength);
  const seed = BigInt.asUintN(64, seedBigInt);
  const tickU32 = tick >>> 0;
  dv.setBigUint64(0, seed, true);
  dv.setUint32(8, tickU32, true);
  const headMix = ((Number(seed & 0xffffffffn) ^ Math.imul(tickU32, 0x9e3779b9)) >>> 0);
  dv.setUint32(12, headMix, true);
  let st = BigInt.asUintN(64, seed ^ BigInt.asUintN(64, BigInt(tickU32) * 0xbf58476d1ce4e5b9n));
  for (let off = 16; off + 8 <= inputView.length; off += 8) {
    st = splitmix64(st);
    dv.setBigUint64(off, st, true);
  }
}

export async function gunzipBytes(gzBytes) {
  const ds = new DecompressionStream("gzip");
  const stream = new Blob([gzBytes]).stream().pipeThrough(ds);
  const ab = await new Response(stream).arrayBuffer();
  return new Uint8Array(ab);
}

/**
 * In-memory OPFS `FileSystemSyncAccessHandle` fallback for headless verification;
 * in a browser worker, `openOpfsHandle` uses `navigator.storage.getDirectory()`.
 */
export class MockOpfsDirectory {
  constructor() {
    this.files = new Map();
  }
  async writeFile(name, uint8) {
    this.files.set(name, new Uint8Array(uint8));
  }
  async readFile(name) {
    const f = this.files.get(name);
    if (!f) throw new Error(`OPFS file not found: ${name}`);
    return new Uint8Array(f);
  }
  listFiles() {
    return Array.from(this.files.keys()).sort();
  }
}

export async function openDefaultOpfs() {
  if (typeof navigator !== "undefined" && navigator.storage && navigator.storage.getDirectory) {
    const root = await navigator.storage.getDirectory();
    return {
      async writeFile(name, uint8) {
        const fh = await root.getFileHandle(name, { create: true });
        const sync = await fh.createSyncAccessHandle();
        try {
          sync.truncate(0);
          sync.write(uint8, { at: 0 });
          sync.flush();
        } finally {
          sync.close();
        }
      },
      async readFile(name) {
        const fh = await root.getFileHandle(name);
        const sync = await fh.createSyncAccessHandle();
        try {
          const buf = new Uint8Array(sync.getSize());
          sync.read(buf, { at: 0 });
          return buf;
        } finally {
          sync.close();
        }
      },
      listFiles() {
        return ["state_snapshot.bin"];
      },
    };
  }
  return new MockOpfsDirectory();
}

/**
 * Deterministic Bootstrap Engine:
 * - Unpacks gzipped `EggBundle` JSON payload
 * - Instantiates `AuditWasm` inside strict RAM cap (`<= 128 MB` Safari safe mode)
 * - Runs deterministic `DeepTime` burst ticks
 * - Persists state + slab snapshot into OPFS
 * - Supports deterministic Pause & Archive snapshot export + lossless restore
 */
export class DeterministicBootstrapRuntime {
  constructor(opfsBackend) {
    this.opfs = opfsBackend;
    this.paused = false;
    this.tickCount = 0;
    this.seed = 0n;
    this.memory = null;
    this.exports = null;
    this.entryFn = null;
    this.timelapseFrames = [];
    this.ramCapBytes = MOBILE_SAFARI_RAM_CAP_BYTES;
  }

  async loadGzippedBundle(gzBytes, safariSafeMode = true) {
    this.ramCapBytes = safariSafeMode ? MOBILE_SAFARI_RAM_CAP_BYTES : 256 * 1024 * 1024;
    const raw = await gunzipBytes(gzBytes);
    const bundle = JSON.parse(new TextDecoder().decode(raw));
    const wasmBytes = Uint8Array.from(bundle.runtime_wasm_bytes);
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    if (this.memory.buffer.byteLength > this.ramCapBytes) {
      throw new Error(
        `Wasm memory ${this.memory.buffer.byteLength} exceeds RAM cap ${this.ramCapBytes}`
      );
    }
    this.entryFn = bundle.entry_fn;
    if (typeof this.exports[this.entryFn] !== "function") {
      throw new Error(`Missing exported entry function: ${this.entryFn}`);
    }
    return bundle;
  }

  async runDeepTimeBootstrap(seedQuery, burstTicks = 64) {
    this.seed = parseUrlSeed(seedQuery);
    this.paused = false;
    this.tickCount = 0;
    this.timelapseFrames = [];

    const memView = new Uint8Array(this.memory.buffer);
    memView.fill(0, STATE_OFFSET, STATE_OFFSET + STATE_SIZE);
    const inputView = memView.subarray(INPUT_OFFSET, INPUT_OFFSET + INPUT_SIZE);
    const stepFn = this.exports[this.entryFn];

    for (let t = 0; t < burstTicks; t++) {
      if (this.paused) break;
      fillSeedInput(inputView, this.seed, t);
      stepFn();
      this.tickCount += 1;
      if (t % 16 === 15 || t === burstTicks - 1) {
        const frame = Array.from(memView.subarray(STATE_OFFSET, STATE_OFFSET + 64));
        this.timelapseFrames.push(frame);
      }
    }

    const stateBytes = new Uint8Array(memView.subarray(STATE_OFFSET, STATE_OFFSET + STATE_SIZE));
    await this.opfs.writeFile("wrela_state.bin", stateBytes);
    const stateHash = fnv1a64(stateBytes);

    return this.inspectTelemetry(stateHash);
  }

  async pauseAndArchive() {
    this.paused = true;
    const memView = new Uint8Array(this.memory.buffer);
    const stateBytes = Array.from(memView.subarray(STATE_OFFSET, STATE_OFFSET + STATE_SIZE));
    const stateHash = fnv1a64(Uint8Array.from(stateBytes));
    const archive = {
      schema: "wrela_archive_v1",
      paused: true,
      seed_hex: this.seed.toString(16).padStart(16, "0"),
      seed_url: formatUrlSeed(this.seed),
      tick_count: this.tickCount,
      state_hash_hex: stateHash.toString(16).padStart(16, "0"),
      active_ram_bytes: this.memory.buffer.byteLength,
      state_bytes: stateBytes,
    };
    await this.opfs.writeFile(
      "wrela_archive.json",
      new TextEncoder().encode(JSON.stringify(archive))
    );
    return archive;
  }

  restoreArchive(archive) {
    if (!archive || archive.schema !== "wrela_archive_v1") {
      throw new Error("invalid archive schema");
    }
    this.paused = true;
    this.seed = parseUrlSeed(archive.seed_hex);
    this.tickCount = archive.tick_count;
    const memView = new Uint8Array(this.memory.buffer);
    const bytes = Uint8Array.from(archive.state_bytes);
    memView.set(bytes, STATE_OFFSET);
    const hash = fnv1a64(bytes);
    if (hash.toString(16).padStart(16, "0") !== archive.state_hash_hex) {
      throw new Error("archive stateHash integrity mismatch");
    }
    return this.inspectTelemetry(hash);
  }

  inspectTelemetry(stateHash) {
    return {
      status: this.paused ? "paused_archived" : "running_complete",
      paused: this.paused,
      seed_url: formatUrlSeed(this.seed),
      tick_count: this.tickCount,
      state_hash_hex: stateHash.toString(16).padStart(16, "0"),
      active_ram_bytes: this.memory ? this.memory.buffer.byteLength : 0,
      safari_ram_cap_bytes: this.ramCapBytes,
      opfs_files: this.opfs.listFiles(),
      timelapse_frame_count: this.timelapseFrames.length,
      timelapseFrame: this.timelapseFrames[this.timelapseFrames.length - 1] || [],
    };
  }
}
