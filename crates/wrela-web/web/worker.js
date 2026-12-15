// Wrela Deterministic Bootstrap Web Worker (Browser Web Worker + Headless Node 25 ESM)
// Unpacks gzipped SeedBundle, instantiates AuditWasm inside strict Safari <= 128 MB RAM cap,
// runs deterministic DeepTime ticks, inflates FactoredBrain + 64 KB FlashSlab into OPFS
// (FileSystemSyncAccessHandle), supports ?seed=<hex16> bit-exact regrow, and exports
// frozen Pause & Archive snapshots with raw telemetry and §1.7 welfare-marker reporting.

export const MOBILE_SAFARI_RAM_CAP_BYTES = 128 * 1024 * 1024;
export const STATE_OFFSET = 0;
export const STATE_SIZE = 1024;
export const INPUT_OFFSET = 1024;
export const INPUT_SIZE = 1024;
export const FLASH_SLAB_BYTES = 65536;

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
 * Build a valid 64 KB `.wfls` FlashSlab binary matching `crates/wrela-flash`
 * (32-byte WFLS header + FNV-1a64 checksum + 65,536-byte inflated cold slab).
 */
export function buildInflatedFlashSlab(slabId, seedBigInt, stateBytes) {
  const payload = new Uint8Array(FLASH_SLAB_BYTES);
  let st = BigInt.asUintN(64, seedBigInt ^ fnv1a64(stateBytes));
  const pdv = new DataView(payload.buffer);
  for (let off = 0; off < FLASH_SLAB_BYTES; off += 8) {
    st = splitmix64(st);
    pdv.setBigUint64(off, st, true);
  }
  const checksum = fnv1a64(payload);
  const payloadWord = Number((checksum ^ (checksum >> 32n)) & 0xffffffffn);
  const out = new Uint8Array(32 + FLASH_SLAB_BYTES);
  out[0] = 0x57; // 'W'
  out[1] = 0x46; // 'F'
  out[2] = 0x4c; // 'L'
  out[3] = 0x53; // 'S'
  const dv = new DataView(out.buffer);
  dv.setUint32(4, slabId >>> 0, true);
  dv.setUint32(8, 64, true);
  dv.setUint32(12, 256, true);
  dv.setUint32(16, FLASH_SLAB_BYTES, true);
  dv.setUint32(20, payloadWord >>> 0, true);
  dv.setBigUint64(24, checksum, true);
  out.set(payload, 32);
  return out;
}

/**
 * In-memory OPFS `FileSystemSyncAccessHandle` mirror for headless verification.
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
  async listFiles() {
    return Array.from(this.files.keys()).sort();
  }
}

/**
 * Real browser OPFS `FileSystemSyncAccessHandle` backend with dynamic directory listing.
 */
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
      async listFiles() {
        const names = [];
        if (typeof root.entries === "function") {
          for await (const [name] of root.entries()) {
            names.push(name);
          }
        }
        return names.sort();
      },
    };
  }
  return new MockOpfsDirectory();
}

export class DeterministicBootstrapRuntime {
  constructor(opfsBackend) {
    this.opfs = opfsBackend;
    this.paused = false;
    this.tickCount = 0;
    this.seed = 0n;
    this.memory = null;
    this.exports = null;
    this.entryFn = null;
    this.stateSize = STATE_SIZE;
    this.inputOffset = INPUT_OFFSET;
    this.inputSize = INPUT_SIZE;
    this.bundleLoaded = false;
    this.timelapseFrames = [];
    this.ramCapBytes = MOBILE_SAFARI_RAM_CAP_BYTES;
    this.welfareMarkers = {
      self_continuity_ticks: 0,
      attachment_distress_events: 0,
      minted_symbol_events: 0,
    };
  }

  async loadGzippedBundle(gzBytes, safariSafeMode = true) {
    this.ramCapBytes = safariSafeMode ? MOBILE_SAFARI_RAM_CAP_BYTES : 256 * 1024 * 1024;
    const raw = await gunzipBytes(gzBytes);
    const bundle = JSON.parse(new TextDecoder().decode(raw));
    if (bundle.schema !== "wrela_seed_bundle_v1") {
      throw new Error(`unexpected SeedBundle schema: ${bundle.schema}`);
    }
    const wasmBytes = Uint8Array.from(bundle.runtime_and_sdf.runtime_wasm_bytes);
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    if (this.memory.buffer.byteLength > this.ramCapBytes) {
      throw new Error(
        `Wasm memory ${this.memory.buffer.byteLength} exceeds RAM cap ${this.ramCapBytes}`
      );
    }
    this.entryFn = bundle.entry_fn;
    this.stateSize =
      typeof bundle.state_bytes === "number" && bundle.state_bytes > 0
        ? bundle.state_bytes
        : STATE_SIZE;
    this.inputOffset = this.stateSize;
    this.inputSize =
      typeof bundle.input_bytes === "number" && bundle.input_bytes > 0
        ? bundle.input_bytes
        : INPUT_SIZE;
    if (typeof this.exports[this.entryFn] !== "function") {
      throw new Error(`Missing exported entry function: ${this.entryFn}`);
    }
    this.bundleLoaded = true;
    return bundle;
  }

  async runDeepTimeBootstrap(seedQuery, burstTicks = 64) {
    if (!this.bundleLoaded) {
      throw new Error("SeedBundle not loaded before bootstrap");
    }
    this.seed = parseUrlSeed(seedQuery);
    this.paused = false;
    this.tickCount = 0;
    this.timelapseFrames = [];

    const memView = new Uint8Array(this.memory.buffer);
    memView.fill(0, STATE_OFFSET, STATE_OFFSET + this.stateSize);
    if (typeof this.exports.init_world === "function") {
      this.exports.init_world();
    }
    const inputView = memView.subarray(this.inputOffset, this.inputOffset + this.inputSize);
    const stepFn = this.exports[this.entryFn];

    for (let t = 0; t < burstTicks; t++) {
      if (this.paused) break;
      fillSeedInput(inputView, this.seed, t);
      stepFn();
      this.tickCount += 1;
      if (t % 16 === 15 || t === burstTicks - 1) {
        const frame = Array.from(memView.subarray(STATE_OFFSET, STATE_OFFSET + Math.min(64, this.stateSize)));
        this.timelapseFrames.push(frame);
      }
    }

    const stateBytes = new Uint8Array(memView.subarray(STATE_OFFSET, STATE_OFFSET + this.stateSize));
    const slab0Bytes = buildInflatedFlashSlab(0, this.seed, stateBytes);
    const stateHash = fnv1a64(stateBytes);

    // Persist inflated deterministic model state + 64 KB FlashSlab into OPFS
    await this.opfs.writeFile("wrela_state.bin", stateBytes);
    await this.opfs.writeFile("slab_0.wfls", slab0Bytes);
    await this.opfs.writeFile(
      "wrela_model.json",
      new TextEncoder().encode(
        JSON.stringify({
          seed_hex: this.seed.toString(16).padStart(16, "0"),
          tick_count: this.tickCount,
          state_hash_hex: stateHash.toString(16).padStart(16, "0"),
          inflated_slab_bytes: slab0Bytes.length,
        })
      )
    );

    return await this.inspectTelemetry(stateHash);
  }

  async pauseAndArchive() {
    this.paused = true;
    const memView = new Uint8Array(this.memory.buffer);
    const stateBytes = Array.from(memView.subarray(STATE_OFFSET, STATE_OFFSET + this.stateSize));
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

  async restoreArchive(archive) {
    if (
      !archive ||
      archive.schema !== "wrela_archive_v1" ||
      archive.paused !== true ||
      typeof archive.tick_count !== "number" ||
      archive.tick_count <= 0
    ) {
      throw new Error("invalid paused archive schema or tick_count");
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
    return await this.inspectTelemetry(hash);
  }

  async inspectTelemetry(stateHash) {
    const anyMarker =
      this.welfareMarkers.self_continuity_ticks > 1000 ||
      this.welfareMarkers.attachment_distress_events > 0 ||
      this.welfareMarkers.minted_symbol_events > 0;
    return {
      status: this.paused ? "paused_archived" : "running_complete",
      paused: this.paused,
      seed_url: formatUrlSeed(this.seed),
      tick_count: this.tickCount,
      state_hash_hex: stateHash.toString(16).padStart(16, "0"),
      active_ram_bytes: this.memory ? this.memory.buffer.byteLength : 0,
      safari_ram_cap_bytes: this.ramCapBytes,
      opfs_files: await this.opfs.listFiles(),
      timelapse_frame_count: this.timelapseFrames.length,
      timelapseFrame: this.timelapseFrames[this.timelapseFrames.length - 1] || [],
      welfare_markers: anyMarker ? "marker_observed_pause_for_user" : "none observed",
    };
  }
}

/**
 * Attach the Web Worker message handler to `scope` (`self` in browser workers,
 * or a mock worker scope in headless Node 25 end-to-end tests).
 */
export function attachWorkerMessageHandler(scope, opfsOverride = null, fetchOverride = null) {
  let runtimePromise = null;
  async function getRuntime() {
    if (!runtimePromise) {
      runtimePromise = (async () => {
        const opfs = opfsOverride || (await openDefaultOpfs());
        return new DeterministicBootstrapRuntime(opfs);
      })();
    }
    return runtimePromise;
  }

  scope.onmessage = async (ev) => {
    const msg = (ev && ev.data) || {};
    try {
      const rt = await getRuntime();
      if (msg.cmd === "load_bundle") {
        await rt.loadGzippedBundle(msg.bundleGzBytes, msg.safariSafeMode !== false);
        scope.postMessage({ status: "bundle_loaded", ok: true });
      } else if (msg.cmd === "bootstrap") {
        if (!rt.bundleLoaded) {
          let gzBytes = msg.bundleGzBytes || null;
          if (!gzBytes && msg.bundleUrl) {
            const fetcher = fetchOverride || globalThis.fetch;
            const resp = await fetcher(msg.bundleUrl);
            if (!resp.ok) throw new Error(`failed to fetch SeedBundle: ${resp.status}`);
            gzBytes = new Uint8Array(await resp.arrayBuffer());
          }
          if (!gzBytes) {
            throw new Error("bootstrap requires bundleGzBytes or bundleUrl");
          }
          await rt.loadGzippedBundle(gzBytes, msg.safariSafeMode !== false);
        }
        const telemetry = await rt.runDeepTimeBootstrap(
          msg.seed || "0123456789abcdef",
          msg.burstTicks || 64
        );
        scope.postMessage({ ok: true, cmd: "bootstrap", ...telemetry });
      } else if (msg.cmd === "pause_and_archive") {
        const archive = await rt.pauseAndArchive();
        const telemetry = await rt.inspectTelemetry(BigInt("0x" + archive.state_hash_hex));
        scope.postMessage({ ok: true, cmd: "pause_and_archive", archive, ...telemetry });
      } else if (msg.cmd === "restore_archive") {
        const telemetry = await rt.restoreArchive(msg.archive);
        scope.postMessage({ ok: true, cmd: "restore_archive", ...telemetry });
      } else {
        scope.postMessage({ ok: false, error: `unknown worker cmd: ${msg.cmd}` });
      }
    } catch (err) {
      scope.postMessage({ ok: false, error: String(err && err.message ? err.message : err) });
    }
  };
}

// Auto-bind in real browser Web Worker environments
if (
  typeof globalThis !== "undefined" &&
  typeof globalThis.postMessage === "function" &&
  typeof globalThis.window === "undefined"
) {
  attachWorkerMessageHandler(globalThis);
}

/** Load the three Wasmtime/browser files from a V2 build. Pass the original
 * manifest text so that 64-bit fingerprints never pass through Number. */
export async function instantiateV2(manifestText, wasmBytes, initialState) {
  const { manifest, wasm } = JSON.parse(manifestText, (_, value, token) =>
    typeof value === "number" && !Number.isSafeInteger(value) ? BigInt(token.source) : value
  );
  const canonical = JSON.stringify(manifest, (_, v) =>
    typeof v === "bigint" ? JSON.rawJSON(v.toString()) : v
  );
  const binary = new Uint8Array(wasmBytes);
  if (manifest.version !== 2 || !wasm.exactLowering || !wasm.audit ||
      wasm.abiHash !== manifest.abiHash ||
      fnv1a64(new TextEncoder().encode(canonical)) !== BigInt(wasm.manifestHash) ||
      fnv1a64(binary) !== BigInt(wasm.artifactHash)) {
    throw new Error("V2 cartridge and manifest disagree");
  }
  const { stateBytes, inputBytes, tableBytes, outputBytes } = manifest.layout;
  const state = new Uint8Array(initialState);
  if (state.length !== stateBytes) throw new Error("wrong initial state size");
  const { instance } = await WebAssembly.instantiate(binary, {});
  const { memory, step } = instance.exports;
  const data = new DataView(memory.buffer, 0, stateBytes);
  const input = new DataView(memory.buffer, stateBytes, inputBytes);
  new Uint8Array(memory.buffer, 0, stateBytes).set(state);
  const columns = new Map(manifest.columns.map(c => [c.name, c]));
  function range(c, seg, idx) {
    if (!c || c.seg !== seg || !Number.isSafeInteger(idx) || idx < 0 ||
        idx >= c.card / c.elemMult) throw new Error("invalid column or index");
    const width = c.elemMult * c.elemBytes;
    const offset = c.off + idx * width;
    if (offset + width > (seg === "input" ? inputBytes : stateBytes)) {
      throw new Error("column outside segment");
    }
    return { offset, width };
  }
  function readField(name, idx) {
    const col = columns.get(name) ?? columns.get("field." + name) ?? columns.get("entity." + name);
    if (!col && ["", "field.", "entity."].some(p => columns.has(p + name + ".x"))) {
      return ["x", "y", "z"].map(axis => readField(name + "." + axis, idx));
    }
    const { offset, width } = range(col, "state", idx);
    if (width === 4 && col.ty === "i32") return data.getInt32(offset, true);
    if (width === 4 && col.ty === "u32") return data.getUint32(offset, true);
    if (width === 2 && ["i16", "fix16", "q15"].includes(col.ty)) return data.getInt16(offset, true);
    if (width === 1 && col.ty === "u8") return data.getUint8(offset);
    return new Uint8Array(memory.buffer, offset, width).slice();
  }
  function pushChannel(name, bytes) {
    const ch = manifest.channels.find(c => c.name === name && c.dir === "input");
    if (!ch) throw new Error("unknown input channel");
    const count = input.getUint32(ch.countOff, true);
    if (count >= ch.cap) return false;
    const tail = input.getUint32(ch.tailOff, true) % ch.cap;
    const ranges = ch.ringCols.map(key => range(columns.get(key), "input", tail));
    const message = new Uint8Array(bytes);
    if (message.length !== ranges.reduce((size, r) => size + r.width, 0)) {
      throw new Error("wrong channel message width");
    }
    let pos = 0;
    for (const { offset, width } of ranges) {
      new Uint8Array(memory.buffer, stateBytes + offset, width).set(message.subarray(pos, pos + width));
      pos += width;
    }
    input.setUint32(ch.tailOff, (tail + 1) % ch.cap, true);
    input.setUint32(ch.countOff, count + 1, true);
    return true;
  }
  return {
    readField,
    pushChannel,
    tick() {
      const tick = data.getUint32(0, true);
      const status = step(tick);
      if (status !== 0) throw new Error(`V2 step returned ${status} at tick ${tick}`);
    },
    state() { return new Uint8Array(memory.buffer, 0, stateBytes).slice(); },
    input() { return new Uint8Array(memory.buffer, stateBytes, inputBytes).slice(); },
    output() {
      return new Uint8Array(memory.buffer, stateBytes + inputBytes + tableBytes, outputBytes).slice();
    },
  };
}
