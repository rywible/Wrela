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

/** Load the three Wasmtime/browser files from a V2 build. Pass the original
 * manifest text so that 64-bit fingerprints never pass through Number. */
export function parseV2(text) {
  return JSON.parse(text, (_, value, token) =>
    typeof value === "number" && !Number.isSafeInteger(value) ? BigInt(token.source) : value
  );
}

export async function instantiateV2(manifestText, wasmBytes, initialState) {
  const { manifest, wasm } = parseV2(manifestText);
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

async function sha256(buf) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", buf));
  return Array.from(hash, n => n.toString(16).padStart(2, "0")).join("");
}

export async function loadAssets({build, files, identity}, revision, names) {
  const check = (ok, why) => { if (!ok) throw new Error(why); };
  const encode = s => new TextEncoder().encode(s);
  check(build === revision.build && await sha256(encode(identity)) === build,
    "The requested build changed");
  const manifest = JSON.parse(identity);
  check(await sha256(encode(JSON.stringify(manifest.shell))) === revision.shell,
    "The shell changed");
  const data = {};
  await Promise.all(names.map(async name => {
    const buf = Uint8Array.fromBase64 ? Uint8Array.fromBase64(files[name]) :
      Uint8Array.from(atob(files[name]), c => c.charCodeAt(0));
    const hex = await sha256(buf);
    check(hex === manifest.assets[name], "Changed asset " + name);
    data[name] = buf;
  }));
  return {build, manifest, data};
}

/** Read-only diagnostic exports share the cartridge's schema, never its
 * memory. A law result is an integer total, including all high bits. */
export async function instantiateReadout(text, bytes) {
  const {manifest, wasm, readout: info} = parseV2(text);
  const binary = new Uint8Array(bytes);
  if (!info || info.version !== 1 || info.stage !== "readout" ||
      !info.audit || info.abiHash !== manifest.abiHash ||
      info.manifestHash !== wasm.manifestHash ||
      info.stateBytes !== manifest.layout.stateBytes ||
      BigInt(info.artifactHash) !== fnv1a64(binary) ||
      ![1, 4, 16, 64].includes(info.period)) {
    throw new Error("Readout and cartridge disagree");
  }
  const {instance} = await WebAssembly.instantiate(binary, {});
  const {memory, measure} = instance.exports;
  const view = new DataView(memory.buffer);
  const state = new Uint8Array(memory.buffer, 0, info.stateBytes);
  const base = Math.ceil(state.length/8)*8;
  const names = [...manifest.laws, ...manifest.probes].map(d => d.name);
  if (typeof measure !== "function" || names.length !== info.rows.length ||
      !names.length || base+8*names.length > view.byteLength ||
      info.rows.some(({name, expected, offset}, i) => name !== names[i] ||
        offset !== base+8*i || (i < manifest.laws.length ?
          !Number.isSafeInteger(expected) : expected !== null))) {
    throw new Error("Invalid readout layout");
  }
  return {
    period: info.period,
    sample(snapshot, tick) {
      if (snapshot.byteLength !== state.length || !Number.isSafeInteger(tick) ||
          tick < 1 || (tick-1)%info.period !== 0) {
        throw new Error("Invalid readout boundary");
      }
      state.set(snapshot);
      if (view.getUint32(0, true) !== (tick >>> 0) || measure(tick-1) !== 0)
        throw new Error("Readout failed at tick "+tick);
      const totals = Object.create(null);
      for (const {name, expected, offset} of info.rows) {
        const value = view.getBigInt64(offset, true);
        if (expected !== null && value !== BigInt(expected))
          throw new Error(name+" failed at tick "+tick+" by "+(value-BigInt(expected)));
        totals[name] = value;
      }
      return totals;
    }
  };
}
