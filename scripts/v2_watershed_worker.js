// The only transition in this worker is the linked cartridge's V2 step.
// Presentation, rate selection and read-only instrumentation never enter it.
import {loadAssets, instantiateV2, instantiateReadout, parseV2} from "./worker.js";

const us = () => BigInt(Math.floor(performance.now() * 1000));
const decoder = new TextDecoder("utf-8", {fatal:true});
const rates = [1, 3, 16, 64, 256, 1024, 4096];
const check = x => {
  if (x < 0) throw new Error("TimeBridge rejected control " + x);
  return x;
};
let current, loading, timer, session;

export async function openWorld(bundle, revision) {
  const {data} = await loadAssets(bundle, revision, ["wasm","initial","manifest","clock","readout"]);
  const text = decoder.decode(data.manifest);
  const {manifest} = parseV2(text);
  if (manifest.channels.length) throw new Error("Expected closed catchment");
  const world = await instantiateV2(text, data.wasm, data.initial);
  const {instance} = await WebAssembly.instantiate(data.clock);
  const columns = manifest.columns.filter(c => c.seg === "state" && c.name.startsWith("field."));
  const readout = await instantiateReadout(text, data.readout);
  return {world, readout, clock:instance.exports, columns};
}

const send = (type, extra = {}, transfer = []) =>
  postMessage({serial:current, type, ...extra}, transfer);

function publish(force = false) {
  const s = session;
  if (!s || !s.tick) return;
  const epoch = s.world.readField("epoch",0);
  const frame = {tick:s.tick, epoch, speed:s.rate, paused:s.paused, slips:s.slips,
    controls:s.controls, lastCost:s.lastCost};
  if (force || epoch !== s.shown) {
    frame.state = s.snapshot ?? s.world.state();
    s.snapshot = null;
    frame.totals = s.totals;
    if (new DataView(frame.state.buffer).getUint32(0,true) !== s.tick) {
      throw new Error("World clock disagrees with host tick count");
    }
    s.shown = epoch;
  }
  send("frame",frame,frame.state ? [frame.state.buffer] : []);
  s.lastPaint = performance.now();
  s.outstanding = true;
}

function pause(value) {
  const s = session;
  if (s.paused === value) return;
  check(s.clock.command(us(),value ? 0 : 1,0));
  s.controls++;
  s.paused = value;
}

function pump() {
  clearTimeout(timer);
  try {
    const s = session;
    if (!s || s.paused) return;
    const begin = performance.now();
    for (let n=0; n<1024; n++) {
      if (!check(s.clock.due(us()))) break;
      // This adapter currently audits one low-word segment per session.
      if (s.tick >= 0xffffffff) throw new Error("Restart required before 32-bit viewer rollover");
      const at = performance.now();
      s.world.tick();
      const elapsed = performance.now()-at;
      s.tick++;
      if ((s.tick-1)%s.readout.period===0) {
        s.lastCost = elapsed;
        s.snapshot = s.world.state();
        s.totals = s.readout.sample(s.snapshot,s.tick);
      } else {
        s.snapshot = null;
      }
      s.slips += check(s.clock.late(us()));
      if (s.until === s.tick) {
        pause(true);
        s.until = 0;
        publish(true);
        return;
      }
      if (s.tick===1 || performance.now()-begin >= 7) break;
    }
    if (!s.outstanding && (s.shown === undefined || performance.now()-s.lastPaint >= 16)) publish();
    timer = setTimeout(pump, s.rate === 1 ? 5 : 1);
  } catch (e) {
    fail(e);
  }
}

function fail(error) {
  clearTimeout(timer);
  session = null;
  send("error",{error:String(error.message || error)});
}

async function load({revision, speed, until, replay = 0, stopped = false}) {
  loading?.abort();
  clearTimeout(timer);
  session = null;
  current = revision.serial;
  if (revision.status !== "ready") return;
  const token = loading = new AbortController();
  try {
    const response = await fetch("/bundle?serial="+current,{signal:token.signal});
    if (response.status===409) return;
    if (!response.ok) throw new Error("Bundle unavailable");
    const world = await openWorld(await response.json(),revision);
    if (token.signal.aborted || current !== revision.serial) return;
    const rate = rates.includes(speed) ? speed : 16;
    session = {...world,tick:0,paused:false,slips:0,rate,until,controls:0,lastCost:0};
    // Offline prefix of a live session. Run every transition and every
    // scheduled monitor. Never charge this prefix to the real-time clock.
    const s = session;
    if (!Number.isSafeInteger(replay) || replay < 0 || replay > 262144)
      throw new Error("Invalid replay length");
    while (s.tick < replay) {
      const begin = performance.now();
      do {
        s.world.tick();
        s.tick++;
        if ((s.tick - 1) % s.readout.period === 0)
          s.totals = s.readout.sample(s.world.state(),s.tick);
      } while (s.tick < replay && performance.now()-begin < 12);
      if (s.tick < replay) {
        await new Promise(resolve => setTimeout(resolve,0));
        if (token.signal.aborted || session !== s) return;
      }
    }
    // A jitter miss is measured at completion, against the rational deadline.
    check(session.clock.start(us(),rate*65536,10000n));
    send("ready",{columns:world.columns});
    if (stopped && s.tick) pause(true);
    if (s.tick) publish(true);
    pump();
  } catch (e) {
    if (!token.signal.aborted) fail(e);
  }
}

if (typeof DedicatedWorkerGlobalScope !== "undefined" && globalThis instanceof DedicatedWorkerGlobalScope) {
  globalThis.onmessage = ({data:m}) => {
    if (m.type==="revision") { load(m); return; }
    if (!session || m.serial!==current) return;
    const s = session;
    try {
      switch (m.type) {
        case "painted": s.outstanding = false; return;
        case "pause": pause(!s.paused); s.until = 0; break;
        case "next":
          s.until = 1 + Math.ceil(s.tick/s.readout.period)*s.readout.period;
          pause(false);
          break;
        case "speed":
          if (!rates.includes(m.value)) throw new Error("Unknown acceleration");
          if (s.paused) pause(false);
          check(s.clock.command(us(),2,m.value*65536));
          s.controls++;
          s.rate=m.value;
          s.until=0;
          break;
        default: throw new Error("Unknown viewer command");
      }
      publish(true);
      pump();
    } catch (e) { fail(e); }
  };
}
