// The visitor and the scene run on compiler output. This adapter assigns
// tick boundaries, delivers raw input, validates poses and presents pixels.
import {fnv1a64, loadAssets, instantiateV2, parseV2} from "./worker.js";

const channels = ["strafe", "forward", "turn", "tilt", "buttons"];
const decoder = new TextDecoder("utf-8", {fatal: true});
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const zero = () => ({side: 0, forward: 0, turn: 0, tilt: 0, pan: 0, pitch: 0, buttons: 0});
const bytes = n => {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setInt32(0, n, true);
  return b;
};
const check = (ok, why) => { if (!ok) throw new Error(why); };
const numeric = value => Number.isSafeInteger(value) && value >= -2147483648 && value < 2147483648;
const now = () => performance.timeOrigin + performance.now();
const validEyeLimits = view => numeric(view.eyeLimit) && view.eyeLimit >= 8192 &&
  view.eyeLimit <= 32767 &&
  (view.eyeVerticalLimit === 8192 || (view.eyeLimit === 8192 && view.eyeVerticalLimit === undefined));
const eyeMarker = "// wrela-checked-view-eye ";
const shaderEyeLimits = (view, shader) => {
  if (!validEyeLimits(view)) return false;
  const markers = decoder.decode(shader).split("\n").filter(
    line => line.trimStart().startsWith(eyeMarker.trimEnd()));
  return view.eyeLimit === 8192 ? markers.length === 0 :
    markers.length === 1 && markers[0] === `${eyeMarker}xz=${view.eyeLimit} y=8192`;
};

export async function unpack(bundle, revision) {
  const {build, manifest, data} = await loadAssets(bundle, revision,
    ["wasm","initial","manifest","view","shader","route","tape","clock"]);
  const view = parseV2(decoder.decode(data.view));
  check(view.authoredFilm === true && view.filmPlanChecked === true &&
    view.shape === "gallery" && view.filmEntry === "gallery_pixel",
    "Missing authored Wrela pixel program");
  check(numeric(view.filmStateBytes) && (view.filmStateBytes === 0 ||
    (view.filmStateBytes === data.initial.byteLength &&
     fnv1a64(data.initial) === BigInt(view.filmStateHash))),
    "Mismatched Wrela state binding");
  const route = JSON.parse(decoder.decode(data.route));
  const tape = JSON.parse(decoder.decode(data.tape));
  check(view.viewUniform && view.scanoutCert && view.format === "rgba8" &&
    view.deltaLsb === 0 && shaderEyeLimits(view, data.shader) && view.rotorLimit === 2097152 &&
    view.filmHeight === view.width && view.height <= view.width &&
    (view.width - view.height) % 2 === 0 && fnv1a64(data.shader) === BigInt(view.artifactHash),
    "The view and shader disagree");
  check(numeric(route.liveStartTick ?? 0) && (route.liveStartTick ?? 0) >= 0 &&
    (route.liveStartTick ?? 0) <= 65536, "Invalid initial clock");
  check(route.version === 1 && route.hz === 20 && tape.version === 1 &&
    numeric(tape.ticks) && tape.ticks > 0, "Unsupported tape");
  let last = 0;
  for (const {at, channel, bytes} of tape.events) {
    check(numeric(at) && last <= at && at < tape.ticks && channels.includes(channel) &&
      Array.isArray(bytes) && bytes.length === 4 && bytes.every(n => numeric(n) && n >= 0 && n < 256),
      "Invalid tape event");
    last = at;
  }
  return {build, manifest, data, view, route, tape};
}

async function newWorld(bundle) {
  const {data} = bundle;
  return instantiateV2(decoder.decode(data.manifest), data.wasm, data.initial);
}

export function getPose(world, view) {
  const field = k => world.readField("View__" + k, 0);
  const eye = ["x","y","z"].map(field);
  const rotation = ["qx","qy","qz","qw"].map(field);
  const length = rotation.reduce((n,x) => n+x*x,0);
  check(validEyeLimits(view) && eye.every((x,i) => numeric(x) &&
    Math.abs(x) <= (i === 1 ? (view.eyeVerticalLimit ?? 8192) : view.eyeLimit)) &&
    rotation.every(numeric) && length > 0 && length <= view.rotorLimit, "Out-of-range camera");
  return [...eye, 0, ...rotation];
}

function deliver(world, event) {
  check(world.pushChannel(event.channel, event.bytes), "Full input ring at " + event.at);
}

// Driver rates are integrated at 20 Hz. Relative pointer deltas are already
// angular increments and are consumed once. Clamp diagonals before rounding.
function liveEvents(tick, controls) {
  const {side,forward,turn,tilt,pan,pitch,buttons} = controls;
  const scale = 4096 / Math.max(1, Math.hypot(side,forward));
  const values = [Math.trunc(side*scale),Math.trunc(forward*scale),
    turn+Math.round(pan*1092),tilt+Math.round(pitch*1092),buttons];
  check(values.every(numeric), "Input outside the word range");
  controls.turn = controls.tilt = 0;
  controls.buttons &= 1;
  return channels.flatMap((channel,i) => values[i] ?
    [{at:tick,channel,bytes:Array.from(bytes(values[i]))}] : []);
}

export class Visitor {
  static async start(bundle, replay = false) {
    const actor = new Visitor();
    actor.world = await newWorld(bundle);
    actor.tape = bundle.tape;
    actor.replay = replay;
    actor.controls = zero();
    actor.events = [];
    actor.tick = actor.index = 0;
    // The live clock can start after an empty-input interval. Execute
    // every Wrela transition. Recorded tapes always start at tick zero.
    if (!replay) {
      while (actor.tick < (bundle.route.liveStartTick ?? 0)) actor.advance();
    }
    return actor;
  }
  input(c) {
    for (const key of Object.keys(this.controls)) check(Number.isFinite(c[key]), "Invalid " + key);
    const past = this.controls;
    this.controls = {...c, turn:past.turn+c.turn, tilt:past.tilt+c.tilt,
                     buttons:c.buttons | (past.buttons&14)};
  }
  advance() {
    const at = this.tick;
    if (this.replay) {
      check(at < this.tape.ticks, "Replay exhausted");
      while (this.tape.events[this.index]?.at === at) {
        const event = this.tape.events[this.index++];
        deliver(this.world, event);
        this.events.push(event);
      }
    } else {
      const events = liveEvents(at, this.controls);
      for (const event of events) deliver(this.world, event);
      this.events.push(...events);
    }
    this.world.tick();
    this.tick++;
    return this.replay && this.tick === this.tape.ticks;
  }
  snapshot() {
    return {tick:this.tick, state:this.world.state(), input:this.world.input(), output:this.world.output()};
  }
  recording() {
    return {version:1, ticks:this.tick, events:this.events};
  }
}

export class Display {
  static async create(canvas) {
    check(navigator.gpu, "WebGPU unavailable. Use a WebGPU browser on localhost.");
    const adapter = await navigator.gpu.requestAdapter({powerPreference:"high-performance"});
    check(adapter, "No WebGPU adapter");
    const display = new Display();
    display.info = {
      vendor:adapter.info?.vendor, architecture:adapter.info?.architecture,
      device:adapter.info?.device, description:adapter.info?.description,
      fallback:adapter.info?.isFallbackAdapter ?? null
    };
    display.device = await adapter.requestDevice();
    display.canvas = canvas;
    display.context = canvas.getContext("webgpu");
    check(display.context, "WebGPU canvas unavailable");
    return display;
  }
  async prepare(bundle) {
    const {width,height,filmStateBytes} = bundle.view;
    const {device} = this;
    const pitch = Math.ceil(width/64)*256;
    check(width >= 1 && height >= 1 && width <= device.limits.maxTextureDimension2D &&
      pitch*height <= device.limits.maxStorageBufferBindingSize, "Frame exceeds the adapter limits");
    const module = device.createShaderModule({code:decoder.decode(bundle.data.shader)});
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === "error");
    check(!errors.length,errors.map(m => m.lineNum + " " + m.message).join("\n"));
    const pipeline = await device.createComputePipelineAsync({
      layout:"auto", compute:{module,entryPoint:"scanout"}
    });
    const pixels = device.createBuffer({
      size:pitch*height,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC
    });
    const camera = device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    check(filmStateBytes <= device.limits.maxStorageBufferBindingSize, "State exceeds the adapter limit");
    const state = filmStateBytes ? device.createBuffer({
      size:filmStateBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST
    }) : null;
    const entries = [{binding:0,resource:{buffer:pixels}},{binding:1,resource:{buffer:camera}}];
    if (state) entries.push({binding:2,resource:{buffer:state}});
    const bindings = device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries});
    // Retain the actual presented texture for byte comparisons after swap.
    const presented = device.createBuffer({size:pitch*height,
      usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    return {pipeline,pixels,presented,camera,state,bindings,width,height,pitch,
      destroy() { pixels.destroy(); camera.destroy(); state?.destroy(); presented.destroy(); }};
  }
  configure({width,height}) {
    const {canvas,context,device} = this;
    canvas.width = width;
    canvas.height = height;
    context.configure({device,format:"rgba8unorm",alphaMode:"opaque",
      usage:GPUTextureUsage.COPY_DST|GPUTextureUsage.COPY_SRC|GPUTextureUsage.RENDER_ATTACHMENT});
  }
  async draw(frame, pose, actor, current) {
    const {device,context} = this;
    const {pipeline,camera,pixels,bindings,pitch,width,height} = frame;
    const commands = device.createCommandEncoder();
    const pass = commands.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0,bindings);
    pass.dispatchWorkgroups(Math.ceil(width/8),Math.ceil(height/8),1);
    pass.end();
    if (!current()) return false;
    device.queue.writeBuffer(camera,0,new Int32Array(pose));
    if (frame.state && (frame.boundWorld !== actor.world || frame.boundTick !== actor.tick)) {
      const bytes = actor.world.state();
      check(bytes.byteLength === frame.state.size, "Wrong committed state size");
      device.queue.writeBuffer(frame.state,0,bytes);
      frame.boundWorld = actor.world;
      frame.boundTick = actor.tick;
    }
    const surface = {texture:context.getCurrentTexture()};
    commands.copyBufferToTexture({buffer:pixels,bytesPerRow:pitch},surface,[width,height,1]);
    commands.copyTextureToBuffer(surface,{buffer:frame.presented,bytesPerRow:pitch},[width,height,1]);
    device.queue.submit([commands.finish()]);
    await device.queue.onSubmittedWorkDone();
    return current();
  }
  async read(frame) {
    const {presented:copy,width,height,pitch} = frame;
    await copy.mapAsync(GPUMapMode.READ);
    try {
      const raw = new Uint8Array(copy.getMappedRange());
      const rgb = new Uint8Array(width*height*3);
      for (let y=0, j=0; y<height; y++) {
        for (let i=y*pitch, x=0; x<width; x++, i+=4) {
          check(raw[i+3] === 255, "Incomplete pixel");
          rgb[j++] = raw[i]; rgb[j++] = raw[i+1]; rgb[j++] = raw[i+2];
        }
      }
      return rgb;
    } finally { copy.unmap(); }
  }
}

function startWorker() {
  let display, actor, frame, bundle, desired = -1, active = -1;
  let paused = false, stamp, pacer, started=false, rate=1, slips=0, loading = null, busy = false;
  let cut = 0, history = [], queued = null, failed = false;
  let displayPromise, wake, shown, submission;
  const send = (type, values = {}, transfer = []) => postMessage({type, serial:desired, ...values}, transfer);
  const fail = e => {
    paused = true;
    clockReset();
    send("error", {error:String(e.message || e)});
  };
  const micros = () => BigInt(Math.floor(performance.now()*1000));
  const checked = value => {
    check(value>=0,"TimeBridge rejected control "+value);
    return value;
  };
  function clockReset() {
    clearTimeout(wake);
    wake=undefined;
    if (stamp!==undefined && started) checked(pacer.command(micros(),0,0));
    stamp = undefined;
    if (actor) actor.controls = zero();
  }
  function record(note) {
    history.push({order:history.length,...note});
  }
  function status() {
    return {build:bundle.build, tick:actor.tick, paused, rate, slips, replay:actor.replay,
      finished:actor.replay && actor.tick===actor.tape.ticks,
      pose:getPose(actor.world,bundle.view), seated:!!actor.world.readField("View__seated",0)};
  }
  async function present(first) {
    const rev = active, version = cut;
    const current = () => rev === desired && version === cut && !failed;
    if (!current()) return;
    const info = status(), begin = now();
    if (!await display.draw(frame, info.pose, actor, current)) return;
    const end = now();
    shown=info;
    record({sent:begin,completed:end,pose:info.pose,tick:info.tick,serial:rev});
    send("frame", {...info, completed:end, submitMs:end-begin, first});
  }
  function offerFrame() {
    if (submission) return;
    const rev = active, version = cut;
    submission = present(false).catch(e => {
      if (rev === desired && version === cut && !failed) fail(e);
    }).finally(() => { submission = undefined; });
  }
  async function publishPaused(reason) {
    const rev = active, version = cut;
    const current = () => rev === desired && version === cut && !failed;
    await submission;
    if (!current()) return;
    // Both readback and the reported pause refer to this same commit.
    if (shown?.tick !== actor.tick) await present(false);
    if (current()) send("status", {...status(), ...(reason ? {reason} : {})});
  }
  async function stage(revision, signal) {
    const serial = revision.serial;
    const current = () => serial === desired && !signal.aborted;
    const start = now();
    const response = await fetch("/bundle?serial="+serial,{cache:"no-store",signal});
    if (!current() || response.status === 409) return;
    check(response.ok,"Failed to fetch build");
    const next = await unpack(await response.json(), revision);
    if (!current()) return;
    display = await displayPromise;
    const keep = actor && bundle && ["manifest","wasm","initial","tape","route","clock"].every(
      k => same(bundle.data[k],next.data[k]));
    const clock = keep ? pacer : (await WebAssembly.instantiate(next.data.clock)).instance.exports;
    const before = now();
    const candidate = keep ? actor : await Visitor.start(next);
    if (!current()) return;
    if (!keep) candidate.advance();
    const compile = now();
    const graphics = frame && bundle.view.filmStateBytes === next.view.filmStateBytes &&
      same(next.data.shader,bundle.data.shader) ? frame : await display.prepare(next);
    if (!current()) {
      if (graphics !== frame) graphics.destroy();
      return;
    }
    let committed = false;
    try {
      const last = await fetch("/changes",{cache:"no-store",signal}).then(r=>r.json());
      if (last.serial !== serial || !current()) return;
      if (graphics !== frame) {
        display.configure(graphics);
        frame?.destroy();
        frame = graphics;
      }
      committed = true;
    } finally {
      if (!committed && graphics !== frame) graphics.destroy();
    }
    if (!keep) { pacer=clock; started=false; rate=1; slips=0; history=[]; }
    actor = candidate;
    active = serial;
    bundle = next;
    clockReset();
    cut++;
    send("compiled",{...status(), route:next.route.name, seed:next.route.seed,
      adapter:display.info,width:frame.width,height:frame.height,
      stages:{loadMs:before-start,wasmMs:compile-before,pipelineMs:now()-compile},
      retained:Boolean(keep),assetManifest:next.manifest});
    await present(true);
  }
  // Tick the same instance while a submitted frame is in flight.
  // The GPU already has its own immutable copy of that commit.
  function drainDue() {
    const begin=micros();
    while (checked(pacer.due(micros()))) {
      check(actor.tick<0xffffffff,"TimeBridge needs a new high-word segment");
      const stopped=actor.advance();
      const at=micros();
      slips+=checked(pacer.late(at));
      if (stopped) { paused=true; clockReset(); break; }
      // Yield to input and supersession. The pacer retains any debt.
      if (at-begin>=6000n) return false;
    }
    return true;
  }
  function schedule() {
    if (wake!==undefined || actor.replay || paused || stamp===undefined) return;
    wake=setTimeout(()=>{
      wake=undefined;
      if (failed || desired!==active || paused || stamp===undefined) return;
      try { drainDue(); schedule(); } catch(e) { fail(e); }
    },rate===1 ? 3 : 1);
  }
  async function paint(msg) {
    if (!actor || desired !== active || paused || failed) return;
    const {time,controls} = msg;
    if (!actor.replay) actor.input(controls);
    const elapsed = stamp === undefined ? 0 : Math.max(0,time-stamp);
    if (elapsed > 500) {
      paused = true;
      clockReset();
      return publishPaused("Long interval. Resume to continue.");
    }
    // The same host TimeBridge as the state harness. Only the
    // scheduling rate changes. Issue every due transition in order.
    const next = !actor.replay && msg.rate===512 ? 512 : 1;
    const begin=micros();
    if (!started) {
      rate=next;
      checked(pacer.start(begin,rate*65536,10000n));
      started=true;
    } else if (stamp===undefined) checked(pacer.command(begin,1,0));
    stamp = time;
    record({time,controls,rate,pointer:msg.pointer,size:msg.size,focus:msg.focus,tick:actor.tick});
    const current=drainDue();
    if (current && !paused && next!==rate) {
      checked(pacer.command(micros(),2,next*65536));
      rate=next;
    }
    schedule();
    if (paused) return publishPaused();
    // Consuming input and advancing the TimeBridge does not wait for scanout.
    // Only presentation is coalesced; no tick or recorded input is skipped.
    offerFrame();
  }
  async function command(msg) {
    if (msg.type === "paint") return paint(msg);
    if (msg.type === "recording") {
      if (desired === active && actor) send("recording",{...status(),tape:actor.recording(),history});
      return;
    }
    // Commands that use or replace the presentation buffers cannot overlap a
    // submission. onmessage already stops the clock for pause/supersession.
    await submission;
    if (msg.type === "load") {
      if (failed) throw new Error("GPU lost. Reload to restart the device.");
      if (msg.revision.serial !== desired) return;
      loading = new AbortController();
      try { await stage(msg.revision,loading.signal); }
      catch (e) { if (!loading.signal.aborted && desired === msg.revision.serial) fail(e); }
      finally { loading = null; }
      return;
    }
    if (desired !== active || !actor) return;
    if (msg.type === "replay" || msg.type === "reset") {
      const rev = active;
      const fresh = await Visitor.start(bundle,msg.type === "replay");
      if (rev !== desired) return;
      actor=fresh;
      started=false; rate=1; slips=0;
      history=[];
      paused=false;
      clockReset();
      paused = actor.advance();
      cut++;
      await present(false);
      return;
    }
    if (msg.type === "pause" || msg.type === "resume" || msg.type === "take") {
      clockReset();
      if (msg.type === "take" || (msg.type === "resume" && actor.tick===actor.tape.ticks)) {
        actor.replay = false;
      }
      paused = msg.type === "pause";
      record({time:msg.time,op:msg.type,tick:actor.tick});
      if (paused) return publishPaused();
      send("status",status());
    } else if (msg.type === "readback") {
      const rev=active;
      const rgb = await display.read(frame);
      if (rev===desired) send("pixels",{...shown,paused,rgb},[rgb.buffer]);
    }
  }
  // One outstanding submission and one pending revision. Paint replies
  // acknowledge input; GPU completion never labels a newer build.
  const controls = [];
  async function drain() {
    if (busy) return;
    busy=true;
    try {
      while (queued || controls.length) {
        const msg = queued || controls.shift();
        if (queued) queued=null;
        try { await command(msg); }
        catch (e) { fail(e); }
        if (msg.type === "paint") send("ready");
      }
    } finally { busy=false; }
  }
  globalThis.onmessage = ({data:msg}) => {
    if (msg.type === "boot") {
      displayPromise=Display.create(msg.canvas);
      displayPromise.then(d=>{
        d.device.lost.then(info=>{failed=true;fail(new Error("WebGPU device lost " + info.message));});
        d.device.onuncapturederror = e => {failed=true;fail(e.error);};
      },fail);
      return;
    }
    if (msg.type==="revision") {
      desired=msg.revision.serial;
      loading?.abort();
      if (controls.some(m=>m.type==="paint")) send("ready");
      controls.length=0;
      clockReset();
      queued=msg.revision.status==="ready" ? {type:"load",revision:msg.revision} : null;
    } else {
      if (msg.type==="pause") { paused=true; clockReset(); }
      if (controls.length >= 32) {
        fail(new Error("Too many outstanding viewer requests"));
        return;
      }
      controls.push(msg);
    }
    drain();
  };
}

if (typeof DedicatedWorkerGlobalScope !== "undefined" &&
    globalThis instanceof DedicatedWorkerGlobalScope && import.meta.url === globalThis.location.href) {
  startWorker();
}
