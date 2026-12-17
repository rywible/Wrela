import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import vm from "node:vm";

// Exercise the real worker command queue under a deliberately blocked
// presentation. No browser, GPU, pixel, clock accuracy or AC claim here.
const target = process.argv[2] ?? new URL("../crates/wrela-web/web/walk-worker.js", import.meta.url);
const source = await readFile(target, "utf8");
const url = "test:walk-worker";
const encode = text => new TextEncoder().encode(text);
const baseControls = {side:0,forward:0,turn:0,tilt:0,pan:0,pitch:0,buttons:0};
const revision = n => ({serial:n,status:"ready"});
let now = 0, due = 0, selected = 1;
const messages = [], submissions = [], ticks = [];
const gap = () => new Promise(resolve => setImmediate(resolve));
const drawWait = () => submissions.find(s => !s.settled);
const settle = () => {
  const pending = drawWait();
  assert.ok(pending, "no pending GPU completion");
  pending.settled = true;
  pending.complete();
};
const clock = {
  start:() => 0, command:() => 0, late:() => 0,
  due:() => {
    if (!due) return 0;
    due--;
    return 1;
  }
};
const context = vm.createContext({
  TextDecoder, location:{href:url},
  performance:{timeOrigin:0,now:() => now},
  DedicatedWorkerGlobalScope:class { static [Symbol.hasInstance]() { return true; } },
  postMessage:msg => messages.push(msg),
  AbortController, setTimeout:() => 1, clearTimeout:() => {},
  WebAssembly:{instantiate:async () => ({instance:{exports:clock}})},
  fetch:async path => path === "/changes" ?
    {json:async () => revision(selected)} : {ok:true,json:async () => ({})}
});
const bundleData = {
  view:encode(JSON.stringify({
    authoredFilm:true,filmPlanChecked:true,shape:"gallery",filmEntry:"gallery_pixel",
    filmStateBytes:0,viewUniform:true,scanoutCert:true,format:"rgba8",deltaLsb:0,
    eyeLimit:8192,rotorLimit:2097152,filmHeight:16,width:16,height:16,artifactHash:"0"
  })),
  route:encode('{"version":1,"hz":20,"name":"worker scheduling unit"}'),
  tape:encode('{"version":1,"ticks":2,"events":[]}'),
  shader:encode(""),manifest:encode(""),wasm:encode(""),initial:encode(""),clock:encode("")
};
const createWorld = async () => {
  let x = 0;
  const pending = [];
  return {
    readField:k => k === "View__x" ? x : Number(k === "View__qw"),
    pushChannel:(channel, raw) => {
      pending.push([channel,new DataView(Uint8Array.from(raw).buffer).getInt32(0,true)]);
      return true;
    },
    tick:() => {
      ticks.push(pending.splice(0));
      if (ticks.at(-1).some(([channel,n]) => channel === "forward" && n > 0)) x++;
    }
  };
};
const exports = {
  fnv1a64:() => 0n,
  loadAssets:async () => ({build:"revision "+selected,manifest:{},data:bundleData}),
  instantiateV2:createWorld,
  parseV2:JSON.parse
};
const dependencies = new vm.SyntheticModule(Object.keys(exports), function () {
  for (const [key, value] of Object.entries(exports)) this.setExport(key,value);
}, {context});
const worker = new vm.SourceTextModule(source, {
  context, initializeImportMeta(meta) { meta.url = url; }
});
await worker.link(name => {
  assert.equal(name, "./worker.js");
  return dependencies;
});
await worker.evaluate();

// Exercise install-time binding independently of GPU scheduling. The mock
// asset transport holds the digest equal, so this also detects a lost check
// of the *pair* even when ordinary artifact-integrity checks pass.
const originalView = bundleData.view;
const originalShader = bundleData.shader;
const narrow = JSON.parse(new TextDecoder().decode(originalView));
const wide = {...narrow, eyeLimit:30304, eyeVerticalLimit:8192};
const marker = "// wrela-checked-view-eye xz=30304 y=8192";
const unpackView = (view, shader) => {
  bundleData.view = encode(JSON.stringify(view));
  bundleData.shader = encode(shader);
  return worker.namespace.unpack({}, revision(1));
};
await unpackView(narrow, "");
await unpackView(wide, `shader\n${marker}\n`);
for (const [view, shader] of [
  [wide,""], [wide,`${marker}\n${marker}\n`], [narrow,`${marker}\n`],
  [{...wide,eyeLimit:32768},marker], [{...wide,eyeVerticalLimit:undefined},marker],
  [{...wide,eyeVerticalLimit:8193},marker], [{...wide,eyeVerticalLimit:null},marker],
  [wide,"// wrela-checked-view-eye xz=30000 y=8192"],
]) await assert.rejects(unpackView(view,shader), /view and shader disagree/);
const pose = (x,y,z,view) => worker.namespace.getPose(
  {readField:k => ({View__x:x,View__y:y,View__z:z,View__qx:0,View__qy:0,View__qz:0,View__qw:1024})[k]}, view);
assert.deepEqual([...pose(8185,850,-2310,narrow)],[...pose(8185,850,-2310,wide)]);
assert.deepEqual([...pose(8226,862,-2310,wide)],[8226,862,-2310,0,0,0,0,1024]);
assert.throws(() => pose(8226,862,-2310,narrow), /Out-of-range camera/);
assert.throws(() => pose(30305,862,-2310,wide), /Out-of-range camera/);
assert.throws(() => pose(8226,8193,-2310,wide), /Out-of-range camera/);
bundleData.view = originalView;
bundleData.shader = originalShader;
worker.namespace.Display.create = async () => ({
  device:{lost:new Promise(() => {})}, info:{},
  prepare:async () => ({width:16,height:16}), configure:() => {},
  draw:async (_frame,_pose,actor,current) => {
    assert.ok(!drawWait(),"presentations overlapped");
    const draw = {tick:actor.tick,settled:false};
    submissions.push(draw);
    await new Promise(resolve => { draw.complete = resolve; });
    return current();
  },
  read:async () => {
    assert.ok(!drawWait(),"read raced in-flight presentation");
    return new Uint8Array([1,2,3]);
  }
});
const send = async data => { context.onmessage({data}); await gap(); };
const paint = async (controls = {}, steps = 1) => {
  now += 17;
  due += steps;
  await send({type:"paint",time:now,controls:{...baseControls,...controls}});
};

await send({type:"boot",canvas:{}});
await send({type:"revision",revision:revision(1)});
assert.equal(drawWait()?.tick,1);
settle();
await gap();
const acks = () => messages.filter(x => x.type === "ready").length;
await paint({forward:1});
assert.equal(drawWait()?.tick,2);
assert.equal(acks(),1,"input acknowledgement waited for GPU");
assert.deepEqual(ticks.at(-1), [["forward",4096]]);

await paint();
assert.deepEqual(ticks.at(-1),[],"released control was retained on the next due tick");
await paint({turn:17});
assert.deepEqual(ticks.at(-1),[["turn",17]],"relative camera input did not survive GPU work");
assert.equal(acks(),3,"worker did not accept input cadence during one long frame");
assert.equal(submissions.length,2,"admitted more than one frame while blocked");
assert.equal(drawWait()?.tick,2);
await send({type:"recording",time:now});
const recording = messages.find(x => x.type === "recording");
assert.equal(recording?.tick,4,"world recording waited for scanout");
assert.equal(recording?.tape.events.length,2,"a released movement or duplicate input entered the tape");

await send({type:"pause",time:now});
await send({type:"readback",time:now});
assert.ok(!messages.some(x => x.type === "pixels"));
settle();
await gap();
assert.equal(drawWait()?.tick,4,"pause omitted the last committed state");
settle();
await gap();
const pixels = messages.find(x => x.type === "pixels");
assert.ok(pixels?.paused && pixels.tick === 4,"readback did not use the published pause");
assert.equal(pixels.pose[0],1,"release failed to prevent stale movement");

await send({type:"replay",time:now});
assert.equal(drawWait()?.tick,1);
settle();
await gap();
await paint();
assert.equal(drawWait()?.tick,2,"terminal replay commit was not submitted");
settle();
await gap();
assert.ok(messages.some(x => x.serial === 1 && x.replay && x.tick === 2 && x.finished && x.paused),
          "terminal replay did not publish its frozen state");

await send({type:"take",time:now});
await paint();
const superseded = drawWait();
assert.ok(superseded);
const nextMessage = messages.length;
selected = 2;
await send({type:"revision",revision:revision(selected)});
settle();
await gap();
assert.ok(drawWait(),"replacement was not scheduled");
settle();
await gap();
assert.ok(!messages.slice(nextMessage).some(x => x.type === "frame" && x.serial === 1),
          "older presentation escaped supersession");
assert.ok(messages.some(x => x.type === "frame" && x.serial === 2 && x.first));
assert.ok(!messages.some(x => x.type === "error"),JSON.stringify(messages.filter(x => x.type === "error")));
console.log("browser worker scheduling: slow GPU, input release, turn, pause/readback, replay end, supersession PASS");
