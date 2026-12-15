// Injected only by the local integration test. Observe the normal page and
// WebGPU worker. No simulated outputs or hardcoded presentation signals.
const canvas = () => document.querySelector("canvas");
const press = code => document.dispatchEvent(new KeyboardEvent("keydown",{code,bubbles:true}));
const post = (type, data = {}) => fetch("/probe", {
  method:"POST",body:JSON.stringify({...data,type})
});
const fail = e => post("fatal", {error:String(e?.stack ?? e)});
addEventListener("error",e=>fail(e.error ?? e.message));
addEventListener("unhandledrejection",e=>fail(e.reason));
const require = (v,s) => {if(!v) throw Error(s);};
const once = type => new Promise(resolve=>document.addEventListener(type,e=>resolve(e.detail),{once:true}));
const next = async test => {
  for (;;) {
    const msg = await once("wrela-frame");
    if (test(msg)) return msg;
  }
};

async function checkExecution(revision) {
  const script = document.querySelector('script[src$="/walk.js"]');
  const {unpack,Visitor,getPose} = await import(new URL("./walk-worker.js",script.src));
  const raw = await fetch("/bundle?serial="+revision.serial).then(r=>r.json());
  const bundle = await unpack(raw,revision);
  for (const key of ["shader","route","wasm","initial","manifest","view","tape","clock"]) {
    const corrupt = {...raw,files:{...raw.files,[key]:btoa("corrupt")}};
    let rejected=false;
    try { await unpack(corrupt,revision); }
    catch (e) { rejected = e.message==="Changed asset "+key; }
    require(rejected,"accepted stale "+key);
  }
  let rejected=false;
  try { await unpack({...raw,identity:raw.identity+" "},revision); }
  catch (e) { rejected=e.message==="The requested build changed"; }
  require(rejected,"accepted stale manifest");
  const expected = await fetch("/expected");
  if (expected.status===204) return {mutations:9};
  require(expected.ok,"missing replay");
  const trace = new Uint8Array(await expected.arrayBuffer());
  const actor = await Visitor.start(bundle,true);
  const poses = [];
  let offset = 0;
  do {
    const state = actor.snapshot();
    poses.push(getPose(actor.world,bundle.view));
    for (const part of ["state","input","output"]) {
      const data = state[part];
      for (let i=0; i<data.length; ++i, ++offset) {
        if (data[i]!==trace[offset]) {
          throw Error("mismatch at tick "+actor.tick+" "+part+" byte "+i+
                      ", expected "+trace[offset]+", got "+data[i]);
        }
      }
    }
    if (actor.tick===bundle.tape.ticks) break;
    actor.advance();
  } while (true);
  require(offset===trace.length,"trailing native trace");
  require(JSON.stringify(actor.recording())===JSON.stringify(bundle.tape),"changed input sequence");
  let exhausted=false;
  try { actor.advance(); } catch (e) { exhausted=e.message==="Replay exhausted"; }
  require(exhausted,"exhausted replay silently repeated");
  return {mutations:9,bytes:offset,poses};
}

let revision;
document.addEventListener("wrela-revision",({detail:d})=>{
  revision=d;
  post("revision",{...d,hidden:canvas().hidden});
});
document.addEventListener("wrela-fault",({detail:d})=>fail(d));
let first=true, expected;
document.addEventListener("wrela-present",async ({detail:d})=>{
  try {
    require(revision.build===d.build,"stale published build");
    const {assetManifest,...frame}=d;
    require(!canvas().hidden && canvas().width===d.width && canvas().height===d.height,
            "missing presentation surface");
    await post("present",{...frame,entry:revision.entry,workerUs:revision.workerUs,
                          linkUs:revision.linkUs,scanoutUs:revision.scanoutUs,
                          cartridgeUs:revision.cartridgeUs});
    if (first) {
      first=false;
      if (!d.paused) {
        const stopped = next(msg=>msg.paused);
        press("Space");
        await stopped;
      }
      const {poses,...trace} = await checkExecution(revision);
      expected = poses;
      const settled = next(msg=>msg.replay && msg.tick>=11 && !msg.paused);
      press("KeyR");
      await settled;
      const stopped = next(msg=>msg.paused && msg.replay);
      press("Space");
      const state = await stopped;
      if (expected) require(state.pose.toString()===expected[state.tick].toString(),"wrong replay pose");
      await post("checkpoint",{...state,...trace});
    }
    const pixels = once("wrela-pixels");
    press("KeyP");
    const raw = await pixels;
    require(raw.build===d.build && raw.paused,"stale or moving readback");
    const response = await fetch("/pixels?serial="+raw.serial+"&tick="+raw.tick, {
      method:"POST",body:raw.rgb
    });
    if (response.status===202) {
      const end = next(msg=>msg.paused && msg.finished);
      press("Space");
      const state = await end;
      require(state.pose.toString()===expected.at(-1).toString(),"wrong final replay pose");
      const live=next(msg=>!msg.replay && !msg.paused && msg.tick>state.tick);
      press("KeyR");
      const advanced=await live;
      const wait=next(msg=>msg.paused);
      press("Space");
      await wait;
      await post("finish",{end:state,live:advanced});
    }
  } catch(e) { fail(e); }
});
