// Thin browser host. Forward input, pace the worker and expose test events.
// Only the Wrela scanout pipeline has a handle to the presentation texture.
const canvas = document.getElementById("scene");
const worker = new Worker(new URL("./walk-worker.js", import.meta.url), {type:"module"});
const shell = new URL(import.meta.url).pathname.split("/").at(-2);
const now = () => performance.timeOrigin + performance.now();
const send = (type, extra={}) => worker.postMessage({type, time:now(), ...extra});
const emit = (name, detail) => document.dispatchEvent(new CustomEvent("wrela-"+name,{detail}));
const keys = new Set();
let serial=-1, current, frame, requested=false, playing=false, active=false;
let turn=0, tilt=0, buttons=0, dragging=false, pointer=[0,0], padPressed=false;

function clear() {
  keys.clear();
  turn=tilt=buttons=0;
  dragging=false;
}
function pause() {
  clear();
  if (document.pointerLockElement===canvas) document.exitPointerLock();
  if (active && playing) {
    playing=false;
    send("pause");
  }
}
function invalidate() {
  active=playing=false;
  canvas.hidden=true;
  clear();
}
function fault(message) {
  invalidate();
  console.error(message);
  emit("fault",message);
}
worker.onerror = e => fault(e.message);
worker.onmessage = ({data:m}) => {
  if (m.type==="ready") { requested=false; return; }
  if (m.type==="error" && m.serial===-1) return fault(m.error);
  if (m.serial!==serial) return;
  if (m.type==="error") return fault(m.error);
  if (m.type==="compiled") { current=m; return; }
  if (m.type==="pixels") { emit("pixels",m); return; }
  if (m.type==="recording") { emit("recording",m); return; }
  if (m.type!=="frame" && m.type!=="status") return;
  frame=m;
  if (m.first) {
    active=true;
    canvas.hidden=false;
    requestAnimationFrame(()=>requestAnimationFrame(t=>{
      if (active && m.serial===serial) emit("present",{...current,...m,callback:performance.timeOrigin+t});
    }));
  }
  playing=active && !m.paused;
  if (document.hidden) pause();
  emit("frame",m);
};

async function changes() {
  for (;;) {
    try {
      const req=await fetch("./changes?after="+serial,{cache:"no-store"});
      if (!req.ok) throw Error("Development server unavailable");
      const next=await req.json();
      if (next.serial===serial) continue;
      serial=next.serial;
      invalidate();
      if (next.shell && next.shell!==shell) { location.reload(); return; }
      send("revision",{revision:next});
      if (next.status==="error") console.error(next.error);
      emit("revision",next);
    } catch (e) {
      serial=-1;
      send("revision",{revision:{serial,status:"error"}});
      fault(e.message);
      await new Promise(resolve=>setTimeout(resolve,750));
    }
  }
}

function takeover() { if (active && frame.replay) send("take"); }
addEventListener("keydown",e=>{
  if (!active || e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  const k=e.code;
  if (k==="Escape") { clear(); document.exitPointerLock?.(); return; }
  if (k==="Space") { e.preventDefault(); if (playing) pause(); else send(frame.finished?"take":"resume"); return; }
  if (k==="KeyR") { clear(); send(frame.replay?"take":"replay"); return; }
  if (k==="Home") { clear(); send("reset"); return; }
  if (k==="KeyP") { send("readback"); return; }
  if (k==="KeyI") { console.info(current,frame); return; }
  if (k==="KeyT") { send("recording"); return; }
  if (k==="KeyC" || k==="KeyE") { takeover(); buttons|=2; return; }
  if (k==="KeyF") { takeover(); buttons|=4; return; }
  if (k==="KeyL") { takeover(); buttons|=8; return; }
  if (["KeyX","KeyW","KeyA","KeyS","KeyD","ArrowLeft","ArrowRight","ArrowUp","ArrowDown","ShiftLeft","ShiftRight"].includes(k)) {
    e.preventDefault();
    takeover();
    keys.add(k);
  }
});
addEventListener("keyup",e=>keys.delete(e.code));
canvas.onpointerdown=async e=>{
  if (e.button!==0 || !active) return;
  takeover();
  if (e.pointerType==="mouse" && canvas.requestPointerLock && !e.shiftKey) {
    try { await canvas.requestPointerLock(); return; } catch { /* Drag fallback. */ }
  }
  canvas.setPointerCapture(e.pointerId);
  dragging=true;
};
canvas.onlostpointercapture=()=>dragging=false;
document.addEventListener("pointerlockchange",clear);
canvas.onpointermove=e=>{
  pointer=[e.offsetX,e.offsetY];
  if (!playing || (!dragging && document.pointerLockElement!==canvas)) return;
  turn+=Math.round(e.movementX*24);
  tilt+=Math.round(e.movementY*24);
};
addEventListener("blur",pause);
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
addEventListener("gamepaddisconnected",()=>{padPressed=false; pause();});
function poll(t) {
  requestAnimationFrame(poll);
  if (!active || !playing || requested || document.hidden) return;
  const down=key=>Number(keys.has(key));
  const pad=navigator.getGamepads?.().find(p=>p?.connected && p.mapping==="standard");
  const axis=i=>Math.abs(pad?.axes[i])>.16 ? pad.axes[i] : 0;
  if (pad?.buttons[0]?.pressed && !padPressed) buttons|=2;
  padPressed=pad?.buttons[0]?.pressed;
  if (pad && (axis(0)||axis(1)||axis(2)||axis(3)||buttons)) takeover();
  const controls={
    side:down("KeyD")-down("KeyA")+axis(0), forward:down("KeyW")-down("KeyS")-axis(1),
    turn,tilt,pan:down("ArrowRight")-down("ArrowLeft")+axis(2),
    pitch:down("ArrowDown")-down("ArrowUp")+axis(3),
    buttons:buttons|(down("ShiftLeft")||down("ShiftRight")||Number(!!pad?.buttons[10]?.pressed))
  };
  turn=tilt=buttons=0;
  requested=true;
  send("paint",{time:performance.timeOrigin+t,rate:keys.has("KeyX")?512:1,controls,pointer,focus:document.hasFocus(),
    size:[current.width,current.height,devicePixelRatio]});
}
if (canvas.transferControlToOffscreen) {
  const surface=canvas.transferControlToOffscreen();
  worker.postMessage({type:"boot",canvas:surface},[surface]);
  changes();
  requestAnimationFrame(poll);
} else fault("A transferable canvas is required");
