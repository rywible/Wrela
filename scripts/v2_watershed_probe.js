// Test only the real Wasm cartridge, clock, pause, readout and invalidation.
// Frame pixels and camera movement are checked by v2_walk_probe.js.
const post=(type,data={})=>fetch("/probe",{method:"POST",body:JSON.stringify({...data,type})});
const fail=e=>post("fatal",{error:String(e?.stack??e)});
addEventListener("error",e=>fail(e.error ?? e.message));
addEventListener("unhandledrejection",e=>fail(e.reason));
const require=(ok,message)=>{if(!ok)throw Error(message);};
const sample=async bytes=>{
  const buf=new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
  return Array.from(buf,n=>n.toString(16).padStart(2,"0")).join("");
};
let serial=-1, first=true, revision, worker;
let next;
async function watch(){
  for(;;){
    const r=await fetch("/changes?after="+serial).then(r=>r.json());
    if(r.serial===serial)continue;
    revision=r;
    serial=r.serial;
    if(r.status==="error")throw Error(r.error);
    if(r.status!=="ready")continue;
    const path="/shell/"+r.shell+"/v2_watershed_worker.js";
    if(!worker){
      worker=new Worker(path,{type:"module"});
      worker.onmessage=({data:d})=>{if(d.serial===serial)receive(d,path).catch(fail)};
      worker.onerror=e=>fail(e.message);
    }
    worker.postMessage({type:"revision",revision:r,speed:256,until:66});
  }
}
async function receive(d,path){
  if(d.type==="error")return post("rejected",{serial,reason:d.error,discarded:!d.state});
  if(d.type!=="frame"||!d.paused)return;
  if(next){const resolve=next;next=null;resolve(d);return}
  require(d.tick===66 && d.epoch===2,"wrong cutoff");
  const state=await sample(d.state);
  require(d.serial===serial,"superseded sample");
  await post("sampled",{state,tick:d.tick,serial,build:revision.build,slips:d.slips});
  if(!first)return;
  first=false;
  const {openWorld}=await import(path);
  const bundle=await fetch("/bundle?serial="+d.serial).then(r=>r.json());
  for(const key of ["wasm","initial","manifest","clock","readout"]){
    let rejected=false;
    try{await openWorld({...bundle,files:{...bundle.files,[key]:btoa("damaged")}},revision);}
    catch(e){rejected=e.message==="Changed asset "+key;}
    require(rejected,"accepted damaged "+key);
  }
  const pending=new Promise(resolve=>{next=resolve});
  worker.postMessage({type:"next",serial});
  const end=await pending;
  require(end.tick===129&&end.epoch===3&&end.controls>d.controls,"step overshot activation");
  const other=await openWorld(bundle,revision);
  for(let i=0;i<end.tick;i++)other.world.tick();
  require(await sample(other.world.state())===await sample(end.state),"camera or pause changed world");
  const initial=other.world.state();
  const before=await sample(initial);
  const read=(buf,name)=>{
    const c=other.columns.find(col=>col.name==="field."+name);
    return new Int32Array(buf.buffer,buf.byteOffset+c.off,c.card);
  };
  const probes=other.readout.sample(initial,end.tick);
  for(const name of ["rain","water","load","eroded","biomass","deposited","flow","vapour","ice","pore"]){
    const total=read(initial,name).reduce((a,b)=>a+BigInt(b),0n);
    require(probes["total_"+name]===total,"wrong readout "+name);
  }
  const reject=(buf,reason)=>{
    let error="";
    try{other.readout.sample(buf,end.tick);}catch(e){error=e.message;}
    require(error===reason,"readout accepted mutation or failed for another reason: "+error);
  };
  // Four positive errors invisible to a sum modulo 2^32.
  const wide=initial.slice();
  for(let j=0;j<4;++j) read(wide,"stock")[j]+=1073741824;
  reject(wide,"carbon_closed failed at tick 129 by 4294967296");
  const negative=initial.slice();
  read(negative,"rain")[17]=-1;
  reject(negative,"inventory_bounds failed at tick 129 by 1");
  require(await sample(initial)===before && await sample(other.world.state())===before,
    "readout changed cartridge state");
  await post("controls",{mutations:5,wideFailure:true,negativeFailure:true,pausedAt:66,next:end.tick,slips:end.slips});
}
watch().catch(fail);
