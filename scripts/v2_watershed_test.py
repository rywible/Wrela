#!/usr/bin/env python3
"""Differential and save-to-verdict checks for the development catchment."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import queue
import select
import shutil
import subprocess
import tempfile
from time import perf_counter_ns as now

from v2_matrix import CLI, ORACLE, ROOT, digest, fingerprint, execution_evidence
from v2_seam import Trace, checked, require
from v2_walk import WEB, probe_server
from v2_walk_test import Probe, chrome, elapsed, log, receive, save, summary
from v2_watch_test import source_hash
from v2_watershed import ENTRY, FILES, CLOCK, package

LAWS = {"communities","inventory_bounds","oxygen_closed","soil_closed", "carbon_closed", "thermal_closed", "water_closed", "nutrient_closed"}


def prepare(folder, side=64):
    shutil.copytree(ROOT / "cartridges/std", folder / "std", dirs_exist_ok=True)
    entry = folder / "Catchment.Wrela"
    text = ENTRY.read_text()
    if side != 64:
        require(side == 4, side)
        # Same passes at each test tick. Crop the domain and bind each
        # original density to the new area. Keep the real 64x clock in
        # the mandatory full-size integration case below.
        for a,b in [
            ("grid2d(64,64)", "grid2d(4,4)"), ("& 63", "& 3"), ("!= 63", "!= 3"),
            (">> 6;", ">> 2;"), ("i - 64", "i - 4"), ("i + 64", "i + 4"),
            ("i >= 64", "i >= 4"), ("i < 4032", "i < 12"),
            ("deep = @64x", "deep = @1x"), ("upwind(to_i32(c),64)", "upwind(to_i32(c),4)"),
            *[(f"== {4096*d};", f"== {16*d};") for d in (320,192,7520,96,560)]
        ]:
            require(a in text, a)
            text = text.replace(a,b)
    entry.write_text(text)
    return entry


def mutate(src, law):
    site = {"water_closed":"store water[c] = liquid;",
            "thermal_closed":"store heat[c] = after - delta * 8;",
            "communities":"store grass[c] = grass[c] + Habitat__change(2,birth,spent);"}[law]
    require(src.count(site)==1,site)
    return src.replace(site,site[:-1]+" + 1;")


def monitor(report, ticks, period, failed=None):
    require(report["lawViolation"] == bool(failed) and set(report["lawMonitor"]) == LAWS, report)
    for name, law in report["lawMonitor"].items():
        broken = name==failed or (failed=="water_closed" and name=="oxygen_closed")
        require(law=={"firstFailedStep":1 if broken else None,
                      "samples":(ticks+period-1)//period},(name,law))
    require(report["checkedSteps"]==ticks and report["scheduledParSteps"]==ticks,report)


def compare(entry, small):
    ticks = 4 if small else 66
    start = now()
    abi,_ = checked("inspect",entry,"--stage","abi")
    out = entry.with_suffix(".wasm")
    checked("build",entry,"--target","v2","--out",out)
    artifacts = {s:fingerprint(out.with_suffix("."+s)) for s in ["wasm","wgsl"]}
    tile = out.with_suffix(".sram.wgsl")
    info,_ = checked("inspect",entry,"--stage","sram","--out",tile)
    tape = entry.with_suffix(".json")
    tape.write_text(json.dumps({"version":1,"ticks":ticks,"events":[]}))
    path = entry.with_suffix(".trace")
    result,ms = checked("run",entry,"--tape",tape,"--verify","tiled","--trace-out",path)
    execution_evidence(result,artifacts,result["adapter"],"wordRegions","tiled",ticks)
    monitor(result,ticks,1 if small else 64)
    require(result["abiHash"] == abi["abiHash"] and
            result["sram"]["artifactHash"]==fingerprint(tile)==info["artifactHash"],"wrong build")
    if not small:
        cut=info["pairedCut"]
        require(cut["lanes"]==4096 and cut["laneXor"]==1 and
                cut["sharedPass"]+1==cut["rows"] and info["passes"]==result["sram"]["passes"],cut)
    trace=Trace(abi,path.read_bytes())
    require(len(trace.frames)==ticks+1,"incomplete trace")
    size=abi["layout"]["stateBytes"]
    require(trace.frames[0][:size]==out.with_suffix(".state").read_bytes(),"initial mismatch")
    for t in range(1,ticks+1):
        if small or (t-1)%64==0:
            check_fields(trace,t,4 if small else 64,t if small else (t+63)//64)
        else:
            require(trace.frames[t][8:]==trace.frames[t-1][8:],("held data changed",t))
    log(side=4 if small else 64,ticks=ticks,activeSamples=result["lawMonitor"]["water_closed"]["samples"],
        entry=digest(entry),trace=digest(path),artifact=artifacts,pairedCut=info.get("pairedCut"),
        paths=result["verified"],bytes=size,runMs=ms,totalMs=elapsed(start,now()))
    return bytes(trace.frames[-1][:size])


def conduction(f, life, width):
    # Reconstruct the heat snapshot before conduction and the later
    # respiration step. Verify both the state feeding it and its effects.
    size=width**2
    flux=f["heat_flux"]
    before=[]
    capacities=[]
    temperatures=[]
    for i in range(size):
        gain=f["biomass"][i]-life[i]
        h=f["heat"][i]+8*gain-flux[i]
        c=96+f["water"][i]//8+(f["pore"][i]+gain)//8+f["ice"][i]//16
        offset=8+f["rock"][i]//512
        temp=Fraction(h,c)-offset
        require(8<=c<=886 and h>=0 and f["capacity"][i]==c and
                f["spare"][i]==h//4 and f["thermal"][i]==temp//1 and
                f["fraction"][i]==h%c,("thermal snapshot",i,h,c,temp))
        before.append(h)
        capacities.append(c)
        temperatures.append(temp)
    delta=Fraction(0)
    work=Fraction(0)
    stranded=Fraction(0)
    for i,t in enumerate(temperatures):
        neighbors=[j for j in (i-width,i-1,i+1,i+width)
                   if 0<=j<size and (j//width==i//width or j%width==i%width)]
        expected=0
        for face,j in zip("NWES",(i-width,i-1,i+1,i+width)):
            if j not in neighbors:
                require(f["heat"+face][i]==0,("heat boundary",i,face))
                continue
            gap=temperatures[j]-t
            # kappa = 1. Fraction -> int rounds toward zero.
            q=max(-(before[i]//4),
                  min(before[j]//4,int(gap)))
            require(f["heat"+face][i]==q,("integer face",i,face,f["heat"+face][i],q))
            expected+=q
            if i<j:
                work+=q*gap
                if q==0:
                    stranded=max(stranded,abs(gap))
        require(flux[i]==expected,("integer face",i,flux[i],expected))
        new=t+Fraction(expected,capacities[i])
        local=[t]+[temperatures[j] for j in neighbors]
        require(before[i]+expected>=0 and min(local)<=new<=max(local),
                ("temperature overshoot",i,min(local),new,max(local)))
        delta+=t*expected+Fraction(expected**2,2*capacities[i])
    require(sum(flux)==0 and 2*delta<=-work,("conduction descent",delta,work))
    return {"faces":2*width*(width-1),"transport":sum(x for x in flux if x>0),
            "twiceDeltaV":float(2*delta),"weightedFlux":float(work),
            "maxUnmovedGap":float(stranded)}


def check_soil_faces(f,old_soil,life,side):
    # Reconstruct the pre-erosion retention curve, then enumerate each
    # internal face only once. Use a paired debit/credit, independently
    # of the two gathers in the program.
    before=f["absorbed"]
    head=[(height+soil)//64+q-80-3*max(0,16-q)
          for height,soil,q in zip(f["rock"],old_soil,before,strict=True)]
    require(head==f["suction"],"wrong soil datum")
    moved=0
    expected=list(before)
    for i,a in enumerate(before):
        for j in (i+1,i+side):
            if j>=len(before) or (j==i+1 and j%side==0):
                continue
            lo,hi=(i,j) if head[i]<=head[j] else (j,i)
            q=min(3,max(0,(80-before[lo])//4),before[hi]//4,(head[hi]-head[lo])//20)
            expected[lo]+=q
            expected[hi]-=q
            moved+=q
    after=[a+b-d for a,b,d in zip(f["pore"],f["biomass"],life,strict=True)]
    require(sum(before)==sum(after),"subsurface leak")
    for i,(a,b) in enumerate(zip(after,expected,strict=True)):
        require(a==b and 0<=a<=176,("seep",i,a,b))
    return moved


def check_fields(trace,t,side,epoch):
    fields={key[6:]:trace.read(t,key) for key in trace.columns if key.startswith("field.")}
    count=side*side
    for key in ("water","ice","soil","vapour","bound","pore","load","biomass","stock","nutrient","heat"):
        require(min(fields[key])>=0,(key,"overdraft"))
    require(max(fields["water"])<=4096 and fields["epoch"]==[epoch]*count,"range or cadence")
    sums={k:sum(v) for k,v in fields.items()}
    require(sum(sums[k] for k in ("water","vapour","pore","ice","bound"))==320*count,"water")
    require(sums["soil"]+sums["load"]==192*count,"mobile soil")
    require(sums["heat"]+16*sums["vapour"]-4*sums["ice"]+8*sums["biomass"]==7520*count,"heat")
    result=conduction(fields,trace.read(t-1,"field.biomass"),side)
    moved=check_soil_faces(fields,trace.read(t-1,"field.soil"),trace.read(t-1,"field.biomass"),side)
    log(conduction=result,tick=t,side=side,capillary=moved)
    require(2*sums["stock"]+2*sums["oxygen"]+sums["biomass"]+sums["water"]+
            sums["vapour"]+sums["pore"]+sums["ice"]==560*count,"oxygen")
    for k in ("stock","nutrient"):
        require(sums[k]+sums["biomass"]==96*count,k)
    for i in range(count):
        guilds = [fields[k][i] for k in ("moss","grass","fern","sedge","shrub","alder","fir","litter")]
        require(min(guilds)>=0 and sum(guilds)==fields["biomass"][i],("tissue",i))
        require(fields["oxygen"][i]==24+fields["biomass"][i],("oxygen",i))
        require(fields["soil"][i]==192-fields["eroded"][i]+fields["deposited"][i],("bed",i))
        require(fields["flow"][i]==sum(fields["pipe"+d][i] for d in "NESW"),("flow",i))
        for d,other,offset,open_edge in [("N","S",-side,i>=side),("S","N",side,i<count-side),
                                        ("E","W",1,i%side<side-1),("W","E",-1,i%side>0)]:
            q=fields["pipe"+d][i]
            require(0<=q<=fields["offer"+d][i],("reservation",i,d))
            require(q==(fields["accept"+other][i+offset] if open_edge else 0),("edge",i,d))
            require(0<=fields["sand"+d][i]<=q,("load",i,d))
    # Enumerate perimeter cycles independently of the Wrela inverse map.
    covered=set()
    for lo in range(side//2):
        hi=side-1-lo
        cycle=([lo*side+x for x in range(lo,hi)] +
               [z*side+hi for z in range(lo,hi)] +
               [hi*side+x for x in range(hi,lo,-1)] +
               [z*side+lo for z in range(hi,lo,-1)])
        for a,b in zip(cycle,cycle[1:]+cycle[:1]):
            require(a not in covered,("duplicate carrier",a))
            covered.add(a)
            require(fields["vapour"][b]==fields["local_air"][b]+fields["airborne"][a],
                    ("air transfer",a,b))
            require(fields["air_credit"][a] in (0,1),("air residue",a))
    require(len(covered)==count,"carrier hole")
    if side==64:
        require(any(a!=b for a,b in zip(fields["local_air"],fields["airborne"])),
                "spatially flat air transport")
        require(min(sums[k] for k in ("rain","flow","water","load","eroded"))>0,"inactive chart")


def reject_rounded_heat(entry):
    module=entry.parent/"std/matter.Wrela"
    original=module.read_text()
    try:
        mutant=original.replace("gap - shave","gap - 0").replace("gap) - trim","gap) - 0")
        require(mutant!=original,"missing thermal edge")
        module.write_text(mutant)
        # The energy sum and all execution backends still agree. The
        # independently reconstructed rational edges must disagree.
        try:
            compare(entry,True)
        except AssertionError as ex:
            detail=ex.args[0]
            if not isinstance(detail,tuple) or detail[0]!="integer face":
                raise
            log(rejectedRounding=detail)
            return
        raise AssertionError("accepted rounded heat")
    finally:
        module.write_text(original)


def reject_soil_rounding(entry):
    module=entry.parent/"std/world_regions.Wrela"
    original=module.read_text()
    try:
        wrong=original.replace("if head_b < head_a { 0 - magnitude } else { magnitude }",
                               "(head_b - head_a) / 20")
        require(wrong!=original,"missing signed face")
        module.write_text(wrong)
        # Keep the observed counterexample. At activation one the 4x4
        # fixture need not include wet neighbours. Check its first leak.
        report,ms=checked("run",entry,"--ticks","32","--verify","wasm",code=1)
        first=report["lawMonitor"]["water_closed"]["firstFailedStep"]
        require(report["lawViolation"] and first and first<=32,("soil rounding",first))
        log(rejection="unpaired soil rounding",firstFailedStep=first,ms=ms)
    finally:
        module.write_text(original)


def reject(entry):
    for law in ("water_closed","thermal_closed","communities"):
        path=entry.with_name("Leak.Wrela")
        path.write_text(mutate(entry.read_text(),law))
        result,ms=checked("run",path,"--ticks","2","--verify","wasm",code=1)
        monitor(result,2,1,law)
        log(rejection=law,firstFailedStep=1,ms=ms)


def watch(entry, mode, samples):
    original=entry.read_text()
    failure=mutate(original,"water_closed")
    warmups=5 if samples>=30 else 0
    cmd=[CLI,"watch",entry,"--verify",mode,"--ticks","2","--oracle",ORACLE]
    start=now()
    with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,bufsize=0) as p:
        try:
            def read(src,failed):
                require(select.select([p.stdout],[],[],15)[0],"watch timeout")
                event=json.loads(p.stdout.readline())
                require(event["entryHash"]==source_hash(src) and event["ok"]!=failed,event)
                r=event["result"]
                monitor(r,2,1,"water_closed" if failed else None)
                if mode=="tiled":
                    require(len(r["verified"])==6 and r["hardwareExecuted"] and
                            r["adapter"]["backend"]=="Metal" and r["sram"]["pairs"]==1,r)
                return event["worker"]
            worker=read(original,False)
            cold=elapsed(start,now())
            log(coldMs=cold,worker=worker,mode=mode)
            times={"leak":[],"restore":[]}
            for i in range(samples+warmups):
                for kind,src in (("leak",failure),("restore",original)):
                    t=save(entry,src)
                    require(read(src,kind=="leak")==worker,"worker changed")
                    ms=elapsed(t,now())
                    if i>=warmups:
                        times[kind].append(ms)
                        log(mode=mode,case=kind,saveToVerdictMs=ms)
            log(mode=mode,warmups=warmups,**{k:summary(t) for k,t in times.items()})
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=5)


class BasinProbe(Probe):
    def do_GET(self):
        if self.path=="/probe.js":
            return self.send_bytes(Path(__file__).with_name("v2_watershed_probe.js").read_bytes(),
                                   "text/javascript")
        return super().do_GET()


def browser(folder,entry,expected,samples):
    web=folder/"web"
    web.mkdir()
    shutil.copyfile(WEB/"worker.js",web/"worker.js")
    shutil.copyfile(Path(__file__).with_name(FILES[1]),web/FILES[1])
    (web/"index.html").write_text('<!doctype html><head></head><body></body>')
    src=entry.read_text()
    reference=hashlib.sha256(expected).hexdigest() if expected else None
    cold=now()
    with probe_server(None,None,entry=entry,route=CLOCK,web=web,handler=BasinProbe,
                names=FILES,package=package) as server:
        server.events=queue.Queue()
        with chrome(folder,f"http://127.0.0.1:{server.server_port}/?speed=256&stop=66"):
            t,initial=receive(server,"sampled")
            log(coldMs=elapsed(cold,t),**initial)
            if reference:
                require(initial["state"]==reference,("native mismatch",reference,initial))
            _,controls=receive(server,"controls")
            require(controls["mutations"]==5 and controls["wideFailure"] and
                    controls["negativeFailure"],controls)
            log(**controls)
            last=initial["serial"]
            warmups=5 if samples>=30 else 0
            times={"rejected":[],"sampled":[]}
            for i in range(samples+warmups):
                for case,text in [("rejected",mutate(src,"water_closed")),("sampled",src)]:
                    start=save(entry,text)
                    stamp,obs=receive(server,case)
                    meta=server.revisions.current
                    require(obs["serial"]==meta["serial"]>last and meta["entry"]==source_hash(text),
                            ("stale result",obs,meta))
                    last=obs["serial"]
                    if case=="rejected":
                        require("water_closed failed at tick 1 by 4096" in obs["reason"] and
                                obs["discarded"],obs)
                    else:
                        require(obs["state"]==initial["state"] and
                                obs["build"]==initial["build"]==meta["build"],obs)
                    if i>=warmups:
                        ms=elapsed(start,stamp)
                        times[case].append(ms)
                        log(case=case,serial=last,saveToVerdictMs=ms)
            log(browser=True,warmups=warmups,**{k:summary(t) for k,t in times.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true",help="compare 66 full-size ticks and browser state")
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--browser",action="store_true")
    parser.add_argument("--samples",type=int,default=1)
    args=parser.parse_args()
    require(args.samples>0,"positive sample count")
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        small=prepare(folder,4)
        reject(small)
        reject_soil_rounding(small)
        reject_rounded_heat(small)
        compare(small,True)
        if args.watch:
            for mode in ("wasm","tiled"):
                watch(small,mode,args.samples)
        if args.verify or args.browser:
            entry=prepare(folder,64)
            expected=compare(entry,False) if args.verify else None
            browser(folder,entry,expected,args.samples)


if __name__=="__main__":
    main()
