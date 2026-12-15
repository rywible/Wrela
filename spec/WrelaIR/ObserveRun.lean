/- Observe a snapshot in separate work buffers. The public byte stream
   is read from the executed ParIR. The independent direct ray evaluator
   is a differential check and never supplies replacement pixels. -/
import WrelaIR.ParObserve

namespace WrelaIR.Observation
open WrelaLang WrelaCore

def work (p : ParProg) (m : Mem) : Mem :=
  let l := p.layout.memLayout
  {m with
    output := zeroBytes l.outputBytes
    scratch := zeroBytes l.scratchBytes
    evalSeg := zeroBytes l.evalBytes}

def execute (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert) :
    Option (Mem × BitVec 64) :=
  if checkScanoutCert p t c then evalParIR p (work p m) else none

theorem execute_preserves (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert)
    {out : Mem} {digest : BitVec 64} (ok : execute p m t c = some (out,digest)) :
    out.state = m.state ∧ digest = stateHash m := by
  unfold execute at ok
  split at ok <;> try contradiction
  exact observePipe_readOnly_stateHash p (work p m) out digest t c (by assumption) ok

def rgba (lay : SoaLayout) (out : Mem) (t : ObserveTarget) : List UInt32 :=
  (List.range t.displayPixels).map fun i =>
    UInt32.ofNat (readColU32 lay out (displayCol t).colPrefix i)

def wht (frame : ObserveFrameResult) : ByteArray :=
  ofBytesList (frame.whtTiles.flatMap fun x => encodeLEBytes 4 (x % 4294967296).toNat)

def readback (lay : SoaLayout) (out : Mem) (t : ObserveTarget) : ByteArray :=
  match t with
  | .humanScanout .. => ofBytesList ((rgba lay out t).flatMap unpackRgb8)
  | .agentSensorium .. => out.scratch

def expected (ref : ObserveFrameResult) : ObserveTarget → ByteArray
  | .humanScanout .. => ofBytesList ref.rgb
  | .agentSensorium .. => wht ref

structure Receipt where
  payload : ByteArray
  rgbHash : UInt64
  stateDigest : BitVec 64

def compare (p : ParProg) (m : Mem) (t : ObserveTarget) (c : ScanoutCert) :
    Option Receipt := do
  let (out,digest) ← execute p m t c
  let ref := evalObservePipe p m t c
  let actual := readback p.layout out t
  guard (out.state == m.state && digest == stateHash m && actual == expected ref t)
  if let .humanScanout .. := t then
    guard (rgba p.layout out t == ref.rgbaPacked &&
      fnv1a64 (byteList actual) == ref.frameHash)
  return ⟨actual,ref.frameHash,digest⟩

end WrelaIR.Observation
