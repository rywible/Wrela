import WrelaVerify.LiveDeltaCredit

private def parsed (body : String) : Bool :=
  match WrelaLang.declSpanParseUnit "<DeltaNet mutation control>" body.toUTF8 with
  | .ok _ => true
  | .error _ => false

/-- Recheck fresh .Wrela source bytes at gate time, even when Lake reuses
    the proof object's cache. The proof guard cares about parsed step
    signatures and bodies, not whitespace/comments or a repository hash. -/
def main : IO UInt32 := do
  let mind ← IO.FS.readFile "../cartridges/std/mind_trainer.Wrela"
  let latent ← IO.FS.readFile "../cartridges/std/byte_latent_mind.Wrela"
  let guard := fun (m l : String) => WrelaVerify.LiveDeltaCredit.liveSourceMatches m.toUTF8 l.toUTF8
  unless guard mind latent do
    IO.eprintln "DeltaNet checked source drifts from the proved rails, scales or reset law"
    return 1
  unless guard (mind ++ "\n// Non-semantic formatting control\n") latent do
    IO.eprintln "DeltaNet source proof bridge depends on formatting"
    return 1
  let mutants := [
    mind.replace "state_cell * 32400" "state_cell * 32401",
    mind.replace "deltanet_episode_write_shift() -> i32 { 14 }"
      "deltanet_episode_write_shift() -> i32 { 15 }",
    mind.replace "control & 256" "control & 512"]
  for mutant in mutants do
    unless mutant != mind && parsed mutant && !guard mutant latent do
      IO.eprintln "DeltaNet proof bridge missed a checked-body mutation"
      return 1
  let shadow := latent.replace "module ByteLatentMind {"
    "module ByteLatentMind {\n  step deltanet_episode_dot_shift() -> i32 { 13 }\n"
  unless shadow != latent && parsed shadow && !guard mind shadow do
    IO.eprintln "DeltaNet proof bridge missed a source-resolution override"
    return 1
  IO.println "live DeltaNet checked source: canonical shapes, formatting control, 3 semantic mutants, override guard"
  return 0
