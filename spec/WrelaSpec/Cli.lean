import WrelaSpec.OracleWorker
import WrelaCore.OracleFrame

namespace WrelaSpec

private def inspectOnce (op : UInt8) (args : List String) : IO UInt32 := do
  let some path := flagVal args "--source" | return ← usage "check|inspect --source F [--stage S] [--out F]"
  let some src ← readFileBytes path | return 1
  let (status, metadata, artifact) := dispatchFrame (op, src, ((flagVal args "--stage").getD "elab").toUTF8)
  IO.println ((String.fromUTF8? metadata).getD "{}")
  if status != 0 then return 1
  if let some out := flagVal args "--out" then
    if artifact.isEmpty then return 1
    IO.FS.writeBinFile out artifact
  return 0

def cliMain (args : List String) : IO UInt32 :=
  match args with
  | "gen" :: rest => genCmd rest
  | "eval" :: rest => evalCmd rest
  | "parse-check" :: rest => parseCheckCmd rest
  | "parse-decl" :: rest => parseDeclCmd rest
  | "decl-gen-cov" :: rest => declGenCovCmd rest
  | "check-decl" :: rest => checkDeclCmd rest
  | "check-v2" :: rest => checkV2Cmd rest
  | "check-module" :: rest => checkModuleCmd rest
  | "manifest-v2" :: rest => manifestV2Cmd rest
  | "eval-v2" :: rest => evalV2Cmd rest
  | "par-v2" :: rest => parV2Cmd rest
  | "lower-decl" :: rest => lowerDeclCmd rest
  | "lower-bundle" :: rest => lowerBundleCmd rest
  | "decl-godel-check" :: rest => declGodelCheckCmd rest
  | "verify" :: rest => verifyCmd rest
  | "compile" :: rest => compileCmd rest
  | "compile-wgsl" :: rest => compileWgslCmd rest
  | "compile-par-wgsl" :: rest => compileParWgslCmd rest
  | "compile-simd-loop" :: rest => compileSimdLoopCmd rest
  | "godel-check" :: rest => godelCheckCmd rest
  | "godel-switch" :: rest => godelSwitchCmd rest
  | "export-rules" :: _ => exportRulesCmd
  | "export-rvsdg" :: rest => exportRvsdgCmd rest
  | "certify-candidate" :: rest => certifyCandidateCmd rest
  | "promote-combinator" :: rest => promoteCombinatorCmd rest
  | "check-poly-tile" :: rest => checkPolyTileCmd rest
  | "check-decl-abi" :: rest => checkDeclAbiCmd rest
  | "check-law-cert" :: rest => checkLawCertCmd rest
  | "prove-laws" :: rest => proveLawsCmd rest
  | "lower-adjoint" :: rest => lowerAdjointCmd rest
  | "framed-worker" :: _ => framedWorker
  | "check" :: rest => inspectOnce 1 rest
  | "inspect" :: rest => inspectOnce 2 rest
  | _ => usage "<gen|eval|parse-check|parse-decl|decl-gen-cov|check-decl|lower-decl|lower-bundle|decl-godel-check|verify|compile|compile-wgsl|compile-par-wgsl|compile-simd-loop|godel-check|godel-switch|export-rules|export-rvsdg|certify-candidate|promote-combinator|check-poly-tile|check-decl-abi|check-law-cert|prove-laws|lower-adjoint|check|inspect|framed-worker> [options]"

end WrelaSpec

/-- Executable entry point (top-level `main`). -/
def main (args : List String) : IO UInt32 :=
  WrelaSpec.cliMain args
