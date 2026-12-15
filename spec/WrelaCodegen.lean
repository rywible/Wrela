import WrelaIR.ScalarRewrites
import WrelaSpec.CompileProd
import WrelaSpec.WireGen

/-- Generate the guarded rule catalog, or the framed worker bindings. -/
def main (args : List String) : IO Unit := do
  if args == ["--oracle-frame"] then
    IO.print WrelaSpec.WireGen.generate
    return
  unless args.isEmpty do throw (IO.userError "usage: wrela-codegen [--oracle-frame]")
  IO.print WrelaIR.emitGeneratedRulesRs
  IO.println ("\npub const RULE_CATALOG_JSON: &str = r#\"" ++ WrelaSpec.exportRewriteCatalogJson ++ "\"#;")
