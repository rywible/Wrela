import WrelaIR.ScalarRewrites
import WrelaSpec.CompileProd

/-- Generate the exact guarded rules that the Lean replay checker recognizes. -/
def main : IO Unit := do
  IO.print WrelaIR.emitGeneratedRulesRs
  IO.println ("\npub const RULE_CATALOG_JSON: &str = r#\"" ++ WrelaSpec.exportRewriteCatalogJson ++ "\"#;")
