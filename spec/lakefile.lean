import Lake

open Lake DSL

package wrelaSpec where

-- Five acyclic deep-architecture libraries (Phases 33–39)
@[default_target]
lean_lib WrelaCore where

@[default_target]
lean_lib WrelaLang where

@[default_target]
lean_lib WrelaIR where

@[default_target]
lean_lib WrelaBackends where

@[default_target]
lean_lib WrelaVerify where

-- Legacy compatibility umbrella (migrated incrementally through Phases 34–39)
@[default_target]
lean_lib WrelaSpec where

@[default_target]
lean_exe "wrela-oracle" where
  root := `WrelaSpec.Cli

@[default_target]
lean_exe "wrela-dst" where
  root := `WrelaSpec.Dst

@[default_target]
lean_exe "wrela-lemma-search" where
  root := `WrelaSpec.LemmaSearch

lean_exe "wrela-codegen" where
  root := `WrelaCodegen

lean_exe "wrela-profile" where
  root := `WrelaProfile

@[default_target]
lean_exe "wrela-discriminate" where
  root := `WrelaDiscriminate
