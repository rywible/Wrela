import Lake

open Lake DSL

package wrelaSpec where

@[default_target]
lean_lib WrelaSpec where

lean_lib WrelaFfi where

@[default_target]
lean_exe "wrela-oracle" where
  root := `WrelaSpec.Cli

@[default_target]
lean_exe "wrela-dst" where
  root := `WrelaSpec.Dst

@[default_target]
lean_exe "wrela-lemma-search" where
  root := `WrelaSpec.LemmaSearch
