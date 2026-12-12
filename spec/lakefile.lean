import Lake

open Lake DSL

package wrelaSpec where

@[default_target]
lean_lib WrelaSpec where

@[default_target]
lean_exe "wrela-oracle" where
  root := `WrelaSpec.Cli
