/-
  WrelaBackends — Parallel @workgroup_size(256) pure-integer WGSL backend on ParIR
  and certified WGSL text codec (Phases 36–37).
-/
import WrelaIR
import WrelaBackends.ParToWgsl
import WrelaBackends.WasmSound
import WrelaBackends.WgslCodec
import WrelaBackends.DirectWgsl
import WrelaBackends.PassRegression
import WrelaBackends.ObserveWasm
import WrelaBackends.LineTile
import WrelaBackends.TileArgs
import WrelaBackends.FilmModular
import WrelaBackends.WasmMulti
import WrelaBackends.BvhCode
import WrelaBackends.MultiPassFilm
import WrelaBackends.ParADCode
