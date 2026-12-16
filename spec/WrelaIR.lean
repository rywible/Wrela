/-
  WrelaIR — Frozen 14-constructor ParIR, verified lowering, polyhedral SRAM tiling,
  ObservePipe/ScanoutCert, v128 SIMD lowering, and schedules (Phases 36–37).
-/
import WrelaLang
import WrelaIR.ParIR
import WrelaIR.ParLower
import WrelaIR.WordEval
import WrelaIR.ParPolyTile
import WrelaIR.ObserveRows
import WrelaIR.AuthoredFilm
import WrelaIR.PacketLens
import WrelaIR.ParToScalar
import WrelaIR.ParSchedules
import WrelaIR.ScalarIR
import WrelaIR.ScalarRewrites
import WrelaIR.WordOpt
import WrelaIR.OpticalMeraCert
