/-
  WrelaVerify — ParIR law verification, local adjoint identities, tape estimates
  and end-to-end soundness for the supported Wasm fragment.
-/
import WrelaBackends
import WrelaVerify.ParLawVerify
import WrelaVerify.ReadEffects
import WrelaVerify.ReductionRows
import WrelaVerify.FieldEffects
import WrelaVerify.SourceSum
import WrelaVerify.SourceLaws
import WrelaVerify.PrivateHistory
import WrelaVerify.PacketCodec
import WrelaVerify.ParAD
import WrelaVerify.OnlineGain
import WrelaVerify.EndToEndV2
import WrelaVerify.ColumnWasm
import WrelaVerify.ExecutionPlan
import WrelaVerify.WordRegion
import WrelaVerify.WordQuotient

import WrelaVerify.RayBounds
import WrelaVerify.ObserveGuard
import WrelaVerify.DeltaFlux
import WrelaVerify.OpticalRoot
import WrelaVerify.StripExact
import WrelaVerify.PacketLens
import WrelaVerify.AdjointPlan
import WrelaVerify.Discrimination
import WrelaVerify.Evidence
import WrelaVerify.Architecture
import WrelaVerify.Obligation
import WrelaVerify.HistoryLaw
import WrelaVerify.HistoryCommit
import WrelaVerify.HistoryExchange
import WrelaVerify.FirstStop
import WrelaVerify.ClockGate
import WrelaVerify.IndexedWord
import WrelaVerify.LineHalo
import WrelaVerify.LineAccess
import WrelaVerify.LineArtifact
import WrelaVerify.RankArtifact
import WrelaVerify.TileOperands
import WrelaVerify.TableMemory
import WrelaVerify.Phasor
import WrelaVerify.HashWord
import WrelaVerify.TableWord
import WrelaVerify.FloorPayment
import WrelaVerify.SightEnergy
import WrelaVerify.TwinTrack
import WrelaVerify.Apportion
import WrelaVerify.ConductionFace
import WrelaVerify.ConservationLedger
import WrelaVerify.RegionExchange
import WrelaVerify.SurfaceMotion
import WrelaVerify.Audit
