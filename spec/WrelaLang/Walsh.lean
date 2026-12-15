/- The unscaled H8 butterfly shared by source optics, ParIR and scanout. -/
namespace WrelaIR

/-- Exact 8-point pure-integer Fast Walsh-Hadamard Transform (`H_8 x`, 3 butterfly stages,
    Fino & Algazi 1976). Self-adjoint and orthogonal: `fwht8 (fwht8 x) = 8 • x`. -/
def fwht8 (xs : List Int) : List Int :=
  let v := (xs ++ List.replicate 8 0).take 8
  match v with
  | [x0, x1, x2, x3, x4, x5, x6, x7] =>
      -- Stage 1 (stride 1)
      let a0 := x0 + x1; let a1 := x0 - x1
      let a2 := x2 + x3; let a3 := x2 - x3
      let a4 := x4 + x5; let a5 := x4 - x5
      let a6 := x6 + x7; let a7 := x6 - x7
      -- Stage 2 (stride 2)
      let b0 := a0 + a2; let b1 := a1 + a3
      let b2 := a0 - a2; let b3 := a1 - a3
      let b4 := a4 + a6; let b5 := a5 + a7
      let b6 := a4 - a6; let b7 := a5 - a7
      -- Stage 3 (stride 4)
      [ b0 + b4, b1 + b5, b2 + b6, b3 + b7,
        b0 - b4, b1 - b5, b2 - b6, b3 - b7 ]
  | _ => List.replicate 8 0

end WrelaIR
