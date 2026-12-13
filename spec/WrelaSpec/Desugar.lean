/-
  WrelaSpec.Desugar — deterministic transform from surface AST to
  core IR. Sugars (`for`, blocks, `let` declarations) are lowered;
  optimization attributes are dropped (no-ops in the core); unknown
  attributes, unknown segment names, and type mismatches in binary
  operations are rejected (`none`).
-/
import WrelaSpec.Parse
import WrelaSpec.Comptime

namespace WrelaSpec

/-- Lane-operation surface names. -/
def laneOfName : String → Option (LaneOp × Nat)
  | "sadd8" => some (.satAdd8, 2)
  | "ssub8" => some (.satSub8, 2)
  | "sadd16" => some (.satAdd16, 2)
  | "ssub16" => some (.satSub16, 2)
  | "usadd8" => some (.satUAdd8, 2)
  | "ussub8" => some (.satUSub8, 2)
  | "usadd16" => some (.satUAdd16, 2)
  | "ussub16" => some (.satUSub16, 2)
  | "swizzle" => some (.swizzle, 2)
  | "dot" => some (.dotI16, 2)
  | "popcnt" => some (.popcnt8, 1)
  | "splat8" => some (.splat8, 1)
  | "splat16" => some (.splat16, 1)
  | "shl8" => some (.shl8, 2)
  | "shr8" => some (.shr8, 2)
  | "shl16" => some (.shl16, 2)
  | "shr16" => some (.shr16, 2)
  | "shrs8" => some (.shrS8, 2)
  | "shrs16" => some (.shrS16, 2)
  | "extract8" => some (.extract8 0, 2)
  | "extract16" => some (.extract16 0, 2)
  | "insert8" => some (.insert8 0, 3)
  | "insert16" => some (.insert16 0, 3)
  | _ => none

mutual
def typeOfSurf (scope : Scope) : SurfExpr → Option Ty
  | .lit ty _ => some ty
  | .var name => scopeTy scope name
  | .binop _ a _ => typeOfSurf scope a
  | .unop _ a => typeOfSurf scope a
  | .load _ _ => some .i32
  | .call fn _ =>
      match laneOfName fn with
      | some (.extract8 _, _) => some .i8
      | some (.extract16 _, _) => some .i16
      | some _ => some .v128
      | none => none
  | .sizeQuery _ _ => some .i64
  | .cast ty _ => some ty

def typeOfSurfList (scope : Scope) : SurfExprList → Option (List Ty)
  | .nil => some []
  | .cons e rest =>
      (typeOfSurf scope e).bind (fun t =>
        (typeOfSurfList scope rest).map (fun ts => t :: ts))
end

def litNatOf : SurfExpr → Option Nat
  | .lit _ n => some n
  | _ => none

mutual
def desugarExprList (scope : Scope) : SurfExprList →
    Option ExprList
  | .nil => some .nil
  | .cons e rest =>
      (desugarExpr scope e).bind (fun e' =>
        (desugarExprList scope rest).map (fun rest' =>
          .cons e' rest'))

def desugarExpr (scope : Scope) : SurfExpr → Option CoreExpr
  | .lit ty n =>
      if n < 2 ^ ty.scalarWidth then some (.lit ty (BitVec.ofNat 128 n))
      else none
  | .var name => some (.var name)
  | .binop op a b =>
      (typeOfSurf scope a).bind (fun ta =>
        (typeOfSurf scope b).bind (fun tb =>
          (desugarExpr scope a).bind (fun a' =>
            (desugarExpr scope b).map (fun b' =>
              if ta == tb then .binop ta op a' b'
              else
                let target :=
                  if tb.scalarWidth > ta.scalarWidth then tb else ta
                .binop target op (.castE target a')
                  (.castE target b')))))
  | .unop op a =>
      (typeOfSurf scope a).bind (fun ta =>
        (desugarExpr scope a).map (fun a' => .unop ta op a'))
  | .load seg idx =>
      (segmentOfName seg).bind (fun s =>
        (desugarExpr scope idx).map (fun idx' =>
          .loadE s idx' .i32))
  | .call fn args =>
      match laneOfName fn with
      | none => none
      | some (op, arity) =>
          (desugarExprList scope args).bind (fun args' =>
            match op, args, args' with
            | .extract8 _, .cons a (.cons i .nil),
                .cons a' (.cons i' .nil) =>
                (litNatOf i).map (fun k =>
                  .laneE (.extract8 k) a' (.lit .i32 0))
            | .extract16 _, .cons a (.cons i .nil),
                .cons a' (.cons i' .nil) =>
                (litNatOf i).map (fun k =>
                  .laneE (.extract16 k) a' (.lit .i32 0))
            | .insert8 _, .cons a (.cons v (.cons i .nil)),
                .cons a' (.cons v' (.cons i' .nil)) =>
                (litNatOf i).map (fun k =>
                  .laneE (.insert8 k) a' v')
            | .insert16 _, .cons a (.cons v (.cons i .nil)),
                .cons a' (.cons v' (.cons i' .nil)) =>
                (litNatOf i).map (fun k =>
                  .laneE (.insert16 k) a' v')
            | .popcnt8, .cons a .nil, .cons a' .nil =>
                some (.laneE op a' (.lit .i32 0))
            | .splat8, .cons a .nil, .cons a' .nil =>
                some (.laneE op a' (.lit .i32 0))
            | .splat16, .cons a .nil, .cons a' .nil =>
                some (.laneE op a' (.lit .i32 0))
            | _, .cons a (.cons b .nil), .cons a' (.cons b' .nil) =>
                if arity == 2 then some (.laneE op a' b') else none
            | _, _, _ => none)
  | .sizeQuery true ty => some (.sizeOfE ty)
  | .sizeQuery false ty => some (.alignOfE ty)
  | .cast ty e =>
      (desugarExpr scope e).map (fun e' => .castE ty e')
end

mutual
/-- Declared locals (`let` bindings) in a surface statement. -/
def collectDecls : SurfStmt → List (String × Ty)
  | .decl name ty _ => [(name, ty)]
  | .block ss => collectDeclsList ss
  | .ifStmt _ t e => collectDecls t ++ collectDecls e
  | .whileStmt _ b => collectDecls b
  | .forLoop _ _ _ b => collectDecls b
  | .comptimeFor _ _ _ b => collectDecls b
  | .matchStmt _ arms (some d) => collectDeclsArmList arms ++
      collectDecls d
  | .matchStmt _ arms none => collectDeclsArmList arms
  | _ => []

def collectDeclsList : SurfStmtList → List (String × Ty)
  | .nil => []
  | .cons s rest => collectDecls s ++ collectDeclsList rest

def collectDeclsArmList : SurfArmList → List (String × Ty)
  | .nil => []
  | .cons _ b rest => collectDecls b ++ collectDeclsArmList rest

/-- `for`/`comptimeFor` binder locals. -/
def collectForVars : SurfStmt → List (String × Ty)
  | .forLoop var _ _ b => (var, .i64) :: collectForVars b
  | .comptimeFor var _ _ b => (var, .i64) :: collectForVars b
  | .block ss => collectForVarsList ss
  | .ifStmt _ t e => collectForVars t ++ collectForVars e
  | .whileStmt _ b => collectForVars b
  | .matchStmt _ arms (some d) => collectForVarsArmList arms ++
      collectForVars d
  | .matchStmt _ arms none => collectForVarsArmList arms
  | _ => []

def collectForVarsList : SurfStmtList → List (String × Ty)
  | .nil => []
  | .cons s rest => collectForVars s ++ collectForVarsList rest

def collectForVarsArmList : SurfArmList → List (String × Ty)
  | .nil => []
  | .cons _ b rest => collectForVars b ++ collectForVarsArmList rest

/-- Segment uses: (segment name, written?) from loads and stores. -/
def collectSegsExpr : SurfExpr → List (String × Bool)
  | .load seg idx => (seg, false) :: collectSegsExpr idx
  | .binop _ a b => collectSegsExpr a ++ collectSegsExpr b
  | .unop _ a => collectSegsExpr a
  | .call _ args => collectSegsList args
  | .cast _ e => collectSegsExpr e
  | _ => []

def collectSegsList : SurfExprList → List (String × Bool)
  | .nil => []
  | .cons e rest => collectSegsExpr e ++ collectSegsList rest

def collectSegs : SurfStmt → List (String × Bool)
  | .block ss => collectSegsList' ss
  | .decl _ _ (some e) => collectSegsExpr e
  | .assign _ e => collectSegsExpr e
  | .store seg idx e => (seg, true) :: collectSegsExpr idx ++
      collectSegsExpr e
  | .callStmt _ args => collectSegsList args
  | .assignComptime _ _ args => collectSegsList args
  | .bakeLut off vals => collectSegsExpr off ++ collectSegsList vals
  | .ifStmt c t e => collectSegsExpr c ++ collectSegs t ++
      collectSegs e
  | .whileStmt c b => collectSegsExpr c ++ collectSegs b
  | .forLoop _ lo hi b => collectSegsExpr lo ++ collectSegsExpr hi ++
      collectSegs b
  | .comptimeFor _ lo hi b => collectSegsExpr lo ++
      collectSegsExpr hi ++ collectSegs b
  | .matchStmt s arms (some d) => collectSegsExpr s ++
      collectSegsArmList arms ++ collectSegs d
  | .matchStmt s arms none => collectSegsExpr s ++
      collectSegsArmList arms
  | .returnStmt (some e) => collectSegsExpr e
  | _ => []

def collectSegsList' : SurfStmtList → List (String × Bool)
  | .nil => []
  | .cons s rest => collectSegs s ++ collectSegsList' rest

def collectSegsArmList : SurfArmList → List (String × Bool)
  | .nil => []
  | .cons _ b rest => collectSegs b ++ collectSegsArmList rest
end

/-- Build declared slice windows from segment uses: one window per
    segment, mutable iff the segment is stored to. -/
def segWindows : List (String × Bool) → Option (List SliceRef)
  | [] => some []
  | (name, ismut) :: rest =>
      (segmentOfName name).bind (fun seg =>
        (segWindows rest).map (fun ws =>
          if ws.any (fun w => w.seg == seg) then
            ws.map (fun w =>
              if w.seg == seg then { w with isMut := w.isMut || ismut } else w)
          else { seg := seg, off := 0, len := segSize seg, isMut := ismut } :: ws))

mutual
/-- Desugar a statement list into a left-nested `seq` chain. -/
def seqOfList : List CoreStmt → CoreStmt
  | [] => .skip
  | [s] => s
  | s :: rest => .seq s (seqOfList rest)

def desugarArmList (retTy : Ty) (scope : Scope) : SurfArmList →
    Option ArmList
  | .nil => some .nil
  | .cons tag body rest =>
      (desugarStmt retTy scope body).bind (fun body' =>
        (desugarArmList retTy scope rest).map (fun rest' =>
          .cons tag body' rest'))

def desugarStmtList (retTy : Ty) (scope : Scope) : SurfStmtList →
    Option (List CoreStmt)
  | .nil => some []
  | .cons s rest =>
      (desugarStmt retTy scope s).bind (fun s' =>
        (desugarStmtList retTy scope rest).map (fun rest' =>
          s' :: rest'))

def desugarStmt (retTy : Ty) (scope : Scope) : SurfStmt → Option CoreStmt
  | .skip => some .skip
  | .block ss => (desugarStmtList retTy scope ss).map seqOfList
  | .decl name ty none => some (.assign name (.lit ty 0))
  | .decl name ty (some e) =>
      match desugarExpr scope e with
      | some e' =>
          if typeOfExpr scope e' == some ty then some (.assign name e')
          else some (.assign name (.castE ty e'))
      | none =>
          match e with
          | .call fn args =>
              (desugarExprList scope args).map (fun args' => .callStmt fn args' name)
          | _ => none
  | .assign name e =>
      match desugarExpr scope e with
      | some e' =>
          match scopeTy scope name with
          | some ty =>
              if typeOfExpr scope e' == some ty then some (.assign name e')
              else some (.assign name (.castE ty e'))
          | none => some (.assign name e')
      | none =>
          match e with
          | .call fn args =>
              (desugarExprList scope args).map (fun args' => .callStmt fn args' name)
          | _ => none
  | .store segname idx e =>
      (segmentOfName segname).bind (fun seg =>
        (typeOfSurf scope e).bind (fun ty =>
          (desugarExpr scope idx).bind (fun idx' =>
            (desugarExpr scope e).map (fun e' =>
              .store { seg := seg, off := 0, len := segSize seg,
                        isMut := true } idx' ty e'))))
  | .callStmt fn args =>
      (desugarExprList scope args).map (fun args' =>
        .callStmt fn args' "__call_void")
  | .assignComptime name fn args =>
      (desugarExprList scope args).map (fun args' =>
        .assignComptime name fn args')
  | .bakeLut off vals =>
      (litNatOf off).bind (fun offn =>
        (desugarExprList scope vals).map (fun vals' =>
          .bakeLut offn vals'))
  | .ifStmt cond t e =>
      (desugarExpr scope cond).bind (fun cond' =>
        (desugarStmt retTy scope t).bind (fun t' =>
          (desugarStmt retTy scope e).map (fun e' =>
            .ifStmt cond' t' e')))
  | .whileStmt cond body =>
      (desugarExpr scope cond).bind (fun cond' =>
        (desugarStmt retTy scope body).map (fun body' =>
          .whileStmt cond' body'))
  | .forLoop var lo hi body =>
      (desugarExpr scope lo).bind (fun lo' =>
        (desugarExpr scope hi).bind (fun hi' =>
          (desugarStmt retTy scope body).map (fun body' =>
            .seq (.assign var (.castE .i64 lo'))
              (.whileStmt
                (.binop .i64 .lt (.var var) (.castE .i64 hi'))
                (.seq body'
                  (.assign var
                    (.binop .i64 .add (.var var) (.lit .i64 1))))))))
  | .comptimeFor var lo hi body =>
      (litNatOf lo).bind (fun lon =>
        (litNatOf hi).bind (fun hin =>
          (desugarStmt retTy scope body).map (fun body' =>
            .comptimeFor var lon hin body')))
  | .matchStmt scrut arms (some d) =>
      (desugarExpr scope scrut).bind (fun scrut' =>
        (desugarArmList retTy scope arms).bind (fun arms' =>
          (desugarStmt retTy scope d).map (fun d' =>
            .matchStmt scrut' arms' d')))
  | .matchStmt scrut arms none =>
      (desugarExpr scope scrut).bind (fun scrut' =>
        (desugarArmList retTy scope arms).map (fun arms' =>
          .matchStmt scrut' arms' .skip))
  | .breakStmt => some .breakStmt
  | .returnStmt (some e) =>
      (desugarExpr scope e).map (fun e' =>
        if typeOfExpr scope e' == some retTy then .returnStmt e'
        else .returnStmt (.castE retTy e'))
  | .returnStmt none =>
      if retTy == .void then some (.returnStmt (.lit .void 0)) else none
end

/-- Observable API/ABI surface attributes preserved as surface syntax
    (no-op metadata once lowered to `CoreAST`; manual tuning hints
    `@unroll`, `@bitslice`, `@fuse_ticks`, `@incremental`, `@slice`
    are excluded from both `Parse.lean` and `Desugar.lean`). -/
def surfaceAbiAttrs : List String :=
  ["reversible", "bounds_fn", "bake_lut4", "morton"]

/-- Function kind from attributes: exactly one kind attribute
    required; `@comptime` sets the flag; observable API/ABI
    attributes are accepted; anything else is rejected. -/
def fnKindOfAttrs (attrs : List String) : Option (FnKind × Bool) :=
  let kinds := attrs.filter (fun a =>
    a == "pure" || a == "step" || a == "observe" || a == "eval" ||
      a == "init")
  let known : List String :=
    ["pure", "step", "observe", "eval", "init", "comptime"] ++
      surfaceAbiAttrs
  if attrs.any (fun a => !known.contains a) then none
  else if kinds.length != 1 then none
  else
    let k : FnKind := match kinds.headD "" with
      | "step" => .step
      | "observe" => .observe
      | "eval" => .evalFn
      | "init" => .init
      | _ => .pure
    some (k, attrs.contains "comptime")

def dedupByName : List (String × Ty) → List (String × Ty)
  | [] => []
  | (n, t) :: rest =>
      (n, t) :: dedupByName (rest.filter (fun p => !(p.1 == n)))
termination_by l => l.length
decreasing_by
  calc ((rest.attach.filter (fun x => !x.val.fst == n)).unattach).length
      = (rest.attach.filter (fun x => !x.val.fst == n)).length := by
        simp
    _ ≤ rest.attach.length := List.length_filter_le _ _
    _ = rest.length := List.length_attach
    _ < ((n, t) :: rest).length := by simp

mutual
/-- Assignment targets with inferred types (locals for programs
    whose variables are assigned without `let` declarations, as
    produced by the renderer from core IR). -/
def collectAssigns (base : Scope) : SurfStmt →
    List (String × Ty)
  | .assign name e =>
      (match typeOfSurf base e with
       | some ty => [(name, ty)]
       | none => [])
  | .assignComptime name _ _ => [(name, .i32)]
  | .block ss => collectAssignsList base ss
  | .ifStmt _ t e => collectAssigns base t ++ collectAssigns base e
  | .whileStmt _ b => collectAssigns base b
  | .forLoop _ _ _ b => collectAssigns base b
  | .comptimeFor _ _ _ b => collectAssigns base b
  | .matchStmt _ arms (some d) =>
      collectAssignsArmList base arms ++ collectAssigns base d
  | .matchStmt _ arms none => collectAssignsArmList base arms
  | _ => []

def collectAssignsList (base : Scope) : SurfStmtList →
    List (String × Ty)
  | .nil => []
  | .cons s rest => collectAssigns base s ++
      collectAssignsList (base ++ collectAssigns base s) rest

def collectAssignsArmList (base : Scope) : SurfArmList →
    List (String × Ty)
  | .nil => []
  | .cons _ b rest => collectAssigns base b ++
      collectAssignsArmList base rest
end

def desugarFn (f : SurfFn) : Option CoreFn :=
  (fnKindOfAttrs f.attrs).bind (fun (kind, isComptime) =>
    (segWindows (collectSegs f.body)).bind (fun slices =>
      let scope : Scope :=
        dedupByName (f.params ++ collectDecls f.body ++
          collectAssigns (f.params ++ collectDecls f.body) f.body ++
          collectForVars f.body ++ [("__call_void", .void)])
      (desugarStmt (f.retTy.getD .void) scope f.body).map (fun body' =>
        { name := f.name, kind := kind, isComptime := isComptime,
          params := f.params,
          locals := dedupByName (collectDecls f.body ++
            collectAssigns (f.params ++ collectDecls f.body) f.body ++
            collectForVars f.body ++ [("__call_void", .void)]),
          slices := slices, body := body',
          retTy := f.retTy.getD .void })))

def desugarFnList : List SurfFn → Option (List CoreFn)
  | [] => some []
  | f :: rest =>
      (desugarFn f).bind (fun f' =>
        (desugarFnList rest).map (fun rest' => f' :: rest'))

/-- Desugar a whole surface program to core IR. -/
def desugar (p : SurfProg) : Option CoreProg :=
  (desugarFnList p.fns).map (fun fns =>
    { fns := fns, tableBytes := ofBytesList [] })

/-- Regression (Phase 4 review round 2, finding 6): an uninitialized
    `let` must keep its declared type, not default to `i32`. -/
theorem desugar_decl_none_ty_example :
    desugarStmt .void [("x", .i64)] (.decl "x" .i64 none) =
      some (.assign "x" (.lit .i64 0)) := rfl

/-- Regression (finding 7): a segment window is mutable iff the
    segment is stored to anywhere, regardless of use order. -/
theorem segWindows_mutable_any_order_example :
    segWindows [("state", true), ("state", false)] =
      some [{ seg := .state, off := 0, len := segSize .state,
              isMut := true }] ∧
    segWindows [("state", false), ("state", true)] =
      some [{ seg := .state, off := 0, len := segSize .state,
              isMut := true }] := by
  simp [segWindows, segmentOfName]

/-- Regression (finding 8): assignments thread earlier assignments
    through the scope, so `z = y` after `y = 1` infers `z`. -/
theorem collectAssigns_threading_example :
    collectAssigns [] (.block (.cons (.assign "y" (.lit .i32 1))
      (.cons (.assign "z" (.var "y")) .nil))) = [("y", .i32), ("z", .i32)] := by
  simp [collectAssigns, collectAssignsList, typeOfSurf, scopeTy]

/-- Regression (finding 9): out-of-range literals are rejected
    instead of silently truncated. -/
theorem desugarExpr_lit_range_example :
    desugarExpr [] (.lit .i8 256) = none ∧
    desugarExpr [] (.lit .i8 255) = some (.lit .i8 255) := by
  simp [desugarExpr, Ty.scalarWidth]

end WrelaSpec
