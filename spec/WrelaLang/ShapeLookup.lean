import WrelaLang.DeclElab

namespace WrelaLang

/-- Shape resolution for the source evaluator, observer and paired checks. -/
def shapeNamed (p : TypedDeclProg) (name : String) :=
  p.raw.items.findSome? fun
    | .shapeDecl sd => if sd.name == name then some sd else none
    | _ => none

end WrelaLang
