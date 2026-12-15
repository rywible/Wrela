#!/usr/bin/env python3
"""Send invalid headers through the real extractor in a disposable source tree."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from v2_architecture import ROOT, SPEC, command, crate_graph, require


def main():
    command(["lake", "build", "WrelaSpec.Audit"], SPEC)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        spec = base/"spec"
        spec.mkdir()
        for lib in ("WrelaCore", "WrelaIR", "WrelaLang", "WrelaBackends", "WrelaVerify", "WrelaSpec"):
            shutil.copytree(SPEC/lib, spec/lib)
            if (SPEC/(lib+".lean")).exists():
                shutil.copy2(SPEC/(lib+".lean"), spec)
        shutil.copy2(SPEC/"WrelaArchitecture.lean", spec)
        shutil.copytree(ROOT/"cartridges", base/"cartridges")
        meta = json.loads(command(["cargo", "metadata", "--format-version", "1", "--offline", "--locked",
                                   "--no-deps"]))
        (base/"cargo").write_text(json.dumps(crate_graph(meta["packages"])))
        env = dict(os.environ, WRELA_GRAPH=str(base/"graph"), WRELA_CONTRACTS=str(base/"rows"),
                   WRELA_CRATE_GRAPH=str(base/"cargo"))
        core = spec/"WrelaCore/WordRing.lean"
        cases = [(core, "import WrelaVerify.History", "upward import WrelaCore.WordRing"),
                 (core, "import WrelaCore.Codec", "cycle in remaining modules"),
                 (core, "import WrelaSpec", "unclassified import WrelaCore.WordRing"),
                 (base/"cartridges/std/botany.Wrela", 'import "examples/Seam.Wrela" as Up;',
                  "upward import std/botany.Wrela")]
        for file, extra, expected in cases:
            src = file.read_text()
            file.write_text(extra+"\n"+src)
            result = subprocess.run(["lake", "env", "sh", "-c", 'cd "$1" && lean WrelaArchitecture.lean',
                                     "check", str(spec)], cwd=SPEC, text=True, capture_output=True,
                                    timeout=120, env=env)
            file.write_text(src)
            log = result.stdout + result.stderr
            require(result.returncode and expected in log, (extra, expected, log[:620]))
            print("Rejected", extra, "for", expected, flush=True)


if __name__ == "__main__":
    main()
