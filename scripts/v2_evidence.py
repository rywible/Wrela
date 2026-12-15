"""Challenge the live verifier, track its inputs and compare fresh executions.

Status compares local dependencies only. A report is never an execution authority.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

from v2_matrix import CLI, ORACLE, ROOT, digest
from v2_seam import require

SCHEMA = "wrela/discrimination/3"
EXEC = ROOT / "target/debug/wrela-exec"
CHECKER = ROOT / "spec/.lake/build/bin/wrela-discriminate"


def challenge(trial, minimum, solve):
    """Each negative must fail for its intended reason. A crash earns no credit."""
    wrong = "readings differ from the ordered contract"
    invalid = "invalid or inactive contract"
    rejected = []

    def reject(name, candidate, diagnostic):
        try:
            solve(candidate)
        except ValueError as err:
            require(str(err).startswith(diagnostic), (name, "wrong rejection", str(err)))
            rejected.append(name)
        else:
            raise AssertionError(f"verifier accepted {name}")

    rows = trial["readings"]
    labels = [c for _, (c, _) in trial["contract"]]
    require(len(set(labels)) > 1 and minimum and len(rows) == len(labels), "inactive trial")
    # Feed an actual alternate outcome to the verifier in place of the first one.
    other = next(i for i, c in enumerate(labels) if c != labels[0])
    switched = deepcopy(trial)
    switched["readings"][0][1] = rows[other][1]
    reject("substituted outcome", switched, wrong)
    reject("missing case", dict(trial, readings=rows[:-1]), wrong)
    reject("duplicate case", dict(trial, readings=rows + rows[:1]), wrong)
    short = deepcopy(trial)
    short["readings"][0][1][0].pop()
    reject("short history", short, wrong)
    inert = deepcopy(trial)
    for _, entry in inert["contract"]:
        entry[0] = "same"
    reject("one claim", inert, invalid)
    # Even internally consistent, well-shaped observations may be blind.
    blind = deepcopy(switched)
    blind["contract"][0][1][1] = rows[other][1]
    reject("indistinguishable claims", blind, "collision ")
    # Remove every member of the selected minimum. Restrict alternatives
    # to that key so an equally good second key cannot mask the omission.
    indices = [trial["probes"].index(p) for p in minimum]
    for j, name in zip(indices, minimum):
        smaller = [i for i in indices if i != j]
        reject(f"without {name}", dict(trial, available=smaller), "collision ")
    require(solve(trial) == minimum, "unmodified control failed after mutations")
    return rejected


def source_files():
    """Conservative common dependencies. Include source additions and removals."""
    common = {"spec/obligations.tsv", "scripts/v2_architecture.py", "scripts/review_change.py",
              "Cargo.toml", "Cargo.lock", "spec/lean-toolchain", "spec/lake-manifest.json",
              "spec/check-axioms.sh", "scripts/check-v2.sh", "scripts/v2_seam.py",
              "scripts/v2_matrix.py", "scripts/v2_witness.py", "scripts/v2_evidence.py", "scripts/v2_discriminate.py"}
    for base in ("spec", "crates", ".cargo"):
        for folder, dirs, files in os.walk(ROOT / base):
            dirs[:] = [d for d in dirs if d not in (".lake", "target", "__pycache__")]
            for name in files:
                if base != "spec" or name.endswith(".lean"):
                    common.add(str((Path(folder) / name).relative_to(ROOT)))
    return common


def source_pin():
    return {name: digest(ROOT / name) for name in sorted(source_files())}


def build():
    """A recorded comparison uses a fresh build invocation with the local toolchain."""
    require(CLI == ROOT / "target/debug/wrela" and
            ORACLE == ROOT / "spec/.lake/build/bin/wrela-oracle" and
            Path(os.environ.get("WRELA_EXEC", EXEC)).resolve() == EXEC,
            "recording requires the checkout's default tools")
    os.environ["WRELA_EXEC"] = str(EXEC)
    subprocess.run(["lake", "build", "wrela-oracle", "wrela-discriminate",
                    "WrelaVerify"], cwd=ROOT / "spec", check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cargo", "build", "--offline", "--locked", "-p", "wrela-cli", "-p",
                    "wrela-exec"], cwd=ROOT, check=True)


def witnesses(jobs):
    names = {"transfer": "Four initialized Transfer replays certified.",
             "influence": "Seam verified six committed interventions"}
    selected = [k for k in names if k in jobs]
    if not selected:
        return {}
    proc = subprocess.run(["lake", "env", "lean", "--run", "WrelaHistorySmoke.lean",
                           "--evidence", *selected], cwd=ROOT / "spec", text=True,
                          stdout=subprocess.PIPE, timeout=120)
    require(proc.returncode == 0, proc.stdout)
    result = {}
    for key in selected:
        lines = [s for s in proc.stdout.splitlines() if s.startswith(names[key])]
        require(len(lines) == 1, ("missing or repeated Lean witness", key))
        result[key] = lines[0]
    return result


def inputs(jobs, deps):
    shared = source_pin()
    # Cargo's dependency files also contain include_bytes! assets outside crates/.
    for tool in (CLI, EXEC):
        manifest = tool.with_suffix(".d")
        target, sources = manifest.read_text().splitlines()[0].split(": ", 1)
        require(shlex.split(target) == [str(tool)] and sources, ("missing dep-info", tool))
        for src in shlex.split(sources):
            path = Path(src).resolve()
            name = str(path.relative_to(ROOT))
            if name not in shared:
                shared[name] = digest(path)
    for binary in (CLI, EXEC, ORACLE, CHECKER):
        shared[str(binary.relative_to(ROOT))] = digest(binary)
    shared["host"] = [platform.system(), platform.release(), platform.machine(), sys.version]
    local = {job: {f: digest(ROOT / "cartridges" / f) for f in deps[job]} for job in jobs}
    return dict(shared=shared, local=local)


def changes(old, new):
    def delta(a, b):
        return sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
    common = delta(old["shared"], new["shared"])
    require(old["local"].keys() == new["local"].keys(), "different family scope")
    return {k: common + delta(v, new["local"][k]) for k, v in old["local"].items()}


def checksum(record):
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def save(path, hardware, pins, families):
    data = dict(schema=SCHEMA, hardware=hardware, inputs=pins, families=families)
    with path.open("x") as out:
        json.dump(dict(data, checksum=checksum(data)), out, indent=2)
        out.write("\n")


def read(path, required):
    data = json.loads(path.read_text())
    seal = data.pop("checksum")
    require(data["schema"] == SCHEMA and checksum(data) == seal, "damaged or old evidence")
    jobs = set(data["families"])
    require(type(data["hardware"]) is bool and jobs and jobs <= required.keys() and
            jobs == data["inputs"]["local"].keys(), "unknown evidence scope")
    for family, entry in data["families"].items():
        require(set(entry["runs"]) == set(required[family]) and entry["challenges"],
                (family, "incomplete evidence"))
    return data


def compare(old, new):
    require(old.keys() == new.keys(), "different trial scope")
    for name, record in old.items():
        for run, row in record["runs"].items():
            require(checksum(row) == checksum(new[name]["runs"][run]),
                    (name, run, "execution changed"))
        require(checksum(record) == checksum(new[name]), (name, "trial or controls changed"))
