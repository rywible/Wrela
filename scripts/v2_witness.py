"""A four-tick physical loop. The expected histories come from the fixed experiment."""
from v2_seam import require

# Fields are exact ABI column starts, in the order of the actual lowering passes.
# Empty read set for the latch means no state reads. Its input port is checked below.
PORTS = {
    "weather": ("", "storm"),
    "deposit": ("storm cloud Body__gaze soil", "soil cloud"),
    "root_growth": ("soil carbon mineral wood energy", "energy mineral carbon soil wood"),
    "deliver": ("cover Body__charge wood", "Sense__sensorium"),
    "track": ("Sense__sensorium seen", "intent seen"),
    "turn": ("intent Body__charge Body__heat Body__gaze", "Body__gaze Body__heat Body__charge Body__action"),
}


def check_ports(abi, result):
    columns = {c["off"]: c["name"].removeprefix("field.") for c in abi["columns"]
               if c["seg"] == "state"}
    rows = result["regions"]
    require(result["route"] == "wordRegions" and result["dispatches"] == len(PORTS) and
            [r["name"] for r in rows] == list(PORTS), "wrong WitnessWorld route or pass order")
    for row in rows:
        name = row["name"]
        require(row["ops"] > 0 and row["period"] == 1 and row["startTick"] == 0 and
                row["card"] == (1 if name == "weather" else 2), (name, "inactive pass"))
        for kind, allowed in zip(["reads", "writes"], PORTS[name]):
            actual = [columns[off] for off in row[kind]]
            require(set(actual) == set(allowed.split()), (name, kind, actual, allowed))
        for kind in ("portReads", "portWrites"):
            ports = row[kind]
            require(bool(ports) == (name == "weather") and all(p[0] is True for p in ports),
                    (name, kind, "unexpected external access"))


def exercise(exp, src, replace, qualify, without):
    cases = {
        "rain": src, "dry": src,
        "covered": replace(src, "at(1, 1)", "at(0, 1)"),  # swap which eye is exposed
        "amnesia": replace(src, "clamp(seen[a], 0, 1)", "0"),
        "sealed": replace(src, "Body__gaze[a] > 0", "Body__gaze[a] > 128"),
    }
    contract, readings = [], []
    initial = None
    for name, soil, packet, action in [
        ("rain", [9, 8, 7, 6], [1, 2, 2, 2], [0, 12, 12, 12]),
        ("dry", [7]*4, [0]*4, [0]*4),
        ("covered", [9, 8, 8, 8], [0]*4, [0]*4),
        ("amnesia", [9, 8, 8, 8], [1, 2, 2, 2], [0]*4),
        ("sealed", [9, 8, 8, 8], [1, 2, 2, 2], [0, 12, 12, 12]),
    ]:
        wet, swapped = name != "dry", name == "covered"
        event = dict(at=0, channel="rain", bytes=[3 if wet else 0, 0, 0, 0])
        f = exp.execute(name, cases[name], ["water", "mass", "stored", "paid"], 4, [event])
        if initial is None:
            initial = f.frames[0]
        if not swapped:
            require(f.frames[0] == initial, (name, "unmatched initial memory"))
        for t in range(5):
            wood = min(t, 2) if wet else 0
            turns = max(t-1, 0) if wet and name != "amnesia" else 0
            released = max(turns-1, 0) if name != "sealed" else 0
            def pair(opened, hidden):
                return [hidden, opened] if swapped else [opened, hidden]
            w = 7 + (3 if t and wet else 0) - wood
            f.field(t, "wood", [wood]*2)
            f.field(t, "cover", pair(0, 1))
            f.field(t, "soil", pair(w-released, w))
            f.field(t, "cloud", pair(11-w-wood+released, 11-w-wood))
            for col in ("carbon", "mineral"):
                f.field(t, col, [8-wood]*2)
            f.field(t, "energy", [128-16*wood]*2)
            f.field(t, "Body__charge", [48-t]*2)
            f.field(t, "Body__heat", [t]*2)
            f.field(t, "seen", pair(min(wood, 1) if name == "amnesia" else wood, 0))
            f.field(t, "Sense__sensorium", sum(pair([wood]+[0]*23, [0]*24), []))
            for col in ("intent", "Body__action"):
                f.field(t, col, pair(12 if turns else 0, 0))
            f.field(t, "Body__gaze", pair(turns, 0))
        contract.append((name, name, [soil, packet, action]))
        readings.append([name, [[f.read(t, "field."+col)[0] for t in range(1, 5)]
                                for col in ("soil", "Sense__sensorium", "Body__action")]])
    return qualify(exp, ["soil", "packet", "action"], contract, readings, 4, without)


def footprint(abi, result, isolation=None):
    """Map executed ParIR region byte offsets back to the elaborated ABI."""
    rows = result["regions"]
    require(result["route"] == "wordRegions" and len(rows) == result["dispatches"] > 0,
            "missing scheduled regions")
    columns = [c for c in abi["columns"] if c["seg"] == "state"]
    ports = []
    for row in rows:
        require(row["ops"] > 0 and row["card"] > 0, (row["name"], "empty region"))
        entry = dict(name=row["name"])
        for kind in ("reads", "writes"):
            fields = set()
            for address in set(row[kind]):
                column = [c["name"] for c in columns if c["off"] <= address < c["off"]+c["bytes"]]
                require(len(column) == 1, (row["name"], "unknown or ambiguous access", address))
                fields.add(column[0])
            entry[kind] = sorted(fields)
        ports.append(entry)
    if isolation is not None:
        owner_fields = {"field." + n for n in isolation["privateAndIntentFields"]}
        packet = "field.Sense__sensorium"
        matches = [(p, r) for p, r in zip(ports, rows) if p["name"] == isolation["policy"]]
        require(isolation["privateHistory"] is True and isolation["owners"] == 2
                and isolation["packetFields"] == ["Sense__sensorium"] and len(matches) == 1,
                "missing checked owner boundary")
        p, r = matches[0]
        require(packet in p["reads"] and set(p["reads"]) <= owner_fields | {packet}
                and p["writes"] and set(p["writes"]) <= owner_fields
                and not r["portReads"] and not r["portWrites"], ("policy crossed its declared interface", p))
    return ports


def checkpoint(path, tape, trace, width):
    """Recover the first packet from an archive before the first paid turn."""
    from v2_seam import checked, same_traces, digest
    archive, prefix, suffix = [path.with_suffix(ext) for ext in (".paused", ".before", ".after")]
    args = ["advance", path, "--tape", tape, "--verify", "hardware"]
    pause, _ = checked(*args, "--until", "1", "--archive", archive, "--trace-out", prefix)
    cold, _ = checked(*args, "--from", archive, "--at", "1", "--trace-out", suffix)
    for result, count in [(pause, 1), (cold, 3)]:
        require(result["ok"] and result["checkedCandidates"] == count
                and len(set(result["verifiedPerCandidate"])) == 5, "unverified checkpoint")
    require(cold["restore"]["replayedCandidates"] == 1 and cold["tick"] == 4
            and pause["archive"]["pages"] > 0, "wrong recovery point")
    same_traces(trace, prefix, suffix, width)
    return dict(prefix=digest(prefix), suffix=digest(suffix), resumeAt=1)
