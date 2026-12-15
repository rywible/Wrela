#!/usr/bin/env python3
"""Paired geometry, exact LOS certificates and independent M4 readback."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile

from v2_matrix import ROOT, fingerprint, run
from v2_seam import checked, require
from v2_settlement import WORLD, replace_once

WALL = "box(32, 256, 8) @ move(256, 0, 24)"
ORIGIN = (0, 0, 0)
RIGHT = (257, 0, 1)
LEFT = (1, 0, 1)
MARK = (128, 0, 56)
PROOFS = [f"WrelaVerify.Sight.{n}" for n in ("distinct", "scanout", "fovea", "observation_step")]


def csv(v):
    return ",".join(map(str, v))


def camera(eye):
    x, y, z = eye
    return csv((x, y, z+1024))


def scene(path, name, geometry):
    if name == "wall":
        src = (ROOT / "cartridges/examples/Fovea.Wrela").read_text()
        before = "box(24, 256, 16) @ move(0, 0, 112)"
    else:
        src = WORLD.read_text()
        before = "wall | (rocks @ move(128, 0, 128))"
    path.write_text(replace_once(src, before, geometry))
    return path


def slab(z, shield=None):
    target = f"box(320, 256, 24) @ move(128, 0, {z})"
    return f"({target}) | ({shield})" if shield else target


def proof(a, b, name, eye, mark, size=16, spacing=2, fail=None, gaze=(0, 0)):
    data, ms = checked("inspect", a, "--stage", "sight", "--against", b,
                       "--shape", name, "--witness", csv(mark), "--camera", camera(eye),
                       "--width", str(size), "--height", str(size),
                       "--gaze", csv((*gaze, spacing)), code=int(bool(fail)))
    require(not data["hardwareExecuted"] and data["scanoutSupported"]
            and data["eye"] == list(eye) and data["proved"] is (fail is None)
            and data["pages"] == (512 if spacing == 1 else 32)
            and data["aperture"] == (64 if spacing == 1 else 16)
            and data["opticsProved"] == data["proved"]
            and data["history"] is None and data["historyRequest"] is None, data)
    if fail:
        require(data["firstConflict"]["stage"] == fail and data["theorems"] is None, data)
    else:
        require(data["distances"][0] != data["distances"][1] and data["firstConflict"] is None
                and data["theorems"] == PROOFS and data["sourceHashes"][0] != data["sourceHashes"][1], data)
    audited = name == "terrain" and not fail
    require(data["ledgerTheorem"] == ("WrelaVerify.Sight.energy" if audited else None)
            and data["controllerTheorem"] == ("WrelaVerify.Twin.history" if audited else None)
            and data["ownerDriftMj"] == (0 if audited else None), data)
    if audited:
        for path in (a,b):
            args = [flag for law in ["heat_closed", "light_closed", "sound_closed", "scent_closed",
                                     "body_energy_closed"] for flag in ["--require-integer", law]]
            trial, _ = run("prove", path, "--require-payment", *args)
            require(trial.returncode == 0 and "proved=5/5" in trial.stdout
                    and "zero drift per owner" in trial.stdout, (trial.stdout, trial.stderr))
    print(json.dumps(dict(test="sight", pair=[a.stem, b.stem], ms=ms, **data)), flush=True)
    return data


def walsh(rgb):
    # Check each coefficient via the sign matrix, independent of the butterfly.
    raw = bytearray()
    for start in range(0, len(rgb), 24):
        values = [(r + 2*g + b)//4 for r, g, b in struct.iter_unpack("BBB", rgb[start:start+24])]
        require(len(values) == 8, len(values))
        for row in range(8):
            dot = sum(-v if (row & j).bit_count() & 1 else v for j, v in enumerate(values))
            raw.extend(struct.pack("<i", dot))
    return bytes(raw)


def read(path, name, eye, size):
    images, info = [], []
    for fmt, stride in (("rgb", 3), ("wht", 4)):
        out = path.with_suffix(f".{size}.{fmt}")
        data, ms = checked("inspect", path, "--stage", "observe", "--shape", name,
                           "--camera", camera(eye), "--width", str(size), "--height", str(size),
                           "--verify", "all", "--format", fmt, "--out", out)
        image = out.read_bytes()
        require(data["scanoutCert"] and data["parIRExecuted"] and data["wasmExecuted"]
                and data["adapter"]["deviceType"] in ("IntegratedGpu", "DiscreteGpu")
                and data["adapter"]["backend"] == "Metal" and data["deltaLsb"] == 0
                and data["wasmtime"]["binaryRoundtrip"] and len(image) == stride*size*size
                and data["bytesCompared"] == len(image)
                and fingerprint(out) == data["artifactHash"] == data["parIRPayloadHash"]
                == data["wasmtime"]["payloadHash"], data)
        info.append(data)
        images.append(image)
        print(json.dumps(dict(test="observe", source=path.stem, eye=eye, size=size,
                              fmt=fmt, ms=ms, hashes=[data["artifactHash"], data["shaderHash"],
                              data["wasmtime"]["moduleHash"]], frame=data["referenceRgbHash"],
                              state=data["stateHash"], adapter=data["adapter"]["name"])), flush=True)
    rgb, wht = images
    require(walsh(rgb) == wht and info[0]["stateHash"] == info[1]["stateHash"]
            and info[0]["frameHash"] == info[0]["artifactHash"] == info[1]["referenceRgbHash"], info)
    return rgb, wht


def trials(root, small):
    name = "wall" if small else "terrain"
    if not small:
        shutil.copytree(ROOT / "cartridges/std", root / "std")
        shutil.copyfile(WORLD.with_name("AgentMindV2.Wrela"), root / "AgentMindV2.Wrela")
    def world(label, shape):
        return scene(root / (label + ".Wrela"), name, shape)

    near = world("Near", slab(56, WALL))
    far = world("Far", slab(408, WALL))
    exposed = world("Exposed", slab(408))
    a = world("Thin", slab(41, "box(1, 256, 8) @ move(0, 0, 24)"))
    b = world("ThinFar", slab(408, "box(1, 256, 8) @ move(0, 0, 24)"))
    # Identical center depth, but the +x normal reads different distances.
    fault = proof(a, b, name, ORIGIN, (128, 0, 41), fail="central depth")["firstConflict"]
    require(fault["read"] == "normal" and fault["point"] == [4, 0, 16]
            and fault["depths"] == [16, 16] and fault["distances"] == [1, 3], fault)
    # The center remains occluded, but a wide edge leaks. The central crop
    # stays protected, so the display still needs its own certificate.
    gap = "box(14, 256, 8) @ move(256, 0, 24)"
    c = world("Leak", slab(56, gap))
    d = world("LeakFar", slab(408, gap))
    edge = proof(c, d, name, (256, 0, 0), MARK, fail="optical page")["firstConflict"]
    require((edge["page"], edge["lane"]) == (0, 7) and edge["pixel"] == [15, 8], edge)
    report = proof(c, d, name, (256, 0, 0), MARK, spacing=1, fail="scanout")
    require(report["firstConflict"]["pixel"] == [0, 0], report)
    proof(near, near, name, RIGHT, MARK, fail="unchanged witness")
    visible = proof(near, far, name, LEFT, MARK, fail="central depth")
    require(visible["centralDepths"] == [31, 383], visible)
    proof(near, exposed, name, RIGHT, MARK, fail="central depth")
    for size, spacing in ([(16, 2)] if small else [(16, 2), (64, 1)]):
        ok = proof(near, far, name, RIGHT, MARK, size, spacing)
        require(ok["centralDepths"] == [15, 15], ok)
        hidden = read(near, name, RIGHT, size)
        require(hidden == read(far, name, RIGHT, size), "hidden geometry leak")
        reveal = read(exposed, name, RIGHT, size)
        require(all(x != y for x, y in zip(hidden, reveal)), "missing positive control")
    if small:
        return
    for label, d, e in (("Behind", -128, -512), ("Beyond", 16409, 17000)):
        first = world(label, slab(d))
        other = world(label+"Other", slab(e))
        ok = proof(first, other, name, ORIGIN, (128, 0, d), 16, 2)
        require(ok["centralDepths"] == [-1, -1], ok)
        require(read(first, name, ORIGIN, 16) == read(other, name, ORIGIN, 16), label)
    edge = world("AtLimit", slab(16408))
    fault = proof(root / "Beyond.Wrela", edge, name, ORIGIN, (128, 0, 16409), fail="central depth")
    require(fault["centralDepths"] == [-1, 16384], fault)
    result, _ = run("inspect", near, "--stage", "sight", "--against", far, "--shape", name,
                    "--witness", csv(MARK), "--gaze", "0,0,3")
    require(result.returncode and "spacing" in result.stderr, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        trials(Path(tmp), args.small)


if __name__ == "__main__":
    main()
