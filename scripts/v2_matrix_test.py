"""Reject false evidence before spending the full budget on C2."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from v2_matrix import execution_evidence, fingerprint, observations, operand_evidence


class MatrixEvidence(unittest.TestCase):
    def setUp(self):
        self.abi = {"abiHash": 123, "laws": [{"name": "energy_closed"}, {"name": "colony_truth"}],
                    "probes": [{"name": "total_pos"}]}
        self.observed = {
            "abiHash": 123, "elapsedSteps": 18, "lawViolation": False, "endpointViolation": False,
            "laws": {"energy_closed": True, "colony_truth": True}, "probes": {"total_pos": 2},
            "lawMonitor": {"energy_closed": {"samples": 18, "firstFailedStep": None},
                           "colony_truth": {"samples": 2, "firstFailedStep": None}},
        }
        self.artifacts = {"wasm": 51, "wgsl": 72}
        self.adapter = {"name": "Apple M4", "deviceType": "IntegratedGpu", "backend": "Metal"}
        self.run_data = {
            "adapter": self.adapter, "artifacts": self.artifacts, "ok": True, "route": "wordRegions",
            "verified": ["TypedDecl", "ParIR", "AuditWasm", "Wasmtime", "Apple M4", "WGSL SRAM pairs"],
            "checkedSteps": 18, "scheduledParSteps": 18, "hardwareExecuted": True,
            "referenceKernels": [], "wasmEligible": True, "wgslEligible": True, "exactLowering": True,
            "sram": {"artifactHash": 99, "pairs": 9, "stepsPerDispatch": 2, "boundariesCompared": 18,
                     "workgroups": 1, "sharedBytes": 64},
        }

    def validate(self, data):
        execution_evidence(data, self.artifacts, self.adapter, "wordRegions", "tiled", 18)

    def test_incomplete_observations(self):
        def check(d):
            return observations(self.abi, d, 18, "SimWorld")

        self.assertEqual(check(self.observed)["probes"], {"total_pos": 2})
        for key, value in [("elapsedSteps", 17), ("lawViolation", True), ("abiHash", 0),
                           ("endpointViolation", True), ("probes", {}), ("laws", {}), ("lawMonitor", {})]:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check({**self.observed, key: value})
        for value in [False, 1, "true"]:
            d = deepcopy(self.observed)
            d["laws"]["energy_closed"] = value
            with self.subTest(law=value), self.assertRaises(RuntimeError):
                check(d)
        for key, value in [("samples", 0), ("samples", 1), ("samples", 18),
                           ("samples", True), ("firstFailedStep", 1)]:
            d = deepcopy(self.observed)
            d["lawMonitor"]["colony_truth"][key] = value
            with self.subTest(field=key, value=value), self.assertRaises(RuntimeError):
                check(d)
        # Deleting a law from both manifest and evaluation still fails.
        self.abi["laws"].pop()
        for key in ["lawMonitor", "laws"]:
            del self.observed[key]["colony_truth"]
        with self.assertRaises(RuntimeError):
            check(self.observed)

    def test_paths_are_distinct_and_executed(self):
        self.validate(self.run_data)
        paths = self.run_data["verified"]
        for key, value in [("verified", paths[:-1]), ("verified", paths[:-1] + ["Apple M4"]),
                           ("hardwareExecuted", "true"), ("artifacts", {"wasm": 51, "wgsl": 99}),
                           ("exactLowering", False), ("scheduledParSteps", 17), ("checkedSteps", 17),
                           ("referenceKernels", ["sequential"])]:
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                self.validate({**self.run_data, key: value})
        self.adapter["deviceType"] = "Cpu"
        with self.assertRaises(RuntimeError):
            self.validate(self.run_data)

    def test_accepts_physical_gpu_backends_and_rejects_software_adapters(self):
        for adapter in [
            {"name": "Apple M4", "deviceType": "IntegratedGpu", "backend": "Metal"},
            {"name": "AMD Radeon Graphics (RADV RENOIR)", "deviceType": "IntegratedGpu", "backend": "Vulkan"},
            {"name": "NVIDIA GeForce RTX 4090", "deviceType": "DiscreteGpu", "backend": "Vulkan"},
            {"name": "AMD Radeon RX 7900 XTX", "deviceType": "DiscreteGpu", "backend": "Dx12"},
        ]:
            d = deepcopy(self.run_data)
            d["adapter"] = adapter
            d["verified"] = ["TypedDecl", "ParIR", "AuditWasm", "Wasmtime", adapter["name"], "WGSL SRAM pairs"]
            with self.subTest(valid_adapter=adapter):
                execution_evidence(d, self.artifacts, adapter, "wordRegions", "tiled", 18)

        for bad_adapter in [
            {"name": "llvmpipe (LLVM 15.0.7, 256 bits)", "deviceType": "Cpu", "backend": "Vulkan"},
            {"name": "llvmpipe (LLVM 15.0.7, 256 bits)", "deviceType": "IntegratedGpu", "backend": "Vulkan"},
            {"name": "SwiftShader Device (Subzero)", "deviceType": "IntegratedGpu", "backend": "Vulkan"},
            {"name": "Lavapipe Software Vulkan", "deviceType": "DiscreteGpu", "backend": "Vulkan"},
            {"name": "Microsoft Basic Render Driver", "deviceType": "IntegratedGpu", "backend": "Dx12"},
            {"name": "AMD Radeon Graphics", "deviceType": "VirtualGpu", "backend": "Vulkan"},
            {"name": "Apple M4", "deviceType": "IntegratedGpu", "backend": "Gl"},
            {"name": "", "deviceType": "IntegratedGpu", "backend": "Vulkan"},
        ]:
            d = deepcopy(self.run_data)
            d["adapter"] = bad_adapter
            d["verified"] = ["TypedDecl", "ParIR", "AuditWasm", "Wasmtime", bad_adapter["name"], "WGSL SRAM pairs"]
            with self.subTest(rejected_adapter=bad_adapter), self.assertRaises(RuntimeError):
                execution_evidence(d, self.artifacts, bad_adapter, "wordRegions", "tiled", 18)

    def test_no_skipped_midpoints_or_shared_shader(self):
        for key, value in [("pairs", 8), ("stepsPerDispatch", 1), ("boundariesCompared", 9),
                           ("sharedBytes", 0), ("workgroups", 0), ("artifactHash", 72)]:
            d = deepcopy(self.run_data)
            d["sram"][key] = value
            with self.subTest(field=key), self.assertRaises(RuntimeError):
                self.validate(d)

    def test_operand_words_are_material_artifacts(self):
        with TemporaryDirectory() as root:
            tile = Path(root) / "code.wgsl"
            tile.write_text("@binding( 5 ) var<storage, read> tile_words : array<u32>")
            image = Path(root) / "reference"
            image.write_bytes(bytes([1, 2, 3, 4, 255, 255, 255, 255]))
            data = dict(binding=5, words=[0x04030201, 0xffffffff], bytes=8,
                        hash=fingerprint(image), theorem="WrelaVerify.TileOperands.decoded")
            self.assertIn("code.operands", operand_evidence(tile, data))
            self.assertEqual(tile.with_suffix(".operands").read_bytes(), image.read_bytes())
            for fault in [None, dict(data, binding=4), dict(data, words=[1, 2]),
                          dict(data, words=[0x04030201, -1]), dict(data, bytes=7),
                          dict(data, hash=0), dict(data, theorem="")]:
                with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                    operand_evidence(tile, fault)
            tile.write_text("unbound")
            with self.assertRaises(RuntimeError):
                operand_evidence(tile, data)

    def test_fingerprint_tracks_written_bytes(self):
        with TemporaryDirectory() as root:
            artifact = Path(root) / "test.wgsl"
            artifact.write_bytes(b"hello")
            self.assertEqual(fingerprint(artifact), 0xa430d84680aabd0b)
            artifact.write_bytes(b"hellO")
            self.assertNotEqual(fingerprint(artifact), 0xa430d84680aabd0b)
            artifact.write_bytes(b"")
            with self.assertRaises(RuntimeError):
                fingerprint(artifact)


if __name__ == "__main__":
    unittest.main()
