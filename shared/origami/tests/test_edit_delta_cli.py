# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Usage: python3 test_edit_delta_cli.py <build>/origami-score"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import yaml


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def encoded(payload):
    return (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode()


def edit(parameter, direction, **changes):
    row = {
        "solution_index": 0,
        "solution_id": "first",
        "exact_index": 0,
        "solution_name": "fixture-solution",
        "kernel_name": "fixture-kernel",
        "problem": {"m": 2048, "n": 512, "batch": 1, "k": 1024},
        "param": parameter,
        "from": 4,
        "to": 1,
        "direction": direction,
        "legal": True,
        "runtime_expressible": True,
        "code_object_sha256": None,
        "reject_reasons": [],
        "derived_changes": {},
        "active_signature": "f" * 64,
        **changes,
    }
    return dict(row, id=hashlib.sha256(encoded(row)).hexdigest())


class ScoreContract(unittest.TestCase):
    module = None

    def setUp(self):
        self.document = {
            "schema": "optgraph.edits/1",
            "arch": "gfx942",
            "source": {
                "logic_file": "edit_delta.yaml",
                "logic_sha256": hashlib.sha256(
                    (FIXTURES / "edit_delta.yaml").read_bytes()
                ).hexdigest(),
                "tensilelite_git": "0" * 40,
            },
            "edits": [edit("GlobalSplitU", "removal"), edit("WorkGroupMapping", "change")],
            "equivalence": [],
        }

    def invoke(self, *args, expected=0, root=FIXTURES, data=None, env=None):
        completed = subprocess.run(
            [self.scorer, "--repo-root", root, *args],
            input=encoded(self.document) if data is None else data,
            env=env,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(completed.returncode, expected, completed.stderr)
        if expected:
            self.assertEqual(completed.stdout, b"")
        return completed.stdout

    def score_logic(self, data):
        source = self.document["source"]
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / source["logic_file"]).write_bytes(data)
            source["logic_sha256"] = hashlib.sha256(data).hexdigest()
            return json.loads(self.invoke(root=root))["scores"]

    def test_round_trip(self):
        first = self.invoke()
        self.assertEqual(first, self.invoke())
        result = json.loads(first)
        self.assertEqual(first, encoded(result))
        self.assertEqual(result["schema"], "optgraph.scores/1")
        self.assertEqual(set(result["backends"]), {"origami-analytical", "formocast"})
        self.assertEqual(result["backends"]["origami-analytical"]["accuracy_ref"], "not applicable")
        self.assertEqual(result["backends"]["formocast"]["accuracy_ref"], "unmeasured")
        for info in result["backends"].values():
            self.assertGreater(info["eval_ms_median"], 0)
            self.assertTrue(info["accuracy_ref"])
        self.assertEqual(
            [(row["edit_id"], row["backend"]) for row in result["scores"]],
            [
                (item["id"], name)
                for item in self.document["edits"]
                for name in sorted(result["backends"])
            ],
        )
        for row in result["scores"]:
            if row["backend"] == "origami-analytical":
                edit = next(item for item in self.document["edits"] if item["id"] == row["edit_id"])
                self.assertEqual(row["status"], "unsupported", row)
                self.assertIn(edit["param"], row["detail"])
                for field in ("base_us", "edit_us", "predicted_delta_pct"):
                    self.assertIsNone(row[field])
                continue
            self.assertEqual(row["status"], "ok", row)
            self.assertGreater(row["base_us"], 0)
            self.assertGreater(row["edit_us"], 0)
            self.assertTrue(math.isfinite(row["predicted_delta_pct"]))
            self.assertAlmostEqual(
                row["predicted_delta_pct"], 100 * (row["edit_us"] / row["base_us"] - 1)
            )
        simulated = json.loads(self.invoke("--backend", "formocast"))["scores"]
        self.assertEqual(
            simulated, [row for row in result["scores"] if row["backend"] == "formocast"]
        )
        self.assertEqual(simulated[0]["base_us"], simulated[1]["base_us"])
        self.assertNotEqual(simulated[0]["edit_us"], simulated[1]["edit_us"])
        self.assertTrue(all(row["predicted_delta_pct"] != 0 for row in simulated))

    def test_exact_logic_uses_slots_not_duplicate_solution_labels(self):
        self.document["edits"] = [
            edit(
                "GlobalSplitU",
                "addition",
                solution_index=1,
                solution_id=self.document["source"]["logic_sha256"] + ":1",
                solution_name="second-solution",
                kernel_name="second-kernel",
                exact_index=1,
                problem={"m": 2048, "n": 512, "batch": 1, "k": 2048},
                **{"from": 1, "to": 2},
            )
        ]
        for row in json.loads(self.invoke("--backend", "formocast"))["scores"]:
            self.assertEqual(row["status"], "ok", row)

    def test_provenance_pins_the_request_and_models(self):
        data = encoded(self.document)
        result = json.loads(self.invoke("--backend", "formocast", data=data))
        provenance = result["provenance"]
        self.assertEqual(provenance["input_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(provenance["requested_backends"], ["formocast"])
        for key in ("logic_sha256", "tensilelite_git"):
            self.assertEqual(provenance[key], self.document["source"][key])
        for key in ("origami_source_hash", "scorer_source_hash"):
            self.assertRegex(provenance[key], r"^sha256:[0-9a-f]{64}$")
        profile = provenance["hardware"]
        self.assertEqual(profile["arch"], "gfx942")
        self.assertEqual(profile["N_CU"], 304)
        self.assertEqual(profile["NUM_XCD"], 8)
        self.assertEqual(profile["compute_clock_ghz"], 2.1)
        self.assertEqual(profile["lds_capacity"], 65536)
        self.assertEqual(profile["L2_capacity"], 4194304)
        self.assertEqual(profile["rf_capacity"], 524288)
        self.assertEqual(profile["formocast"]["NumCUs"], 304)
        self.assertGreater(profile["formocast"]["math_frequency"], 0)
        self.document["source"]["tensilelite_git"] = "not-a-commit"
        self.invoke(expected=2)

    def native(self):
        """The scorer's native module, from beside the executable."""
        import importlib.machinery
        import importlib.util

        if ScoreContract.module is not None:
            return ScoreContract.module
        (path,) = sorted(Path(self.scorer).resolve().parent.glob("_origami_edit_delta*.so"))
        loader = importlib.machinery.ExtensionFileLoader("_origami_edit_delta", str(path))
        spec = importlib.util.spec_from_file_location(
            "_origami_edit_delta", str(path), loader=loader
        )
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        ScoreContract.module = module  # the module registers its types once per process
        return module

    def test_profiles_come_from_device_records(self):
        native = self.native()
        names = list(native.architectures())
        header = (Path(__file__).resolve().parents[1] / "include/origami/hardware.hpp").read_text()
        body = header[header.index("enum class architecture_t") :]
        listed = [n.strip() for n in body[body.index("{") + 1 : body.index("}")].split(",")]
        self.assertEqual(names, [n for n in listed if n and n != "Count"])
        records = json.loads(
            (Path(__file__).resolve().parents[1] / "edit_delta/devices.json").read_text()
        )
        self.assertEqual([dict(r) for r in native.reference_devices()], records["devices"])
        shape = {"m": 1024, "n": 1024, "k": 1024, "batch": 1}
        units = set()
        for arch in names:
            # HIP-style properties build a profile for every architecture Origami names.
            device = {
                "kind": "properties",
                "arch": arch,
                "multiProcessorCount": 48,
                "sharedMemPerBlock": 65536,
                "regsPerBlock": 131072,
                "l2CacheSize": 4194304,
                "clockRate": 2400000,
                "memoryClockRate": 1600000,
                "numXccs": None,
                "pciChipId": None,
                "uniformSummationOrder": 0,
            }
            profile = native.profile(arch, device)
            self.assertIn(profile.hardware["N_CU"], (48, 96), arch)
            units.add(profile.hardware["N_CU"])
            self.assertFalse(profile.uniform_summation_order)  # the record's handle default
            self.assertEqual((profile.num_cus, profile.stream_k_scheduling_mode), (0, 0))
            self.assertFalse(profile.contention_unknown)
            profile = native.profile(arch, device, {"uniform_summation_order": True})
            self.assertTrue(profile.uniform_summation_order)
            source = native.runtime_profile_source(arch, device)
            self.assertTrue(source["exact"] and not source["reference"], arch)
            table = native.instructions(arch, device)
            self.assertTrue(table, arch)
            name, entry = next((n, e) for n, e in table.items() if e["id"] is not None)
            m, n, k, _ = entry["instructions"][0]
            # A kernel as the host's loader holds its size mapping.
            kernel = {
                "macroTile": [m, n, 1],
                "depthU": k * max(1, 32 // k),
                "matrixInstruction": [m, n, k, 1],
                "workGroup": [profile.hardware["wavefront_size"], 1, 1],
                "customMainLoopScheduling": 0,
                "CUOccupancy": 1,
                "workGroupMapping": 1,
                "workGroupMappingXCC": 1,
                "workGroupMappingXCCGroup": -1,
                "nonTemporalA": 0,
                "nonTemporalB": 0,
                "NonTemporalD": 0,
                "workspaceSizePerElemC": 0,
                "globalAccumulation": 0,
                "globalSplitU": 1,
                "grvwA": 1,
                "grvwB": 1,
                "gwvwD": 1,
                "VectorWidthA": 1,
                "VectorWidthB": 1,
                "LocalSplitU": 1,
                "DirectToVgprA": False,
                "DirectToVgprB": False,
                "DirectToLdsA": False,
                "DirectToLdsB": False,
                "WaveGroup": [1, 1],
                "PrefetchGlobalRead": 2,
            }
            kind = dict.fromkeys(("DataType", "DestDataType", "ComputeDataType"), entry["id"])
            ranked = native.rank_latency(profile, kind, kernel, shape)
            self.assertEqual((ranked["status"], ranked["mi_known"]), ("ok", True), (arch, name))
            # CUCount is the count HIP reports, as the record's multiProcessorCount is. The
            # scoring entry points check it before they read the edit or the shape.
            mismatch = "logic CU count does not match the hardware profile"
            for count in (24, 48, 96):
                stated = {"CUCount": count}
                counted = native.rank_latency(profile, kind, kernel | stated, shape)
                self.assertEqual(counted["status"] == "ok", count == 48, (arch, count))
                self.assertEqual(mismatch in counted["detail"], count != 48, (arch, count))
                for entry, rest in ((native.score, ({},)), (native.score_kernels, (stated, {}))):
                    with self.assertRaises(Exception) as caught:
                        entry("formocast", arch, kind, stated, *rest, device)
                    self.assertEqual(mismatch in str(caught.exception), count != 48, (arch, count))
            pair = [kernel, dict(kernel, depthU=4 * k), dict(kernel, BufferLoad=False)]
            order = [index for index, _ in native.rank_order(profile, kind, pair, shape)]
            self.assertEqual(sorted(order), [0, 1, 2])
            # The pick is the first kernel of Origami's order that the caller admits.
            for admitted in ([True, True, True], [False, True, True], [False, False, False]):
                expected = next((i for i in order if admitted[i]), -1)
                picks = native.rank_picks(profile, kind, pair, [shape], [[a] for a in admitted])
                self.assertEqual(list(picks), [expected], arch)
            # Under uniform summation order a kernel that splits K without ordering it is out.
            split = dict(kernel, globalAccumulation=1, globalSplitU=4)
            odd = dict(kernel, globalAccumulation=5)
            refused = native.selection_refusals(profile, kind, [kernel, split, odd], [shape])
            self.assertEqual(
                [list(row) for row in refused],
                [[None], ["GlobalAccumulation"], ["GlobalAccumulation"]],
            )
            self.assertIn("GlobalAccumulation", native.selection_tokens())
            unread = native.rank_latency(profile, kind, {"MacroTile0": m}, shape)
            self.assertNotEqual(unread["status"], "ok")
            self.assertIn("macroTile", unread["detail"])
            # An architecture without a reference record is refused by name.
            if not any(r["arch"] == arch for r in records["devices"]):
                with self.assertRaisesRegex(ValueError, f"no device record for {arch}"):
                    native.hardware_profile(arch)
                with self.assertRaisesRegex(ValueError, f"no device record for {arch}"):
                    native.profile(arch)
        # Both kinds of profile are there, one CU per unit HIP reports and two.
        self.assertEqual(units, {48, 96})
        with self.assertRaisesRegex(ValueError, "names no architecture gfxX"):
            native.profile("gfxX")
        device["arch"] = names[0]
        for change, why in (
            ({"multiProcessorCount": None}, "has no multiProcessorCount"),
            ({"multiProcessorCount": -1}, "multiProcessorCount is -1"),
            ({"memoryClockRate": 0}, "memoryClockRate is 0"),
            ({"numXccs": -1}, "numXccs is -1"),
            ({"uniformSummationOrder": 2}, "uniformSummationOrder is 2"),
            ({"kind": "nominal", "compute_units": 0}, "compute_units is 0"),
            ({"kind": "tuned"}, "unknown device record kind tuned"),
            ({"arch": "other"}, "is of other"),
            ({"kind": None}, "has no kind"),
        ):
            broken = {
                k: v
                for k, v in (device | change).items()
                if v is not None or k in ("numXccs", "pciChipId")
            }
            with self.assertRaisesRegex(ValueError, why):
                native.profile(names[0], broken)
        with self.assertRaisesRegex(ValueError, "has no kind"):
            native.profile(names[0], device | {"kind": None})
        for key in ("numXccs", "pciChipId"):
            with self.assertRaisesRegex(ValueError, f"does not state {key}"):
                native.profile(names[0], {k: v for k, v in device.items() if k != key})
        for policy in ({"stagger": 1}, {"num_cus": -1}, {"stream_k_scheduling_mode": 3}):
            with self.assertRaisesRegex(ValueError, "invalid ranking policy"):
                native.profile(names[0], device, policy)

    def test_an_architecture_without_a_record_is_reported_with_its_reason(self):
        native = self.native()
        named = {record["arch"] for record in native.reference_devices()}
        arch = next(name for name in native.architectures() if name not in named)
        logic = yaml.safe_load((FIXTURES / "edit_delta.yaml").read_bytes())
        logic["ArchitectureName"] = arch
        self.document["arch"] = arch
        source = self.document["source"]
        data = encoded(logic)
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / source["logic_file"]).write_bytes(data)
            source["logic_sha256"] = hashlib.sha256(data).hexdigest()
            result = json.loads(self.invoke(root=root))
        hardware = result["provenance"]["hardware"]
        self.assertEqual((hardware["arch"], hardware["supported"]), (arch, False))
        self.assertIn(f"no device record for {arch}", hardware["detail"])
        for row in result["scores"]:
            self.assertEqual(row["status"], "unsupported")
            self.assertIn("unsupported hardware profile", row["detail"])

    def test_refusals_are_per_edit(self):
        for invalid in (
            {"legal": False},
            {"reject_reasons": ["inconsistent verdict"]},
            {"param": "DepthU"},
            {"solution_index": 18},
            {"solution_id": "other"},
            {"exact_index": 1},
            {"from": 8},
            {"kernel_name": "other"},
            {"to": 0},
            {"to": 4},
            {"to": 65537},
            {"to": True},
        ):
            with self.subTest(invalid=invalid):
                self.document["edits"][0] = edit("GlobalSplitU", "removal", **invalid)
                refused, valid = json.loads(self.invoke("--backend", "formocast"))["scores"]
                self.assertEqual(refused["status"], "unsupported")
                self.assertTrue(refused["detail"])
                self.assertIsNone(refused["predicted_delta_pct"])
                self.assertEqual(valid["status"], "ok")

    def test_stale_and_duplicate_edit_ids(self):
        self.document["edits"][0]["to"] = 3
        self.invoke(expected=2)
        self.document["edits"][0] = self.document["edits"][1]
        self.invoke(expected=2)

    def test_logical_id_is_not_evidence(self):
        source = self.document["source"]
        source["edit_id_scheme"] = "logic-row-v1"
        row = self.document["edits"][0]
        self.document["edits"] = [row]
        self.invoke(expected=2)
        identity = {
            "logic_sha256": source["logic_sha256"],
            "exact_index": 0,
            "solution_index": 0,
            "param": "GlobalSplitU",
            "from": 4,
            "to": 1,
        }
        row["id"] = hashlib.sha256(encoded(identity)).hexdigest()
        before = json.loads(self.invoke("--backend", "formocast"))
        self.assertEqual(before["provenance"]["edit_id_scheme"], "logic-row-v1")
        self.assertEqual(before["scores"][0]["status"], "ok")
        row["code_object_sha256"] = "c" * 64
        after = json.loads(self.invoke("--backend", "formocast"))
        self.assertEqual(before["scores"], after["scores"])
        digest = hashlib.sha256(encoded(self.document)).hexdigest()
        self.assertEqual(after["provenance"]["input_sha256"], digest)
        self.assertNotEqual(before["provenance"]["input_sha256"], digest)
        self.document["edits"].append(dict(row, code_object_sha256=None))
        self.invoke(expected=2)
        self.document["edits"].pop()
        row["problem"]["m"] = 1024
        refused = json.loads(self.invoke("--backend", "formocast"))["scores"][0]
        self.assertEqual(refused["status"], "unsupported")
        self.assertIsNone(refused["predicted_delta_pct"])
        row["exact_index"] = 1
        self.invoke(expected=2)
        row["exact_index"] = 0
        del source["edit_id_scheme"]
        self.invoke(expected=2)

    def test_unknown_id_scheme_is_not_legacy(self):
        for marker in (None, "", "logic-row-v2"):
            self.document["source"]["edit_id_scheme"] = marker
            self.invoke(expected=2)
        self.document["edits"] = []
        self.invoke(expected=2)

    def test_derived_changes(self):
        self.document["edits"] = [
            edit("GlobalSplitU", "removal", derived_changes=changes)
            for changes in (
                {"WorkspaceCheck": [[4, 0, 4], [4, 0, 1]]},
                {"WorkspaceCheck": [[4, 0, 4], [4, 0, 2]]},
                {"_GlobalAccumulation": ["MultipleBufferSingleKernel", None]},
                {"DepthU": [32, 64]},
            )
        ]
        rows = json.loads(self.invoke("--backend", "formocast"))["scores"]
        self.assertEqual([row["status"] for row in rows], ["ok"] + ["unsupported"] * 3)
        self.assertIn("_GlobalAccumulation", rows[2]["detail"])

    def test_auto_gsu_matches_explicit_split(self):
        logic = yaml.safe_load((FIXTURES / "edit_delta.yaml").read_bytes())
        for split, target, direction in ((2, 1, "removal"), (1, 2, "addition")):
            with self.subTest(split=split):
                values = {"from": split, "to": target}
                changes = {"WorkspaceCheck": [[4, 0, split], [4, 0, target]]}
                self.document["edits"] = [
                    edit("GlobalSplitU", direction, derived_changes=changes, **values)
                ]
                logic["Solutions"][0]["GlobalSplitU"] = split
                explicit = self.score_logic(encoded(logic))

                resolved = {**changes, "AutoGSU": [-1, split]}
                self.document["edits"] = [
                    edit("GlobalSplitU", direction, derived_changes=resolved, **values)
                ]
                logic["Solutions"][0]["GlobalSplitU"] = -1
                automatic = self.score_logic(encoded(logic))
                simulated, stock = automatic
                self.assertEqual(simulated["status"], "ok", simulated)
                self.assertTrue(math.isfinite(simulated["predicted_delta_pct"]))
                self.assertEqual(stock["status"], "unsupported", stock)
                self.assertIn("does not read GlobalSplitU", stock["detail"])
                for actual, expected in zip(automatic, explicit):
                    self.assertEqual(dict(actual, edit_id=expected["edit_id"]), expected)

    def test_inconsistent_auto_gsu_is_unsupported(self):
        logic = yaml.safe_load((FIXTURES / "edit_delta.yaml").read_bytes())
        workspace = {"WorkspaceCheck": [[4, 0, 4], [4, 0, 1]]}
        marker = {"AutoGSU": [-1, 4]}
        changes = {**workspace, **marker}

        def check_refusals(raw, edits):
            logic["Solutions"][0]["GlobalSplitU"] = raw
            self.document["edits"] = edits
            rows = self.score_logic(encoded(logic))
            self.assertEqual(len(rows), 2 * len(edits))
            for row in rows:
                self.assertEqual(row["status"], "unsupported", row)
                self.assertTrue(row["detail"])
                for field in ("base_us", "edit_us", "predicted_delta_pct"):
                    self.assertIsNone(row[field])

        request = edit("GlobalSplitU", "removal", derived_changes=changes)
        for raw in (4, 2, -1.0):
            check_refusals(raw, [request])
        logic["Solutions"][0]["WorkGroupMapping"] = -1
        check_refusals(4, [edit("WorkGroupMapping", "change", derived_changes=changes)])
        del logic["Solutions"][0]["WorkGroupMapping"]
        invalid = [
            {},
            workspace,
            marker,
            {**changes, "DepthU": [32, 64]},
            {**changes, "_GlobalAccumulation": [None, "MultipleBuffer"]},
            {**marker, "WorkspaceCheck": [[4, 0, -1], [4, 0, 1]]},
            {**marker, "WorkspaceCheck": [[4, 0, 4], [4, 0, 2]]},
            {**marker, "WorkspaceCheck": [[4, 0, 4], [8, 0, 1]]},
        ]
        for pair in (None, [-1], [-1, 4, 1], [0, 4], [-1, 2], [-1.0, 4], [-1, 4.0]):
            invalid.append({**workspace, "AutoGSU": pair})
        edits = [edit("GlobalSplitU", "removal", derived_changes=item) for item in invalid]
        for split, target in ((0, 1), (-1, 1), (4, 0), (4, 4), (4, 33), (4, True)):
            derived = {"AutoGSU": [-1, split], "WorkspaceCheck": [[4, 0, split], [4, 0, target]]}
            values = {"from": split, "to": target}
            edits.append(edit("GlobalSplitU", "removal", derived_changes=derived, **values))
        derived = {"AutoGSU": [-1, True], "WorkspaceCheck": [[4, 0, 1], [4, 0, 2]]}
        edits.append(
            edit("GlobalSplitU", "addition", derived_changes=derived, **{"from": 1, "to": 2})
        )
        check_refusals(-1, edits)

    def test_unmodeled_reductions(self):
        original = (FIXTURES / "edit_delta.yaml").read_bytes()
        original = original.replace(b"GlobalSplitU: 4", b"GlobalSplitU: 1")
        self.document["edits"] = [edit("GlobalSplitU", "addition", **{"from": 1, "to": 2})]
        for method in (b"null", b"SingleBuffer", b"PartialsBuffer"):
            with self.subTest(method=method):
                scores = self.score_logic(original.replace(b"MultipleBufferSingleKernel", method))
                row = next(item for item in scores if item["backend"] == "formocast")
                self.assertEqual(row["status"], "unsupported", row)
                self.assertIsNone(row["predicted_delta_pct"])
                reason = "PartialsBuffer" if method == b"PartialsBuffer" else "_GlobalAccumulation"
                self.assertIn(reason, row["detail"])

    def test_ambiguous_json(self):
        original = encoded(self.document)
        for field in (b'"arch": "gfx942"', b'"to": 1'):
            data = original.replace(field, field + b", " + field, 1)
            self.assertNotEqual(original, data)
            self.invoke(expected=2, data=data)
        for token in (b"NaN", b"Infinity", b"-Infinity"):
            self.invoke(
                expected=2,
                data=original.replace(b'"equivalence": []', b'"equivalence": [' + token + b"]"),
            )

    def test_input_output_and_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "edits.json"
            output = Path(temp) / "scores.json"
            source.write_bytes(encoded(self.document))
            self.assertEqual(self.invoke("--input", source, "--output", output, data=b""), b"")
            self.assertEqual(output.read_bytes(), self.invoke())
        self.invoke(expected=2, env={**os.environ, "ANALYTICAL_GEMM_DEBUG": "0"})

    def test_source_stays_under_root(self):
        self.document["source"]["logic_file"] = str(FIXTURES / "edit_delta.yaml")
        self.invoke(expected=2)
        self.document["source"]["logic_file"] = "../fixtures/edit_delta.yaml"
        self.invoke(expected=2)
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "link.yaml").symlink_to(FIXTURES / "edit_delta.yaml")
            self.document["source"]["logic_file"] = "link.yaml"
            self.invoke(expected=2, root=root)

    def test_empty_plan_still_validates_source(self):
        self.document["edits"] = []
        result = json.loads(self.invoke())
        self.assertEqual(result["scores"], [])
        self.assertTrue(result["backends"])
        self.document["source"]["logic_sha256"] = "a" * 64
        self.invoke(expected=2)
        del self.document["source"]
        self.invoke(expected=2)

    def test_inconsistent_launch_geometry(self):
        original = (FIXTURES / "edit_delta.yaml").read_bytes()
        for old, new in (
            (b"NumThreads: 256", b"NumThreads: 257"),
            (b"MIWaveGroup: [2, 2]", b"MIWaveGroup: [1, 1]"),
            (b"WavefrontSize: 64", b"WavefrontSize: 32"),
            (b"StreamK: 0", b"WaveSplitK: true"),
            (b"StreamK: 0", b"TileProcessingStrategy: StreamK"),
            (b"StreamK: 0", b"TileProcessingStrategy: DataParallel"),
            (b"StreamK: 0", b"CUCount: 20"),
            (b"ProblemType:", b"ProblemType:\n  FusedA2A: GemmA2A"),
            (b"ProblemType:", b"ProblemType:\n  OperationType: ConvolutionForward"),
        ):
            with self.subTest(new=new):
                scores = self.score_logic(original.replace(old, new))
                self.assertEqual(len(scores), 4)
                for row in scores:
                    self.assertEqual(row["status"], "unsupported", row)
                    self.assertIsNone(row["base_us"])

    def test_list_logic_matches_dictionary(self):
        logic = yaml.safe_load((FIXTURES / "edit_delta.yaml").read_bytes())
        reference = json.loads(self.invoke())["scores"]
        legacy = [
            {"MinimumRequiredVersion": "5.0.0"},
            "fixture",
            {"Architecture": "gfx942", "CUCount": 304},
            [],
            logic["ProblemType"],
            logic["Solutions"],
            logic["IndexOrder"],
            logic["ExactLogic"],
            None,
            None,
            None,
            "Equality",
            logic["DefaultSolution"],
        ]
        self.assertEqual(self.score_logic(encoded(legacy)), reference)
        legacy[2] = "gfx942"
        legacy[5] = [{**legacy[12], **solution} for solution in legacy[5]]
        self.assertEqual(self.score_logic(encoded(legacy[:9])), reference)

    def test_generated_kernel_name_needs_independent_identity(self):
        original = (FIXTURES / "edit_delta.yaml").read_bytes()
        data = original.replace(b"    KernelNameMin: fixture-kernel\n", b"")
        for row in self.score_logic(data):
            if row["backend"] == "origami-analytical":
                self.assertEqual(row["status"], "unsupported", row)
                continue
            self.assertEqual(row["status"], "ok", row)
            self.assertIn("No stored kernel name", row["detail"])
        self.document["edits"] = [
            edit("GlobalSplitU", "removal", solution_id="other"),
            edit("GlobalSplitU", "removal", solution_name=""),
            edit("GlobalSplitU", "removal", solution_name="other"),
        ]
        for row in self.score_logic(data):
            self.assertEqual(row["status"], "unsupported", row)

    def test_mixed_fp8_and_missing_loop_clocks(self):
        data = (FIXTURES / "edit_delta.yaml").read_bytes()
        data = data.replace(b"[32, 32, 8, 1]", b"[32, 32, 16, 1]")
        data = data.replace(b"  MathClocksUnrolledLoop: 2048\n", b"")
        data = data.replace(b"  CUOccupancy: 2\n", b"")
        for pair, left, right in ((13, 11, 12), (14, 12, 11)):
            packed = f"DataType: {pair}\n  DataTypeA: {pair}\n  DataTypeB: {pair}"
            split = f"DataType: {left}\n  DataTypeA: {left}\n  DataTypeB: {right}\n  MacDataTypeB: {right}"
            scores = self.score_logic(data.replace(b"DataType: 7", packed.encode(), 1))
            self.assertEqual(
                scores, self.score_logic(data.replace(b"DataType: 7", split.encode(), 1))
            )
            for row in scores:
                if row["backend"] == "formocast":
                    self.assertEqual(row["status"], "ok", row)
                    self.assertIn("Missing loop clocks", row["detail"])
                    self.assertIn("CUOccupancy: using 1", row["detail"])
                else:
                    self.assertEqual(row["status"], "unsupported", row)

    def structural(self, param, before, after, state=None, **changes):
        """A legal structural edit with the stored fields it rewrites, as a caller supplies them."""
        row = {
            "tier": "compile_time",
            "solution_index": 0,
            "solution_id": "first",
            "exact_index": 0,
            "problem": {"m": 2048, "n": 512, "batch": 1, "k": 1024},
            "param": param,
            "from": before,
            "to": after,
            "legal": True,
            "reject_reasons": [],
            "state": {param: after, **(state or {})},
            "removed": [],
            **changes,
        }
        return dict(row, id=hashlib.sha256(encoded(row)).hexdigest())

    def test_structural_edits_compare_two_kernels(self):
        tile = self.structural("MIWaveTile", [2, 2], [1, 2], {"MacroTile0": 64})
        depth = self.structural("DepthU", 32, 64)
        unread = self.structural("PrefetchLocalRead", 1, 3)
        logic = yaml.safe_load((FIXTURES / "edit_delta.yaml").read_bytes())
        logic["DefaultSolution"].update(MIWaveTile=[2, 2], PrefetchLocalRead=1)
        self.document["edits"] = [tile, depth, unread]
        rows = self.score_logic(encoded(logic))
        by_edit = {(row["edit_id"], row["backend"]): row for row in rows}
        for item in (tile, depth):
            for backend in ("formocast", "origami-analytical"):
                row = by_edit[item["id"], backend]
                self.assertEqual(row["status"], "ok", row)
                self.assertNotEqual(row["base_us"], row["edit_us"])
                self.assertAlmostEqual(
                    row["predicted_delta_pct"], 100 * (row["edit_us"] / row["base_us"] - 1)
                )
            self.assertIn("Loop clocks of both kernels", by_edit[item["id"], "formocast"]["detail"])
        # Both launch the stored split, so the incumbent's time does not depend on the edit.
        self.assertEqual(
            by_edit[tile["id"], "formocast"]["base_us"],
            by_edit[depth["id"], "formocast"]["base_us"],
        )
        for backend in ("formocast", "origami-analytical"):
            row = by_edit[unread["id"], backend]
            self.assertEqual(row["status"], "unsupported", row)
            self.assertIn("reads no field", row["detail"])
            self.assertIsNone(row["predicted_delta_pct"])
        self.assertEqual(rows, self.score_logic(encoded(logic)))

    def test_every_tensilelite_type_is_converted_or_refused_by_name(self):
        native = self.native()
        rows = [dict(row) for row in native.data_types()]
        root = Path(__file__).resolve().parents[1]
        enum = root.parents[1] / "projects/hipblaslt/tensilelite/rocisa/rocisa/include/enum.hpp"
        if not enum.is_file():
            self.skipTest("requires TensileLite's type table")
        body = enum.read_text()
        body = body[body.index("enum class DataType") :]
        named = [n.strip() for n in body[body.index("{") + 1 : body.index("}")].split(",")]
        named = [n for n in named if n and n != "Count" and not n.startswith("None")]
        # There is one row per TensileLite type in enum order, so the ids are the enum's.
        self.assertEqual([(row["id"], row["name"]) for row in rows], list(enumerate(named)))
        origami = (root / "src/origami/types.cpp").read_text()
        known = set(re.findall(r'case data_type_t::(\w+): return "\1";', origami))
        self.assertTrue({"Float4", "Float6", "BFloat6", "Int4"} <= known)
        for row in rows:
            # A type Origami names converts to it. Any other type has no Origami type.
            self.assertEqual(row["origami"], row["name"] if row["name"] in known else None, row)
            self.assertEqual(row["bits"] is None, row["origami"] is None, row)
            if row["origami"]:
                self.assertEqual(row["bits"], round(8 * row["bytes"]), row)
        mixed = {row["name"]: (row["operand_a"], row["operand_b"]) for row in rows}
        self.assertEqual(mixed["Float8BFloat8"], ("Float8", "BFloat8"))
        self.assertEqual(mixed["BFloat8Float8_fnuz"], ("BFloat8_fnuz", "Float8_fnuz"))
        self.assertEqual(mixed["Float4"], ("Float4", "Float4"))
        self.assertNotRegex((root / "edit_delta/bindings.cpp").read_text(), r"case \d+:")
        ids = {row["name"]: row["id"] for row in rows}
        profile = native.profile("gfx950")
        kernel = {
            "macroTile": [64, 64, 1],
            "depthU": 256,
            "matrixInstruction": [16, 16, 128, 1],
            "workGroup": [256, 1, 1],
            "customMainLoopScheduling": 0,
            "CUOccupancy": 1,
            "workGroupMapping": 8,
            "workGroupMappingXCC": 1,
            "workGroupMappingXCCGroup": -1,
            "nonTemporalA": 0,
            "nonTemporalB": 0,
            "NonTemporalD": 0,
            "workspaceSizePerElemC": 0,
            "globalAccumulation": 0,
            "globalSplitU": 1,
            "grvwA": 1,
            "grvwB": 1,
            "gwvwD": 1,
            "VectorWidthA": 1,
            "VectorWidthB": 1,
            "LocalSplitU": 1,
            "DirectToVgprA": False,
            "DirectToVgprB": False,
            "DirectToLdsA": False,
            "DirectToLdsB": False,
            "WaveGroup": [2, 2],
            "PrefetchGlobalRead": 2,
        }
        shape = {"m": 4096, "n": 4096, "k": 4096, "batch": 1}
        for a, b in (
            ("Float4", "Float8"),
            ("Float8", "Float4"),
            ("Float6", "BFloat6"),
            ("BFloat6", "Float6"),
            ("Float4", "Float4"),
            ("Float8", "Float8"),
        ):
            kind = {
                "DataType": ids[a],
                "DataTypeA": ids[a],
                "DataTypeB": ids[b],
                "MacDataTypeA": ids[a],
                "MacDataTypeB": ids[b],
                "DestDataType": ids["Float"],
                "DataTypeMXSA": ids["E8"],
                "DataTypeMXSB": ids["E8"],
                "MXBlockA": 32,
                "MXBlockB": 16,
            }
            ranked = native.rank_latency(profile, kind, kernel, shape)
            self.assertEqual((ranked["status"], ranked["mi_known"]), ("ok", True), (a, b, ranked))
            # The ranking problem carries both operand types and the elements one scale covers.
            given = native.rank_inputs(profile, kind, kernel, shape)["problem"]
            self.assertEqual((given["a_dtype"], given["b_dtype"], given["mi_dtype"]), (a, b, a))
            self.assertEqual((given["a_mx_block_size"], given["b_mx_block_size"]), (32, 16))
            # A scale covers the block along K times the block along the free dimension, as
            # the runtime counts it. A free block that is missing or 0 counts as 1.
            for free, covered in ((4, 128), (1, 32), (0, 32), (None, 32)):
                tile = kind | {"MXBlockFreeA": free, "MXBlockFreeB": 2}
                given = native.rank_inputs(profile, tile, kernel, shape)["problem"]
                self.assertEqual(
                    (given["a_mx_block_size"], given["b_mx_block_size"]), (covered, 32), free
                )
            unscaled = kind | {"MXBlockA": 0, "MXBlockFreeA": 4}
            given = native.rank_inputs(profile, unscaled, kernel, shape)["problem"]
            self.assertEqual((given["a_mx_block_size"], given["b_mx_block_size"]), (0, 16))
            # Each extent is one non-negative integer. TensileLite splits its list form.
            for key in ("MXBlockA", "MXBlockFreeA", "MXBlockB", "MXBlockFreeB"):
                for block in ([8, 32], "32", -1, True):
                    tiled = native.rank_latency(profile, kind | {key: block}, kernel, shape)
                    self.assertNotEqual(tiled["status"], "ok", (key, block))
                    self.assertIn(f"invalid {key}", tiled["detail"])
        # A record or a shape that cannot be a kernel or a problem is refused.
        for change, why in (
            ({"macroTile": [64]}, "invalid macroTile"),
            ({"WaveGroup": [2]}, "invalid WaveGroup"),
            ({"WaveGroup": [2, 4096]}, "invalid wave geometry"),
            ({"depthU": -1}, "invalid size"),
            ({"workGroupMapping": 2**32 + 1}, "invalid integer"),
        ):
            refused = native.rank_latency(profile, kind, kernel | change, shape)
            self.assertEqual(refused["status"], "unsupported", change)
            self.assertIn(why, refused["detail"])
        for axis in ("m", "n", "batch"):
            refused = native.rank_latency(profile, kind, kernel, shape | {axis: 0})
            self.assertEqual(refused["status"], "unsupported", axis)
            self.assertIn("invalid problem dimensions", refused["detail"])
        empty = native.rank_inputs(profile, kind, kernel, shape | {"k": 0})["problem"]
        self.assertEqual(list(empty["size"]), [4096, 4096, 0])
        for admitted in ([], [[]]):
            with self.assertRaisesRegex(ValueError, "invalid admitted"):
                native.rank_picks(profile, kind, [kernel], [shape], admitted)
        # A TF32 request sets the instruction type, and it does not hide a compute type that
        # Origami has no counterpart of.
        tf32 = dict.fromkeys(("DataType", "DataTypeA", "DataTypeB", "DestDataType"), ids["Float"])
        tf32["F32XdlMathOp"] = ids["XFloat32"]
        given = native.rank_inputs(profile, tf32, kernel, shape)["problem"]
        self.assertEqual((given["a_dtype"], given["mi_dtype"]), ("Float", "XFloat32"))
        with self.assertRaisesRegex(ValueError, "TensileLite's E8"):
            native.rank_inputs(profile, tf32 | {"MacDataTypeA": ids["E8"]}, kernel, shape)
        # Every type field holds an id of the table, whether or not a ranking reads it.
        fields = ("DataType", "DataTypeA", "DataTypeB", "MacDataTypeA", "MacDataTypeB")
        fields += (
            "DestDataType",
            "ComputeDataType",
            "F32XdlMathOp",
            "DataTypeMXSA",
            "DataTypeMXSB",
        )
        for key in fields:
            for bad in (len(rows), -1, "Float8", True):
                kind = {"DataType": ids["Float8"], "DestDataType": ids["Float"], key: bad}
                refused = native.rank_latency(profile, kind, kernel, shape)
                self.assertEqual(refused["status"], "unsupported", (key, bad))
                self.assertRegex(
                    refused["detail"],
                    f"unsupported data type: {key} is not an id of TensileLite's type table",
                )
                with self.assertRaisesRegex(ValueError, f"{key} is not an id"):
                    native.rank_inputs(profile, kind, kernel, shape)
        # An operand type Origami has no counterpart of (a scale type) is refused by name.
        for key in ("DataType", "DataTypeA", "DataTypeB", "MacDataTypeA", "DestDataType"):
            for bad, why in (
                (ids["E8"], f"TensileLite's E8 \\(id {ids['E8']}\\)"),
                (ids["E5M3"], "TensileLite's E5M3"),
                (ids["ComplexHalf"], "TensileLite's ComplexHalf"),
                (ids["ComplexBFloat16"], "TensileLite's ComplexBFloat16"),
            ):
                kind = {"DataType": ids["Float8"], "DestDataType": ids["Float"], key: bad}
                refused = native.rank_latency(profile, kind, kernel, shape)
                self.assertEqual(refused["status"], "unsupported", (key, bad))
                self.assertRegex(refused["detail"], "unsupported data type: .*" + why)
                with self.assertRaisesRegex(ValueError, why):
                    native.rank_inputs(profile, kind, kernel, shape)

    def test_narrow_and_mx_types_are_scored_through_the_cli(self):
        logic = yaml.safe_load((FIXTURES / "edit_delta.yaml").read_bytes())
        logic["ArchitectureName"] = "gfx950"
        logic["DefaultSolution"].update(
            MatrixInstruction=[16, 16, 128, 1], MacroTile0=64, MacroTile1=64, DepthU=128
        )
        logic["DefaultSolution"].pop("MathClocksUnrolledLoop")
        self.document["arch"] = "gfx950"
        depth = self.structural("DepthU", 128, 256)
        self.document["edits"] = [depth]
        ids = {row["name"]: row["id"] for row in self.native().data_types()}
        scored = {}
        for a, b in (("Float4", "Float8"), ("Float8", "Float4"), ("Float6", "BFloat6")):
            logic["ProblemType"].update(
                DataType=ids[a],
                DataTypeA=ids[a],
                DataTypeB=ids[b],
                MacDataTypeA=ids[a],
                MacDataTypeB=ids[b],
                DestDataType=ids["Float"],
                MXBlockA=32,
                MXBlockB=32,
            )
            rows = {row["backend"]: row for row in self.score_logic(encoded(logic))}
            analytical = rows["origami-analytical"]
            self.assertEqual(analytical["status"], "ok", analytical)
            self.assertNotEqual(analytical["base_us"], analytical["edit_us"])
            self.assertEqual(rows["formocast"]["status"], "unsupported", rows["formocast"])
            self.assertIn("whole-byte types", rows["formocast"]["detail"])
            scored[a, b] = analytical["base_us"]
        # The instruction type is the type of operand A, so a 4-bit A is not costed as an
        # 8-bit one.
        self.assertNotEqual(scored["Float4", "Float8"], scored["Float8", "Float4"])
        # A scale type is not an operand type. It is refused by name for each edit.
        logic["ProblemType"].update(DataTypeA=ids["E8"])
        for row in self.score_logic(encoded(logic)):
            self.assertEqual(row["status"], "unsupported", row)
            self.assertIn("TensileLite's E8", row["detail"])

    def test_structural_refusals_are_per_edit(self):
        logic = yaml.safe_load((FIXTURES / "edit_delta.yaml").read_bytes())
        logic["DefaultSolution"].update(MIWaveTile=[2, 2])
        valid = self.structural("DepthU", 32, 64)
        for invalid in (
            {"legal": False},
            {"reject_reasons": ["refused by the generator"]},
            {"param": "GlobalSplitU", "from": 4, "to": 1, "state": {"GlobalSplitU": 1}},
            {"state": {"DepthU": 32}},
            {"state": {"DepthU": 64, "SolutionUID": "other"}},
            {"state": {"DepthU": 64, "GlobalSplitU": 1}},
            {"state": {"DepthU": 64, "ClusterDim": [2, 2]}},
            {"state": {"DepthU": 64, "MacroTile0": 4096}},
            {"state": [], "to": 64},
            {"removed": ["DepthU"]},
            {"removed": ["CUCount"]},
            {"from": 16},
            {"to": 32, "state": {"DepthU": 32}},
            {"solution_index": 18},
            {"solution_id": "other"},
            {"exact_index": 1},
        ):
            with self.subTest(invalid=invalid):
                row = dict(self.structural("DepthU", 32, 64), **invalid)
                row.pop("id")
                row["id"] = hashlib.sha256(encoded(row)).hexdigest()
                self.document["edits"] = [row, valid]
                rows = self.score_logic(encoded(logic))
                self.assertEqual(len(rows), 4)
                for refused in rows[:2]:
                    self.assertEqual(refused["status"], "unsupported", refused)
                    self.assertTrue(refused["detail"])
                    self.assertIsNone(refused["predicted_delta_pct"])
                for kept in rows[2:]:
                    self.assertEqual(kept["status"], "ok", kept)
        # A name the edit states must be the stored one, as for a launch edit.
        for field in ("kernel_name", "solution_name"):
            row = dict(self.structural("DepthU", 32, 64), **{field: "other"})
            row.pop("id")
            row["id"] = hashlib.sha256(encoded(row)).hexdigest()
            self.document["edits"] = [row]
            rows = self.score_logic(encoded(logic))
            self.assertEqual(len(rows), 2)
            for refused in rows:
                self.assertEqual(refused["status"], "unsupported", refused)
                self.assertIn("name mismatch", refused["detail"])

    def test_bad_provenance_and_schema(self):
        self.document["source"]["logic_sha256"] = "a" * 64
        self.invoke(expected=2)
        self.document["schema"] = "optgraph.edits/2"
        self.invoke(expected=5)


if __name__ == "__main__":
    ScoreContract.scorer = sys.argv.pop(1)
    unittest.main()
