# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Add the compile-time tier of an optimization graph from a structure plan.

Each structural parameter of a kernel becomes a parameter node, and each value the
solution generator was asked about becomes an edit. An edit is legal or refused and
carries the state it re-derives, its forecast per exact row and the logic patch that
applies it. No edit here was measured, and none can become a tuning-cache overlay row.
"""

from __future__ import annotations

import json
import shlex
from collections import Counter
from pathlib import PurePosixPath

from . import structure
from .graph import (
    COMPILE_TIME,
    KERNEL_COUPLINGS,
    STATIC,
    _evaluation,
    analytical_evidence,
    evidence,
    measured_evidence,
    provenance_of,
)

UNTESTED = "Not measured on a GPU: testing it needs the rebuilt library."
NO_SCORER = "No scorer was run for the structural edits of this graph."
BENCH = "build/release/clients/hipblaslt-bench"
TIMING = ["--api_method", "cpp", "--algo_method", "heuristic", "--adaptive", "--use_gpu_timer"]


def value_text(value):
    """A stored value as compact JSON, which the patch command reads back."""
    return json.dumps(value, separators=(",", ":"))


def rebuild_command(logic_file, arch):
    """The scoped device-library build for one logic file, if it sits in a hipBLASLt tree."""
    parts = PurePosixPath(logic_file).parts
    if "Logic" not in parts or "library" not in parts or len(parts) - parts.index("Logic") < 4:
        return None
    project = PurePosixPath(*parts[: parts.index("library")]).as_posix()
    argv = ["invoke", "build", "-ca", arch, "-f", f"{parts[-3]}/{parts[-2]}/*"]
    return {
        "cwd": project,
        "argv": argv,
        "shell": f"(cd {shlex.quote(project)} && {shlex.join(argv)})",
        "bench": f"{project}/{BENCH}",
    }


class StructureLayer:
    """Nodes, edges and edits of the structural parameters of every planned kernel."""

    def __init__(self, builder):
        self.builder = builder
        self.plan = plan = builder.structure
        self.table = {entry["name"]: entry for entry in plan["parameters"]}
        self.quantities = {entry["key"]: entry for entry in plan["quantities"]}
        self.groups = {entry["name"]: entry["label"] for entry in plan["groups"]}
        self.forecasts = structure.forecasts(plan)
        predictions = plan.get("predictions")
        self.scored = predictions is not None
        self.kinds = {
            name: backend.get("kind")
            for name, backend in ((predictions or {}).get("backends") or {}).items()
        }
        self.text = builder.logic["text"] if builder.logic is not None else None
        self.unscored = plan.get("prediction_note") or NO_SCORER
        self.counts = Counter()
        self.domains = {name: Counter() for name in self.table}
        self.stored = {name: Counter() for name in self.table}
        self.targets = {name: set() for name in self.table}
        self.edges = {name: {"couples_to": set(), "constraints": set()} for name in self.table}

    # Kernels and parameters -----------------------------------------------------------

    def add(self):
        nodes = self.builder.graph.nodes
        for record in self.plan["solutions"]:
            slot = record["solution_index"]
            if f"solution:{slot}" not in nodes:
                continue
            self.counts["kernels"] += 1
            solution = nodes[f"solution:{slot}"]
            solution["structure"] = {
                "analyzed": record["reason"] is None,
                "reason": record["reason"],
                "quantities": record["quantities"],
                "lds": record["lds"],
                "companions": sorted(record["companions"]),
            }
            lines = self.text.context(slot) if self.text is not None else None
            if lines is not None:
                solution["logic_text"] = lines
            for parameter in record["parameters"]:
                self._parameter(record, parameter)

    def _parameter(self, record, parameter):
        builder, graph = self.builder, self.builder.graph
        slot, name = record["solution_index"], parameter["name"]
        entry = self.table[name]
        stored = parameter["stored"]
        candidates = parameter["candidates"]
        legal = sum(candidate["legal"] for candidate in candidates)
        identifier = f"parameter:{slot}:{name}"
        graph.node(
            identifier,
            "parameter",
            f"{entry['label']} = {value_text(stored)}",
            tier=COMPILE_TIME,
            provenance=STATIC,
            name=name,
            domain=name,
            coupling_group=entry["label"],
            group=entry["group"],
            solution=f"solution:{slot}",
            stored=stored,
            reason=parameter["reason"],
            candidates={"legal": legal, "blocked": len(candidates) - legal},
            rows=record["rows"],
        )
        graph.edge(
            "configures",
            f"solution:{slot}",
            identifier,
            tier=COMPILE_TIME,
            provenance=STATIC,
            stored=stored,
        )
        self.counts["parameters"] += 1
        self.stored[name][value_text(stored)] += 1
        coupled, limited = {}, False
        for candidate in candidates:
            self._edit(record, parameter, candidate, identifier)
            self.targets[name].add(value_text(candidate["to"]))
            for key in candidate["quantities"]:
                coupled[f"state:{key}"] = ("changes", self.quantities[key])
                if builder.configs[slot].get("MacroTile0"):
                    for target, relation in KERNEL_COUPLINGS.get(key, {}).items():
                        coupled.setdefault(target, (relation, None))
            usage = candidate["lds"]
            limited |= bool(usage) and (
                usage["used"] > usage["limit"] or "LdsNumBytes" in candidate["quantities"]
            )
        for key, (relation, quantity) in sorted(coupled.items()):
            target = builder._derived(key, COMPILE_TIME, quantity)
            graph.edge(
                "couples_to",
                identifier,
                target,
                tier=COMPILE_TIME,
                provenance=STATIC,
                relation=relation,
            )
            self.edges[name]["couples_to"].add(target)
        guards = {"generator-legality": None} if candidates else {}
        if limited and record["lds"]:
            guards["lds-capacity"] = record["lds"]["limit"]
        for guard, limit in guards.items():
            target = builder._guard(guard)
            graph.edge(
                "constrains", identifier, target, tier=COMPILE_TIME, provenance=STATIC, limit=limit
            )
            self.edges[name]["constraints"].add(target)

    # Edits -----------------------------------------------------------------------------

    def _trace(self, candidate):
        """The static guards of one candidate, with the generator's own words."""
        reason = None
        if not candidate["legal"]:
            reason = "; ".join(candidate["reject_reasons"])
        elif candidate["closure"]:
            again = ", ".join(
                f"{key} {value_text(before)} -> {value_text(after)}"
                for key, (before, after) in candidate["closure"].items()
            )
            reason = (
                f"Legal once TensileLite derives {again} again. Changed alone, it refuses: "
                + "; ".join(candidate["pinned_reject_reasons"])
            )
        trace = [
            _evaluation("generator-legality", "pass" if candidate["legal"] else "fail", reason)
        ]
        usage = candidate["lds"]
        if usage:
            fits = usage["used"] <= usage["limit"]
            trace.append(
                _evaluation(
                    "lds-capacity",
                    "pass" if fits else "fail",
                    (
                        None
                        if fits
                        else f"The kernel needs {usage['used']} bytes of LDS; the device has "
                        f"{usage['limit']}"
                    ),
                    observed=usage["used"],
                    limit=usage["limit"],
                    unit="bytes",
                )
            )
        return trace

    def _forecast(self, candidate):
        """One forecast for the kernel-wide edit and the model's answer for every exact row."""
        entries = self.forecasts.get(candidate["id"], [])
        summary = structure.summarize(entries)
        backends = summary["backends"]
        model = "/".join(backends) if backends else None
        kinds = sorted({self.kinds.get(name) or "model" for name in backends})
        proof = analytical_evidence(
            summary["expected_delta_pct"],
            model,
            {model: "/".join(kinds)} if model else {},
            [],
            summary["detail"] or (None if self.scored else self.unscored),
        )
        if summary["rows"] > 1:  # several rows share the kernel, so report how far they differ
            proof.update(
                range_pct=summary["expected_range_pct"],
                rows_scored=summary["rows_scored"],
                rows=summary["rows"],
            )
        rows = []
        for entry in entries:
            chosen = next(
                (row for row in entry["backends"] if row["backend"] == entry["expected_backend"]),
                None,
            )
            row = {"exact_index": entry["exact_index"], "backend": entry["expected_backend"]}
            if chosen is None:
                row["detail"] = entry["detail"]
            else:
                row.update(
                    delta_pct=entry["expected_delta_pct"],
                    base_us=chosen["base_us"],
                    edit_us=chosen["edit_us"],
                )
            rows.append(row)
        return rows, summary, proof

    def _recipe(self, record, name, candidate):
        """How to apply a legal edit, as the patch arguments and the exact lines it rewrites.

        ``patch`` lists (line, deleted, added) counted from the first line of the
        solution in the logic file. ``unset`` names fields that fall back to the
        file's defaults instead of being stored.
        """
        slot = record["solution_index"]
        after = {key: pair[1] for key, pair in candidate["changes"].items()}
        recipe = {
            "kind": "logic_patch",
            "arguments": [
                "--solution",
                str(slot),
                "--set",
                f"{name}={value_text(candidate['to'])}",
            ],
            "rebuild": "kernel" if candidate["kernel_changed"] else "library",
            "unset": sorted(candidate["removed"]),
            "patch": None,
        }
        if self.text is not None:
            _, drop = self.text.edit(slot, after, candidate["removed"])
            operations = self.text.operations(slot, after, candidate["removed"])
            recipe.update(unset=drop, patch=self.text.relative(slot, operations))
        return recipe

    def _edit(self, record, parameter, candidate, owner):
        builder, graph = self.builder, self.builder.graph
        slot, name = record["solution_index"], parameter["name"]
        label = self.table[name]["label"]
        stored, target = parameter["stored"], candidate["to"]
        rows = record["rows"]
        status = "untested" if candidate["legal"] else "illegal"
        trace = self._trace(candidate)
        entries, summary, forecast = self._forecast(candidate)
        proof = evidence(status, trace, forecast, measured_evidence(None, UNTESTED))
        provenance = provenance_of(proof)
        expected = summary["expected_delta_pct"]
        node = graph.node(
            f"edit:{candidate['id'][: builder.width]}",
            "edit",
            f"{label} {value_text(stored)} -> {value_text(target)}",
            tier=COMPILE_TIME,
            provenance=provenance,
            evidence=proof["class"],
            status=status,
            param=name,
            predicted_delta_pct=expected,
            kernel_changed=candidate["kernel_changed"],
            rows=rows,
            **{"from": stored, "to": target},
        )
        graph.edge("proposes", owner, node, tier=COMPILE_TIME, provenance=STATIC)
        changes = []
        for key, after in sorted(candidate["quantities"].items()):
            quantity = builder._derived(f"state:{key}", COMPILE_TIME, self.quantities[key])
            before = record["quantities"][key]
            changes.append(dict(quantity=quantity, before=before, after=after))
            graph.edge(
                "perturbs",
                node,
                quantity,
                tier=COMPILE_TIME,
                provenance=STATIC,
                before=before,
                after=after,
            )
        blockers = builder.guard_edges(node, trace, COMPILE_TIME, rows[0], passed=False)
        builder.outcome_edge(
            node,
            status,
            COMPILE_TIME,
            provenance,
            predicted_delta_pct=expected,
            predicted_backend=forecast["model"],
        )
        self.counts["edits"] += 1
        self.counts[proof["class"]] += 1
        self.counts["closure"] += bool(candidate["closure"])
        self.counts["same_kernel"] += candidate["kernel_changed"] is False
        self.domains[name]["legal" if candidate["legal"] else "blocked"] += 1
        legality = {
            "legal": candidate["legal"],
            "reject_reasons": candidate["reject_reasons"],
            "trace": trace,
            "blockers": blockers,
        }
        if candidate["closure"]:
            legality.update(
                closure=candidate["closure"],
                pinned_reject_reasons=candidate["pinned_reject_reasons"],
            )
        builder.edits.append(
            {
                "id": candidate["id"],
                "node": node,
                "tier": COMPILE_TIME,
                "provenance": provenance,
                "selector": f"{slot}/{name}={value_text(target)}",
                "solution": f"solution:{slot}",
                "parameter": owner,
                "rows": rows,
                "solution_index": slot,
                "param": name,
                "label": label,
                "from": stored,
                "to": target,
                "status": status,
                "measurable": False,
                "derived_changes": changes,
                "legality": legality,
                "kernel_changed": candidate["kernel_changed"],
                "lds": candidate["lds"],
                "changes": candidate["changes"],
                "prediction": {
                    "expected_delta_pct": expected,
                    "expected_range_pct": summary["expected_range_pct"],
                    "expected_backend": forecast["model"],
                    "rows": entries,
                },
                "measurement": None,
                "evidence": proof,
                "recipe": self._recipe(record, name, candidate) if candidate["legal"] else None,
            }
        )

    # Indexes ---------------------------------------------------------------------------

    def parameter_domains(self):
        domains = []
        for name, entry in self.table.items():
            counts = self.domains[name]
            domains.append(
                {
                    "name": name,
                    "label": entry["label"],
                    "description": entry["description"],
                    "tier": COMPILE_TIME,
                    "group": entry["group"],
                    "group_label": self.groups[entry["group"]],
                    "neighbors": entry["neighbors"],
                    "values": entry["values"],
                    "stored_values": [
                        dict(value=json.loads(text), kernels=count)
                        for text, count in sorted(self.stored[name].items())
                    ],
                    "target_values": [json.loads(text) for text in sorted(self.targets[name])],
                    "candidates": counts["legal"] + counts["blocked"],
                    "legal": counts["legal"],
                    "blocked": counts["blocked"],
                    "couples_to": sorted(self.edges[name]["couples_to"]),
                    "constraints": sorted(self.edges[name]["constraints"]),
                    "instances": sum(self.stored[name].values()),
                    "runtime_override": None,
                }
            )
        return domains

    def source(self):
        """What the structure plan covers and whether a model was asked about it."""
        plan, counts = self.plan, self.counts
        predictions = plan.get("predictions")
        hardware = ((predictions or {}).get("provenance") or {}).get("hardware") or {}
        modeled = hardware.get("N_CU")
        device = (self.builder.report.get("environment") or {}).get("compute_units")
        return {
            "logic_format": plan["source"]["logic_format"],
            "tensilelite_git": plan["source"]["tensilelite_git"],
            "tensilelite_dirty": plan["source"]["tensilelite_dirty"],
            "kernels": counts["kernels"],
            "parameters": counts["parameters"],
            "edits": counts["edits"],
            "legal": counts["edits"] - counts["blocked"],
            "blocked": counts["blocked"],
            "with_closure": counts["closure"],
            "kernel_unchanged": counts["same_kernel"],
            "forecast": counts["analytical"],
            "patchable": self.text is not None,
            "prediction": {
                "status": "scored" if self.scored else "not_run",
                "detail": None if self.scored else self.unscored,
                "backends": self.kinds,
                "modeled_compute_units": modeled,
                "plan_compute_units": (predictions or {}).get("compute_units"),
                "device_compute_units": device,
                "hardware_mismatch": bool(modeled and device and modeled != device),
            },
        }

    def commands(self):
        """How to apply, rebuild and time a structural edit outside a run."""
        source = self.builder.report["source"]
        rebuild = rebuild_command(source["logic_file"], self.builder.report["arch"])
        return {
            "patch": ["patch", "--logic", source["logic_file"]],
            "patch_outputs": ["--diff", "{name}.patch"],
            "apply": ["git", "apply", "{name}.patch"],
            "rebuild": rebuild,
            "bench": {
                "program": rebuild["bench"] if rebuild else f"projects/hipblaslt/{BENCH}",
                "options": TIMING,
            },
        }
