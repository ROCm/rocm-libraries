# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Predict the latency change of each edit, without choosing a different solution."""

import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .schema import decode, document, encode, fields, finite, is_hex, require, sha256

# origami-score's stdin and stdout formats, not Kintsugi file formats.
ORIGAMI_INPUT = "optgraph.edits/1"
ORIGAMI_OUTPUT = "optgraph.scores/1"


class Scorer(Protocol):
    def predict(self, plan: dict) -> dict:
        """Return a kintsugi.predictions/1 document for this candidate plan."""
        ...


def add_arguments(parser):
    parser.add_argument(
        "--scorer",
        default=os.environ.get("KINTSUGI_SCORER", "origami-score"),
        help="origami-score executable",
    )
    parser.add_argument("--backend", default="all", help="Origami backend (default: all)")


def scorer(args) -> Scorer:
    directory = args.logic.resolve().parent if hasattr(args, "logic") else Path.cwd()
    return OrigamiScorer(args.scorer, args.backend, _checkout(directory))


def checkout(directory):
    """The checkout that holds ``directory``, or the directory itself outside one.

    Origami reopens the repository-relative YAML, even for an installed launcher.
    """
    for root in (directory, *directory.parents):
        if (root / ".git").exists():
            return root
    return directory


_checkout = checkout  # deprecated alias


def _request(plan):
    return encode(dict(plan, schema=ORIGAMI_INPUT))


@dataclass(frozen=True)
class OrigamiScorer:
    """Translate only at the executable boundary. Origami hashes the bytes it receives."""

    executable: str = "origami-score"
    backend: str = "all"
    repo_root: Path = field(default_factory=lambda: _checkout(Path.cwd()))
    timeout: float | None = None  # seconds; subprocess.TimeoutExpired when exceeded

    def predict(self, plan):
        command = [self.executable, "--backend", self.backend, "--repo-root", str(self.repo_root)]
        limit = {} if self.timeout is None else {"timeout": self.timeout}
        process = subprocess.run(command, input=_request(plan), capture_output=True, **limit)
        if process.returncode:
            detail = process.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"{self.executable} exited with status {process.returncode}: {detail}")

        response = decode(process.stdout)
        fields(response, "schema backends scores provenance")
        require(response["schema"] == ORIGAMI_OUTPUT, "unexpected origami-score response schema")
        result = {
            "schema": "kintsugi.predictions/1",
            "plan_sha256": sha256(encode(plan)),
            "backends": response["backends"],
            "provenance": response["provenance"],
            "predictions": response["scores"],
        }
        mismatch = _validate_response(result, plan)
        if mismatch:
            for row in result["predictions"]:
                if row["status"] == "ok":
                    row.update(
                        status="unsupported",
                        detail=mismatch,
                        base_us=None,
                        edit_us=None,
                        predicted_delta_pct=None,
                    )
        expected = set(result["backends"]) if self.backend == "all" else {self.backend}
        require(
            set(result["provenance"]["requested_backends"]) == expected, "different scorer backend"
        )
        result["backends"] = {
            name: {"kind": metadata["kind"]} for name, metadata in result["backends"].items()
        }
        return result


def _check_source(provenance, plan):
    fields(
        provenance,
        "input_sha256 logic_sha256 tensilelite_git edit_id_scheme hardware requested_backends "
        "origami_source_hash scorer_source_hash",
    )
    require(provenance["input_sha256"] == sha256(_request(plan)), "scorer input hash mismatch")
    for name in ("logic_sha256", "tensilelite_git", "edit_id_scheme"):
        require(provenance[name] == plan["source"][name], f"scorer {name} mismatch")
    for name in ("origami_source_hash", "scorer_source_hash"):
        stamp = provenance[name]
        require(
            isinstance(stamp, str) and stamp.startswith("sha256:") and is_hex(stamp[7:]),
            f"invalid {name}",
        )
    fields(provenance["hardware"], "arch")
    require(provenance["hardware"]["arch"] == plan["arch"], "scorer architecture mismatch")


def _check_prediction(prediction):
    fields(prediction, "edit_id backend status detail base_us edit_us predicted_delta_pct")
    status = prediction["status"]
    require(status in ("ok", "unsupported", "error"), "invalid prediction status")
    require(isinstance(prediction["detail"], str), "invalid prediction detail")
    baseline, edited = prediction["base_us"], prediction["edit_us"]
    delta = prediction["predicted_delta_pct"]
    if status != "ok":
        for value in (baseline, edited, delta):
            require(value is None or finite(value), "invalid prediction value")
        return
    require(finite(baseline) and baseline > 0, "invalid prediction base_us")
    require(finite(edited) and edited > 0, "invalid prediction edit_us")
    expected = 100 * ((edited - baseline) / baseline)
    require(
        finite(delta) and math.isclose(expected, delta, rel_tol=1e-10, abs_tol=1e-10),
        "prediction delta does not match endpoints",
    )


def _check_backends(backends, requested):
    require(isinstance(backends, dict), "invalid prediction backends")
    for metadata in backends.values():
        fields(metadata, "kind")
        require(metadata["kind"] in ("analytical", "simulation"), "invalid backend kind")
    require(
        isinstance(requested, list)
        and requested
        and all(isinstance(name, str) and name and name in backends for name in requested)
        and len(requested) == len(set(requested)),
        "invalid requested backends",
    )


def reported_units(arch, hardware):
    """The CU count HIP reports for the device of a scorer's hardware profile, or None.

    ``N_CU`` is Origami's count, and HIP reports one processor per two CUs where it runs in WGP
    mode. A record of device properties states the reported count. The count of any other
    record is converted with Origami's own ratio (``reported_units`` of TensileLite's
    ``automatic``), which needs Origami's Python package. A profile without a record does not
    state its unit and keeps its count. None for an invalid count and where the conversion
    is not available.
    """
    modeled = hardware.get("N_CU")
    if type(modeled) is not int or modeled <= 0:
        return None
    device = hardware.get("device")
    if not isinstance(device, dict):
        return modeled
    stated = device.get("multiProcessorCount") if device.get("kind") == "properties" else None
    if type(stated) is int and stated > 0:
        return stated
    try:
        from tensilelite.Kintsugi.automatic import reported_units as convert
    except ImportError:
        return None
    return convert(arch, modeled)


def _validate_response(result, plan):
    """Validate the documents and report any mismatch in the device modeled by the scorer."""
    document(result, "predictions", "plan_sha256 provenance backends predictions")
    require(result["plan_sha256"] == sha256(encode(plan)), "predictions belong to another plan")
    _check_source(result["provenance"], plan)
    requested = result["provenance"]["requested_backends"]
    _check_backends(result["backends"], requested)
    edit_ids = {edit["id"] for edit in plan["edits"]}
    require(isinstance(result["predictions"], list), "expected predictions array")
    seen = set()
    for prediction in result["predictions"]:
        _check_prediction(prediction)
        identifier, backend = prediction["edit_id"], prediction["backend"]
        require(
            isinstance(identifier, str) and identifier in edit_ids, "unknown prediction edit ID"
        )
        require(backend in requested, "unexpected prediction backend")
        require((identifier, backend) not in seen, "duplicate backend prediction")
        seen.add((identifier, backend))
    require(len(seen) == len(edit_ids) * len(requested), "incomplete prediction coverage")

    hardware = result["provenance"]["hardware"]
    if hardware.get("supported") is False:
        why = hardware.get("detail")
        return f"The scorer has no hardware model for {plan['arch']}" + (f": {why}" if why else "")
    expected = plan["compute_units"]
    if expected is None:
        return None
    modeled = hardware.get("N_CU")
    reported = reported_units(plan["arch"], hardware)
    if reported == expected:
        return None
    if reported is None and type(modeled) is int and modeled > 0:
        return (
            f"Scorer CU count {modeled} is Origami's and cannot be converted to the count HIP "
            f"reports, so it is not matched with the plan's {expected} compute units (the "
            "conversion needs Origami's Python package with hardware_t.get_simds_per_cu)"
        )
    stated = "" if reported in (None, modeled) else f" ({reported} as HIP reports them)"
    return f"Scorer CU count {modeled!r}{stated} does not match the plan's {expected} compute units"


def validate_predictions(result, plan):
    """Do not accept a saved forecast for a different device, even with matching edit IDs."""
    mismatch = _validate_response(result, plan)
    if mismatch:
        require(all(row["status"] != "ok" for row in result["predictions"]), mismatch)
