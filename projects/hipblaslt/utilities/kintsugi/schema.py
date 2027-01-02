# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Canonical documents shared by planning, scoring and measurement."""

import contextlib
import errno
import hashlib
import json
import math
import os
import re
import secrets
import stat
import sys
from pathlib import Path, PurePosixPath

from tensilelite.Kintsugi import schema as planner
from tensilelite.Kintsugi.parameters import tunable_parameters


class SchemaError(ValueError):
    """A well-formed JSON document doesn't satisfy its versioned contract."""


def require(condition, message):
    if not condition:
        raise SchemaError(message)


def _unique(pairs):
    result = {}
    for name, value in pairs:
        require(name not in result, f"duplicate JSON field {name!r}")
        result[name] = value
    return result


def decode(data):
    """Read UTF-8 JSON without accepting duplicate fields or non-finite numbers."""
    return json.loads(
        data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_float, parse_float=_float
    )


def _float(text):
    value = float(text)
    require(math.isfinite(value), "non-finite number")
    return value


def encode(value):
    """TensileLite's canonical JSON as bytes, including the final newline."""
    return planner.canonical_json(value).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# The permission bits a replaced file passes on, without set-user-ID, set-group-ID or sticky.
_PERMISSIONS = stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO


def _temporary(directory):
    """A new file in ``directory``, open for writing, and its path. ``open`` creates it, so it
    has the mode of any file that the process creates, 0o666 less the umask."""
    for _ in range(100):
        path = directory / f"tmp{secrets.token_hex(4)}"
        try:
            return open(path, "xb"), path
        except FileExistsError:
            continue
    raise FileExistsError(errno.EEXIST, "no unused temporary name", str(directory))


def atomic_write(path, data, *, overwrite):
    """Flush before publishing. Link new files so competing writers cannot overwrite them.

    A file that replaces another one keeps the permission bits of the file it replaces, so a
    logic file patched in place stays readable by every account that could read it. A new
    file, such as an overlay, has the mode that ``open`` gives a new file, 0o666 less the
    umask.
    """
    path = Path(path)
    mode = None
    if overwrite:
        with contextlib.suppress(FileNotFoundError):
            mode = stat.S_IMODE(os.stat(path).st_mode) & _PERMISSIONS
    output, temporary = _temporary(path.parent)
    try:
        with output:
            if mode is not None:  # before any data, which the replaced file's mode protects
                os.chmod(temporary, mode)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    if hasattr(os, "O_DIRECTORY"):
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def fields(obj, names):
    require(isinstance(obj, dict), "expected JSON object")
    for name in names.split():
        require(name in obj, f"missing field {name}")


def document(obj, kind, names):
    schema = f"kintsugi.{kind}/1"
    fields(obj, "schema")
    require(obj["schema"] == schema, f"expected {schema}")
    fields(obj, names)


def is_hex(value, length=64):
    return (
        isinstance(value, str) and len(value) == length and bool(re.fullmatch("[0-9a-f]+", value))
    )


def finite(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def edit_id(edit, source):
    """Identify a logical edit. The full plan hash binds its supporting evidence."""
    fields(source, "edit_id_scheme logic_sha256")
    require(source["edit_id_scheme"] == planner.ROW_SCHEME, "unknown edit ID scheme")
    fields(edit, "exact_index solution_index param from to")
    return planner.edit_id(source["logic_sha256"], edit)


def _validate_source(source):
    fields(
        source,
        "logic_file logic_sha256 tensilelite_git tensilelite_dirty library_type legality_scope "
        "edit_id_scheme",
    )
    require(source["edit_id_scheme"] == planner.ROW_SCHEME, "unknown edit ID scheme")
    require(type(source["tensilelite_dirty"]) is bool, "invalid planner dirty flag")
    for name in ("library_type", "legality_scope"):
        require(isinstance(source[name], str) and source[name], f"invalid {name}")
    path = source["logic_file"]
    require(
        isinstance(path, str)
        and path.endswith((".yaml", ".yml"))
        and not path.startswith("/")
        and not any(char in path for char in ("\\", "\0", ":"))
        and ".." not in PurePosixPath(path).parts,
        "expected a repository-relative logic YAML path",
    )
    require(is_hex(source["logic_sha256"]), "invalid logic_sha256")
    require(is_hex(source["tensilelite_git"], 40), "invalid tensilelite_git")


def _validate_edit(edit, source):
    fields(
        edit,
        "id exact_index solution_index solution_id solution_name kernel_name problem param from to "
        "direction legal reject_reasons derived_changes runtime_expressible code_object_sha256 "
        "active_signature",
    )
    for name in ("exact_index", "solution_index"):
        require(type(edit[name]) is int and 0 <= edit[name] < 2**31, f"invalid {name}")
    for name in ("solution_id", "solution_name", "kernel_name"):
        require(isinstance(edit[name], str) and edit[name], f"invalid {name}")
    require(is_hex(edit["active_signature"]), "invalid active signature")
    digest = edit["code_object_sha256"]
    require(digest is None or is_hex(digest), "invalid code object digest")
    require(edit["id"] == edit_id(edit, source), "edit ID does not match canonical edit")
    shape = edit["problem"]
    fields(shape, "m n k batch")
    for dim in ("m", "n", "k", "batch"):
        require(type(shape[dim]) is int and 0 < shape[dim] < 2**63, f"invalid problem.{dim}")

    name = edit["param"]
    parameters = tunable_parameters()
    require(isinstance(name, str) and name in parameters, "invalid edit parameter")
    before, after = edit["from"], edit["to"]
    require(type(before) is int and type(after) is int and before != after, "invalid edit values")
    direction = parameters[name].direction(before, after)
    require(edit["direction"] == direction, "inconsistent edit direction")
    for flag in ("legal", "runtime_expressible"):
        require(type(edit[flag]) is bool, f"invalid {flag}")
    reasons = edit["reject_reasons"]
    require(
        isinstance(reasons, list) and all(isinstance(reason, str) for reason in reasons),
        "invalid reject_reasons",
    )
    changes = edit["derived_changes"]
    require(
        isinstance(changes, dict)
        and all(isinstance(pair, list) and len(pair) == 2 for pair in changes.values()),
        "invalid derived_changes",
    )


def validate_candidates(plan):
    document(
        plan, "candidates", "arch compute_units problem_type source edits unresolved equivalence"
    )
    require(isinstance(plan["arch"], str) and plan["arch"], "missing architecture")
    require(isinstance(plan["problem_type"], dict), "invalid problem_type")
    units = plan["compute_units"]
    require(units is None or (type(units) is int and units > 0), "invalid compute_units")
    _validate_source(plan["source"])
    for name in ("edits", "unresolved", "equivalence"):
        require(isinstance(plan[name], list), f"expected {name} array")
    seen = set()
    for edit in plan["edits"]:
        _validate_edit(edit, plan["source"])
        require(edit["id"] not in seen, "duplicate edit ID")
        seen.add(edit["id"])
    for row in plan["unresolved"]:
        fields(row, "exact_index reasons")
        require(
            type(row["exact_index"]) is int and row["exact_index"] >= 0, "invalid unresolved row"
        )
        require(isinstance(row["reasons"], dict), "invalid unresolved reasons")
    for group in plan["equivalence"]:
        fields(group, "level members")
        require(
            group["level"] in ("code_object", "active_signature", "dominance"),
            "invalid equivalence level",
        )
        require(isinstance(group["members"], list), "invalid equivalence members")


def validate_environment(environment):
    """Device models and CU counts can differ across workers in the same run."""
    fields(environment, "bench_sha256 hipblaslt_build gcn_arch_name compute_units devices")
    require(is_hex(environment["bench_sha256"]), "invalid benchmark digest")
    for name in ("hipblaslt_build", "gcn_arch_name"):
        require(environment[name] is None or isinstance(environment[name], str), f"invalid {name}")
    units = environment["compute_units"]
    require(units is None or (type(units) is int and units > 0), "invalid device CU count")
    require(isinstance(environment["devices"], list), "invalid device list")
    for device in environment["devices"]:
        fields(device, "id name")
        require(isinstance(device["id"], str) and device["id"], "invalid device ID")
        require(device["name"] is None or isinstance(device["name"], str), "invalid device name")


def report_digest(report):
    """Detect accidental changes to a saved run, including its queue and measurements."""
    return sha256(encode({key: value for key, value in report.items() if key != "report_sha256"}))
