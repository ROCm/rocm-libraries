# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build Origami libraries on the CPU for one GPU architecture, from newly generated kernels."""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import itertools
import json
import multiprocessing
import os
import re
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout  # not the builtin before 3.11
from concurrent.futures import as_completed
from pathlib import Path

from ..jobs import Cancelled
from ..models import request_assumptions
from . import always_on as always_on_module
from . import attest as attest_module
from . import budget as budget_module
from . import coverage
from . import freeze as freeze_module
from . import guard as guard_module
from . import helpers as helpers_module
from . import mx as mx_module
from . import provenance as provenance_module
from . import shares as shares_module
from . import stages as stages_module
from . import support as support_module

# A record with an earlier schema id is read through ``names``.
SCHEMA = "kintsugi.zero-shot-job/4"
# The state of a finished job, from its verdict. A job whose checks failed ran to its end.
VERDICT_STATES = {
    "checks_passed": "succeeded",
    "checks_failed": "checks_failed",
    "failed": "failed",
}
# Why a recorded floor is not verified (``floor_failures``) where no reason of its
# selection check says so, one for each condition of that proof a record can fail in silence.
UNVOUCHED_FLOOR = (
    "size domain: no selection check with a result is recorded with the floor: nothing vouches "
    "for the sizes it leaves out"
)
UNLISTED_REASONS = (
    "size domain: the selection check does not carry its reasons (reasons, a list): nothing "
    "says that it found no failure of the floor"
)
UNCHECKED_BREACHES = (
    "size domain: the selection check does not carry the result of the floor's breach check "
    "(floor_breaches, a list): nothing says that no kernel was derived below the floor"
)
UNCHECKED_PUBLISHED = (
    "size domain: the selection check does not carry the result of the floor's published-type "
    "check (floor_published, null or an object): nothing says that the floor is the "
    "published type's"
)
PUBLISHED_ELSEWHERE = (
    "size domain: the selection check names a published problem type (floor_published): the "
    "library is published as another type than the floor was asked of, and the sizes left "
    "out are not established for it"
)
UNLIKE_FLOORS = (
    "size domain: the floor the sizes were sampled with is not the floor of the selection check's "
    "domain: the selection check does not vouch for what the samples left out"
)
UNASKED_FLOOR = (
    "size domain: the floor does not record the problem type it was asked of "
    "(evidence.asked_type): what it leaves out is not verified for the published type"
)
UNREADABLE_FLOOR = "size domain: the selection check cannot be read ({})"
SEARCH_OPTIONS = ("seed", "generations", "offspring")
# What the command line says of each result of the freeze verification (``checked_verdict``).
FREEZE_CHECKS = {
    "verified": "freeze verified",
    "failed": "freeze verification failed",
    "skipped": "not frozen",
}
# A value of ``helpers`` that stands for helper processes the budget lends each running
# library instead of a count. They compute on the CPU slots no library holds itself.
SPARE = "spare"
# The most helper processes a library is lent, twenty-four with its own. A generation
# derives 48 candidates at once (``synthesize``'s offspring), two for each of them. A helper
# holds a CPU only while it computes, so what one library's helpers leave idle another's use.
SPARE_MOST = 23


def slug(label):
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def search_constants():
    """The limits and search settings every library uses; no request can change them."""
    import inspect

    from . import synth

    parameters = inspect.signature(synth.synthesize).parameters
    return {
        "limits": dict(synth.DEFAULT_LIMITS),
        **{name: parameters[name].default for name in SEARCH_OPTIONS},
    }


def search_configuration(options=None):
    """The one search configuration of a job, the constants with the ``options`` a Python
    caller overrides (seed, generations, offspring). The limits are fixed, and ``limits`` or
    any other option raises ValueError, so the record never differs from what the workers ran."""
    configuration = search_constants()
    for name, value in (options or {}).items():
        if name not in SEARCH_OPTIONS:
            raise ValueError(
                f"option {name!r} cannot be set: a zero-shot job takes {', '.join(SEARCH_OPTIONS)}; "
                "the limits are fixed"
            )
        if type(value) is not int or value < 0:
            raise ValueError(f"option {name} must be a non-negative integer")
        configuration[name] = value
    return configuration


def served_types(arch, progress=None, workers=1):
    """Split ``coverage.matrix`` rows into types with a supported layout and types with none."""
    rows = coverage.matrix(arch, progress, workers)
    return [r for r in rows if r["served"]], [r for r in rows if not r["served"]]


def _guard(out_dir, deny, audit_path, stage=None, also=()):
    """A job process's guard. Earlier jobs beside this one are denied, the job itself and the
    package's own pattern digest (even when the package is a sibling) are not. A process
    that builds a share of the job (``stage``, the directory it writes) is denied the job
    as well, and with the directories beside it every other share. ``also`` lists directories
    beside the job that are this process's to read (its shares, for the merge)."""
    siblings = [
        path
        for path in guard_module.existing_children(Path(out_dir).parent, keep=[out_dir, *also])
        if Path(path).is_dir()
    ]
    table = always_on_module.SHIPPED_FILE
    return guard_module.LibraryFree(
        denied_roots=[*deny, *siblings, *([out_dir] if stage else [])],
        allowed_roots=[stage or out_dir, *also, table, os.path.realpath(table)],
        log_path=audit_path,
    )


_CANCELLED = None  # in a library worker, the event its job sets when it is cancelled
_MADE = set()  # the job directory a command of this process made, while its build runs
_UNLED = None  # in a library worker, why it leads no reported process group, if it should


def _start_worker(cancelled, initializer=None, initargs=(), started=None):
    """Initializer of a library worker process. It keeps the job's cancellation event, then
    runs ``initializer``, if any.

    With ``started`` (a worker of ``library_pool``) the process first leads a process group
    of its own, which its helpers and tools join, and reports it with ``started(group)``,
    because what a worker that dies leaves behind is watched through that group
    (``_Library``). If it can do neither, the failure is kept for ``_worker``, which raises it
    before anything of the library runs. It is not raised here, because a worker that ended
    before it took its call could leave that call unread in the executor's pipe.
    """
    global _CANCELLED, _UNLED
    _UNLED = None
    if started is not None and multiprocessing.parent_process() is not None:
        try:
            os.setpgid(0, 0)
            started(os.getpid())
        except Exception as error:  # no process groups here, not allowed, not reported
            _UNLED = error
    _CANCELLED = cancelled
    if initializer is not None:
        initializer(*initargs)


def _unreported(group):
    """What a worker reports its group with when its parent has no file for the report."""
    raise OSError("no file to report a library worker's process group in")


@contextlib.contextmanager
def _relay(cancelled, stop, period=0.5):
    """Set the workers' event ``stop`` when the block raises or when ``cancelled()``, read
    every ``period`` seconds, turns true; then raise ``Cancelled`` if the block did not."""
    done = threading.Event()

    def watch():
        while not done.wait(period):
            if cancelled():
                stop.set()
                return

    watcher = threading.Thread(target=watch, name="kintsugi-cancel", daemon=True)
    if cancelled is not None:
        watcher.start()
    try:
        yield
    except BaseException:
        stop.set()
        raise
    finally:
        done.set()
        if watcher.is_alive():
            watcher.join()
    if stop.is_set():
        raise Cancelled("the job was cancelled")


def _stopped():
    return _CANCELLED is not None and _CANCELLED.is_set()


def _renamed(value, old, new):
    """``value`` with every path under the directory ``old`` named under ``new`` instead."""
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, dict):
        return {key: _renamed(item, old, new) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_renamed(item, old, new) for item in value)
    return value


def _worker(arch, label, layout, out_dir, deny, options):
    """Synthesize one library in this process under its own guard; return its record.

    ``options["helpers"]`` is the number of helper processes that derive candidates and score
    beside this one (``helpers.HelperPool``); they run under this guard's rules and their audits and
    exits count in the library's ``file_read_audit``. With ``SPARE`` the pool starts without
    a helper and starts, for work, as many as the budget lends this process (``budget.lent``),
    each computing on a spare CPU slot it takes itself (``budget.spare_slots``); a library
    that started none has the record and the audit of one without helpers. ``options["stage"]``
    (a library of a share, ``shares.Share``) is the directory every file is written under
    instead of ``out_dir``, with the names it has in the job; the record and ``written`` name
    the job's paths either way.
    """
    if _UNLED is not None:  # no helper and no tool of a worker that cannot be watched
        raise RuntimeError(
            f"the library's worker leads no process group: {type(_UNLED).__name__}: {_UNLED}"
        )
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    from . import axes, synth

    if _stopped():
        return {"type": label, "layout": layout, "outcome": "failed", "error": "cancelled"}
    options = dict(options)
    form = options.pop("form", None)
    if form:
        # Resolved by the parent, because this process has neither the probe rows nor the owners.
        axes.adopt(label, layout, axes.Form(**form))
    stage = options.pop("stage", None)
    root = Path(stage or out_dir)
    directory = root / slug(label)
    directory.mkdir(parents=True, exist_ok=True)
    tag = _tag(layout, options.get("mx"))
    audit_path = root / "audit" / f"{slug(label)}_{tag}.json"
    log = []
    started = time.time()
    stages = stages_module.Stages()
    guard = _guard(out_dir, deny, audit_path, stage)
    options = dict(options)
    count, pool = options.pop("helpers", 0), None
    if count == SPARE:
        pool = helpers_module.HelperPool(
            SPARE_MOST,
            guard=guard,
            cancelled=_stopped,
            allowed=budget_module.lent,
            slots=budget_module.spare_slots(),
        )
    elif count:
        pool = helpers_module.HelperPool(count, guard=guard, cancelled=_stopped)
    if pool is not None:
        options["helpers"] = pool

    def progress(message):
        if _stopped():
            raise Cancelled("the job was cancelled")
        log.append(f"{time.time() - started:8.1f}s {message}")

    # The pool is closed, and its helpers joined, however the guarded work ends.
    with pool or contextlib.nullcontext(), guard:
        try:
            record = synth.synthesize(
                arch,
                label,
                layout,
                directory,
                progress=progress,
                **options,
            )
        except (Exception, SystemExit) as error:  # one failed type must not stop the others
            text = f"{type(error).__name__}: {error}"
            if stage:  # before the cut, so the text is the one a build without a stage keeps
                text = text.replace(str(root), str(out_dir))
            record = {
                "type": label,
                "layout": layout,
                "outcome": "failed",
                "error": text[:2000],
                **getattr(error, "partial_record", {}),
            }
    stages.close()
    record.setdefault("timing", stages.record())  # of a library that failed without one
    record["file_read_audit"] = {
        "file": str(audit_path),
        "violations": len(guard.violations),
        "distinct_paths": len(guard.accessed),
        "clean": not guard.violations,
        "pid": os.getpid(),
    }
    if pool is not None:
        report = pool.close()
        if count != SPARE or report["expected"]:  # none tried, so the audit of a library alone
            helpers_module.fold(record["file_read_audit"], report)
    record["log"] = log
    if options.get("mx"):
        record.setdefault("mx", {"case": options["mx"]["case"]})
        record["mx_library"] = not options["mx"]["base"]
    record_path = directory / f"record_{tag}.json"
    if stage:
        record = _renamed(record, str(root), str(out_dir))
    data = (json.dumps(record, indent=1, default=str) + "\n").encode()
    if stage:  # a share's directory is its own, so never in place of anything or through a link
        shares_module.create(record_path, data)
    else:
        record_path.write_bytes(data)
    # For the parent only, not in the file. The sha256 of each file as this process wrote it.
    files = {record_path: hashlib.sha256(data).hexdigest(), audit_path: guard.log_sha256}
    if record.get("logic_file"):
        files[Path(record["logic_file"])] = (record.get("loader_check") or {}).get("sha256")
    for helper in record["file_read_audit"].get("helpers") or []:
        if helper.get("audit"):  # each helper sends the sha256 of the audit it wrote
            files[Path(helper["audit"]["file"])] = helper["audit"].get("sha256")
    record["written"] = {
        path.relative_to(root if path.is_relative_to(root) else out_dir).as_posix(): sha256
        for path, sha256 in files.items()
    }
    return record


def _tag(layout, plan):
    """The file tag of a worker's record and audit, from its layout and its MX plan if any."""
    return mx_module.tag(layout, None if not plan or plan.get("base") else plan["case"])


def _narrow_plan(arch, label, layout):
    """The MX plan that the base library of ``label``, a type with a 4- or 6-bit input, is
    built from in ``layout``, which is what ``mx.plan`` makes of the staged verdict of its
    plain case.

    The type's matrix row calls the pair served on that verdict (``mx.base_probe``), as the
    process that probed the types found it. This process asks for it once, which probes the
    pair unless it holds its stages. CoverageError unless the verdict is served here too (a
    probe that failed is not), because the library is not built by other rules than those its
    pair was found served under."""
    case = mx_module.plain_case(label, layout)
    found = mx_module.verdict(arch, case)
    kernel = found["stages"]["generation"].get("kernel")
    if found["status"] == "served" and kernel:
        # ``mx.plan`` of this verdict. Asked again, ``mx`` may answer with the verdict another
        # build of this process kept meanwhile.
        return mx_module._plan(case, kernel)
    stage = found["stage"]
    why = found["stages"][stage]["reason"] if stage else found["reason"]
    if found["status"] == "served":
        why = "its generation stage holds no kernel"
    raise coverage.CoverageError(
        f"{label} {layout} was found served, but the MX plan its base library is built from "
        f"cannot be made in this process: {found['case']} is {found['status']}"
        + (f" at the {stage} stage" if stage else "")
        + (f" ({str(why)[:300]})" if why else "")
    )


def _recorded_floors(record):
    """``{"sampled": floor, "certified": floor}``, the floor recorded with the sizes a search
    sampled and the one of its selection check's domain, each named only where it is there."""
    certificate = record.get("selection_check")
    holders = {
        "sampled": record.get("sizes"),
        "certified": certificate.get("domain") if isinstance(certificate, dict) else None,
    }
    return {
        name: holder["floor"]  # shapes.FLOOR
        for name, holder in holders.items()
        if isinstance(holder, dict) and "floor" in holder
    }


def _names_its_type(floor):
    """Whether a recorded floor says which problem type it was asked of, by its resolved
    fields, a mapping that is not empty (``evidence.asked_type``)."""
    evidence = floor.get("evidence") if isinstance(floor, dict) else None
    asked = evidence.get("asked_type") if isinstance(evidence, dict) else None
    return isinstance(asked, dict) and bool(asked)


def floor_failures(record):
    """Why the floor of a record's size domain is not verified, as reasons that start with
    ``size domain:``; empty when it is, and for a record with neither a floor nor a failure.

    The one verdict of every reader of a recorded floor. The readers are the job's row
    (``_summary``, which states it as ``floor_verified``) and through it the gate and
    ``coverage.no_kernel``, the challenge, and the evaluation's disclosure. It is a proof, not
    a search for failures. A recorded floor is verified only when every condition below holds,
    by type and by value. Anything else is a reason here, a record that cannot be read for
    them included.

    1. The selection check is an object and states its result (``passes``, a boolean).
    2. It carries its ``reasons``, a list, and none is one of the size domain.
    3. It carries the result of each check of the floor as the synthesis records it, and
       both are clean. ``floor_breaches`` is a list and empty (no kernel derived below the
       floor), and ``floor_published`` is null (the library is published as the type the floor
       was asked of; an object there names another type, whatever else it holds).
    4. Its domain holds the floor, and a record with its sampled sizes holds the same floor
       with them, the same by their JSON (the predicates read ``true``, which ``==`` takes a 1
       for).
    5. Each recorded floor names the problem type it was asked of (``evidence.asked_type``,
       a mapping that is not empty).

    Tamper-evidence of a record is the freeze's and the attestation's (their digests), not
    this function's. It fails closed on what is missing, mistyped or unlike between the two
    copies of a floor, and does not look for a record edited alike in both.
    """
    try:
        return _floor_failures(record)
    except Exception as error:  # noqa: BLE001 - whatever is wrong with it, it verifies nothing
        return [UNREADABLE_FLOOR.format(type(error).__name__)]


def _floor_failures(record):
    certificate = record.get("selection_check")
    held = certificate if isinstance(certificate, dict) else {}
    reasons = held.get("reasons")
    failures = [
        why
        for why in (reasons if isinstance(reasons, list) else ())
        if why.startswith("size domain:")
    ]

    def fails(why):
        if why not in failures:
            failures.append(why)

    # What the two checks recorded is a failure by itself, whatever the reasons say of it.
    breaches, published = held.get("floor_breaches"), held.get("floor_published")
    for breach in breaches if isinstance(breaches, list) else ():
        fails(f"size domain: {breach}")
    if isinstance(published, dict):
        drift = published.get("drift")
        fails(f"size domain: {drift}" if isinstance(drift, str) and drift else PUBLISHED_ELSEWHERE)
    floors = _recorded_floors(record)
    if not floors:
        return failures  # no floor on record, so nothing is claimed of sizes without a kernel
    if type(held.get("passes")) is not bool:
        return [*failures, UNVOUCHED_FLOOR]
    if not isinstance(reasons, list):
        failures.append(UNLISTED_REASONS)
    if not isinstance(breaches, list):
        failures.append(UNCHECKED_BREACHES)
    if "floor_published" not in held or not (published is None or isinstance(published, dict)):
        failures.append(UNCHECKED_PUBLISHED)
    # A selection check vouches for the floor its domain holds. The sizes of the record, where
    # it has them, were sampled with that floor, or the check says nothing of them.
    texts = {json.dumps(floor, sort_keys=True, default=str) for floor in floors.values()}
    sampled = "sampled" in floors or "sizes" not in record
    if "certified" not in floors or not sampled or len(texts) > 1:
        failures.append(UNLIKE_FLOORS)
    if not all(map(_names_its_type, floors.values())):
        failures.append(UNASKED_FLOOR)
    return failures


def _left_out(floors):
    """What the recorded floors say the domain leaves out (``no_kernel``), which is the list of
    the selection check's floor, or that of the sampled sizes' where the selection check's
    states none. It is never dropped while a recorded floor states it."""
    for name in ("certified", "sampled"):
        floor = floors.get(name)
        if isinstance(floor, dict) and floor.get("no_kernel") is not None:
            return floor["no_kernel"]
    return None


def _summary(record):
    certificate = record.get("selection_check")
    certificate = certificate if isinstance(certificate, dict) else {}
    settings = record.get("required_settings") or {}
    post = settings.get("attachment") or {}
    refusals = record.get("refusals") or {}  # set only when every seed was refused
    space = record.get("search_space") or {}
    floors = _recorded_floors(record)
    failed = floor_failures(record)
    return {
        "type": record.get("type"),
        "layout": record.get("layout"),
        # The MX case of the library; None for a base (unscaled, column-order) one.
        "mx": (record.get("mx") or {}).get("case") if record.get("mx_library") else None,
        "outcome": record.get("outcome"),
        "kernels": record.get("kernel_count", 0),
        "kernel_family": (record.get("kernel_family") or {}).get("family"),
        # the searched parameters and, per feature parameter, the values of the selected kernels
        "search_space": {
            "searched": sorted(
                k for k, g in (space.get("parameters") or {}).items() if g["searched"]
            ),
            "selected": (space.get("usage") or {}).get("selected"),
        },
        "ranked_by_origami": (
            (record.get("kernel_family") or {}).get("family") == "mi"
            if record.get("kernel_family")
            else None
        ),
        # A floor that is not verified fails the selection check here, whatever it says itself.
        "selection_check_passed": False if failed else certificate.get("passes"),
        "unseen_worst_loss": certificate.get("unseen_worst_loss"),
        "unseen_p95_loss": certificate.get("unseen_p95_loss"),
        "worst_case_loss": certificate.get("worst_case_loss"),
        "sizes_above_limit": certificate.get("sizes_above_limit"),
        # the sizes the hipBLASLt API accepts and no kernel of the library serves, by rule,
        # as the floor itself records them
        "no_kernel": _left_out(floors),
        # For a record with a floor, or with a failure of one, whether ``floor_failures``
        # proves the floor. Only true says that the sizes above have no kernel; a reader
        # takes a row that does not say it for one whose floor is not verified.
        **({"floor_verified": not failed} if floors or failed else {}),
        # Only with a floor that is not verified, why the sizes above may have a kernel.
        **({"floor_failures": failed} if failed else {}),
        "logic_file": record.get("logic_file"),
        # what TensileLite's library loader said of the written logic file
        "loader_check": (record.get("loader_check") or {}).get("status"),
        "file_read_audit_clean": (record.get("file_read_audit") or {}).get("clean"),
        # what the worker ran with, for the check against the job's recorded configuration
        "search": dict(record.get("search") or {}, limits=record.get("limits")),
        "elapsed_s": record.get("elapsed_s"),
        "error": record.get("error")
        or (record.get("reason") if record.get("outcome") == "failed" else None),
        "refusal": next(iter(sorted(refusals.items(), key=lambda item: -item[1])), None),
        "required_settings": {
            "kernel_parameters_verified": settings.get("kernel_parameters_verified"),
            "attached": post.get("attached"),
            "refused": post.get("refused"),
            "fields": post.get("fields"),
        },
    }


def verdict(result):
    """``{status, reasons}`` of a job, recomputed from its rows and checks; a recorded verdict
    is never read. The status is ``checks_passed`` when every library was built and every
    build check passed, ``checks_failed`` when logic files were written and a check did not
    pass (``reasons`` names each one), and ``failed`` when no logic file was written or the
    freeze was refused. ``result`` has today's names. A record read from disk goes through
    ``names.current`` first, and one that did not passes none of the checks.

    This is the verdict the freeze seals. A finished job is published with ``final_verdict``.
    """
    rows = (result.get("libraries") or []) + (result.get("mx_libraries") or [])
    freeze = result.get("freeze")
    if freeze is not None and freeze.get("status") != "frozen":
        return {"status": "failed", "reasons": [f"freeze: {freeze.get('reason', 'refused')}"]}
    if not any(row.get("logic_file") for row in rows):
        return {"status": "failed", "reasons": ["no logic file was written"]}
    reasons = []
    if result.get("outcome") != "built":
        reasons.append(f"job outcome: {result.get('outcome') or 'not recorded'}")
    gate = result.get("coverage") or {}
    if gate.get("passes") is not True:
        reasons += [
            f"problem-type coverage: {why}" for why in gate.get("reasons") or ["check not passed"]
        ]
    audit = result.get("file_read_audit") or {}
    if audit.get("all_clean") is not True:
        reasons.append("file-read audit: missing or failed for the build of a library")
    session = audit.get("session") or {}
    if session.get("status") != "guarded":
        reasons.append(
            f"file-read audit: the session has none ({session.get('status') or 'not recorded'})"
        )
    elif type(session.get("violations")) is not int:
        reasons.append("file-read audit: the session's audit records no violation count")
    elif session["violations"]:
        reasons.append(
            f"file-read audit: the session's audit recorded {session['violations']} violations"
        )
    search = (result.get("provenance") or {}).get("search") or {}
    limits = (result.get("provenance") or {}).get("limits") or {}
    expected = dict(search, limits={k: v for k, v in limits.items() if k != "overridable"})
    for row in rows:
        name = row.get("mx") or f"{row.get('type')} {row.get('layout')}"
        if row.get("outcome") != "built":
            reasons.append(f"library {name}: {row.get('outcome')}")
        if row.get("selection_check_passed") is not True:
            reasons.append(f"selection check {name}: not passed")
        if row.get("loader_check") != "accepted":
            reasons.append(f"loader check {name}: {row.get('loader_check') or 'not run'}")
        if row.get("logic_file") and row.get("search") != expected:
            reasons.append(f"search settings {name}: not the ones the job records")
    for part in (result.get("shards") or {}).get("parts") or []:
        # The libraries of a merged job were built by its shares, each a build of its own
        # under a session guard, so every one must state its audit, without a violation.
        audit = part.get("session") or {}
        if type(audit.get("violations")) is not int or not audit.get("sha256"):
            reasons.append(f"file-read audit: share {part.get('share')} states no session audit")
        elif audit["violations"]:
            reasons.append(
                f"file-read audit: the session audit of share {part.get('share')} recorded "
                f"{audit['violations']} violations"
            )
    unmet = (result.get("required_settings") or {}).get("unmet") or []
    if unmet:
        reasons.append(f"required settings: {len(unmet)} libraries do not meet them")
    reasons += provenance_module.missing(result.get("provenance"))
    return {"status": "checks_failed" if reasons else "checks_passed", "reasons": reasons}


def printed(status):
    """A verdict's status as a line shows it, ``CHECKS PASSED``, ``CHECKS FAILED`` or ``FAILED``."""
    return str(status).upper().replace("_", " ")


def final_verdict(result):
    """The verdict a finished job is published with. It is ``verdict``, and for a job that
    wrote a file it needs a freeze that verifies with the digest the build issued (else
    ``failed``)."""
    return checked_verdict(result)[0]


def checked_verdict(result):
    """``(final_verdict, check)``. ``check`` says what the freeze verification did, which is
    ``verified`` (it verified under the digest the build issued), ``failed`` (it ran and did
    not), or ``skipped`` (there was no freeze to verify, because no file was written or the
    freeze was refused)."""
    found = verdict(result)
    if found["status"] == "failed":
        return found, "skipped"
    issued = result.get("freeze") or {}
    if issued.get("status") != "frozen" or not result.get("out_dir"):
        return {"status": "failed", "reasons": ["freeze: the job was not frozen"]}, "skipped"
    check = freeze_module.verify(result["out_dir"])
    if check["status"] != "verified":
        reasons = [f"freeze: {check.get('detail') or check['status']}"]
        return {"status": "failed", "reasons": reasons}, "failed"
    if check["digest"] != issued.get("digest"):
        return {
            "status": "failed",
            "reasons": ["freeze: its digest is not the one this build issued"],
        }, "failed"
    return found, "verified"


def publish(result, stages=None, stage="verify"):
    """Set and return the verdict a finished job is published with (``final_verdict``).

    With ``stages``, the recorder of the job, the check is timed as ``stage`` and ``timing``
    becomes the record up to this verdict. ``to_verdict_s`` is the time from the recorder's
    start to it, ``freeze_check`` what the freeze verification did (``checked_verdict``), and
    ``discovery`` what producing the matrix and the variants cost (``stages.produced``).
    """
    if stages is None:
        result["verdict"] = final_verdict(result)
        return result["verdict"]
    stages.lap(stage)
    result["verdict"], check = checked_verdict(result)
    stages.note(freeze_check=check)
    stages.close()
    result["timing"] = dict(
        _timing(stages, result.get("arch")), to_verdict_s=stages.elapsed(), freeze_check=check
    )
    return result["verdict"]


def _timing(stages, arch):
    return dict(stages.record(), discovery=stages_module.produced(arch, stages))


def _withdraw_unreported(out_dir, quarantine, records):
    """Move to ``quarantine`` every logic file in the job that no worker record names. A
    worker that died after publishing left the file without a record or an audit."""
    reported = {
        Path(record["logic_file"]).resolve() for record in records if record.get("logic_file")
    }
    for path in sorted(out_dir.rglob("*")):
        relative = path.relative_to(out_dir)
        if relative.parts[0] in freeze_module.UNFROZEN or path.suffix not in freeze_module.LOGIC:
            continue
        if path.is_file() and path.resolve() not in reported:
            path.rename(quarantine / "__".join(relative.parts))


def _expected_cost(served):
    """The order key that starts the libraries expected to take longest first. Those are the
    ones of matrix-instruction kernels, which a (type, layout) the scorer models gets."""
    modelled = {
        (row["type"], layout): bool(found.get("ranked_by_origami"))
        for row in served
        for layout, found in row["layouts"].items()
    }
    return lambda task: modelled.get(tuple(task[:2]), False)


def helper_slots(helpers):
    """The slots a library with ``helpers`` asks for, which are its own and one for each helper
    of a count, or one in ``SPARE`` mode. ValueError for anything else."""
    if helpers == SPARE:
        return 1
    if type(helpers) is not int or helpers < 0:
        raise ValueError(f"helpers must be a non-negative integer or {SPARE!r}")
    return helpers + 1


GROUP_WAIT_S = 10.0  # how long closing a library waits for what its worker left to be gone
WORKER_END_S = 5.0  # how long a worker its executor left behind is given to end, twice


def _occupied(group):
    """Whether process group ``group``, whose leader has exited and been waited for, is not
    known to be empty. It is empty if the kernel says that no such group exists, or if each
    of its processes has exited and waits for a parent that never reaps it
    (``budget.group_ended``). A query that is refused or fails otherwise confirms nothing. A
    process of the group may run, hidden or stopped by someone else, or the number may have
    become another group's. Nothing is signalled."""
    try:
        os.killpg(group, 0)  # asks only whether one is
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return not budget_module.group_ended(group)


class _Spawned:
    """A spawn context that keeps the processes made with it. They are the handles with which
    the owner of an executor ends the workers a failed close or submit leaves behind."""

    def __init__(self, context):
        self._context, self.processes = context, []

    def __getattr__(self, name):
        return getattr(self._context, name)

    def Process(self, *arguments, **options):
        process = self._context.Process(*arguments, **options)
        self.processes.append(process)
        return process


class _Library:
    """The executor of one library's worker, which reports the process group it leads as it
    starts (``_start_worker``; ``group()`` reads the report, 0 before there is one).

    The library's slots are free when its worker has exited and nothing is left in the
    worker's group. The executor's close confirms the exit; if the close fails, or a submit
    failed after the worker was spawned, the worker is ended and waited for through its own
    handle (``workers``). Nothing is in the group of a worker that returned; the helpers of
    one that died end with it (``helpers._end_with_owner``), and a tool one of them ran
    ends by itself. ``left`` tells the budget what still is, and the slots stay charged
    until it is gone. Nothing in the group is signalled, because its number may be another's
    by then. A worker that leads no group runs nothing of its library (``_worker`` raises).
    """

    def __init__(self, pool, group=None, workers=None):
        # ``workers`` is the list its spawn context fills as the executor starts processes.
        self._pool, self._group = pool, group
        self._workers = [] if workers is None else workers

    def __enter__(self):
        self._pool.__enter__()
        return self

    def submit(self, function, *arguments):
        return self._pool.submit(function, *arguments)

    def __exit__(self, *details):
        return self._pool.__exit__(*details)

    def left(self):
        """Called once the executor has closed, or failed to. It ends the workers it left
        behind (RuntimeError if one does not end, as nothing then confirms its exit). It
        returns None if the group each worker led is empty, waiting ``GROUP_WAIT_S`` for it,
        else a function that says whether it is empty. The group is the worker's own number,
        known from its handle, so a report that cannot be read hides nothing."""
        for process in self._workers:
            if _alive(process):
                process.terminate()
        groups = set()
        for process in self._workers:
            if _alive(process):
                process.join(WORKER_END_S)
            if _alive(process):
                process.kill()
                process.join(WORKER_END_S)
            if _alive(process):
                raise RuntimeError(f"a library worker (pid {process.pid}) did not end")
            if process.pid:  # the group it led, if it got that far, for which no report is needed
                groups.add(process.pid)
            budget_module.let_go(process)
        del self._workers[:]  # the handles are let go, and closed where that is safe
        with contextlib.suppress(OSError, ValueError):
            if self._group is not None and self._group() > 0:
                groups.add(self._group())
        if not groups or not hasattr(os, "killpg"):
            return None
        deadline = time.monotonic() + GROUP_WAIT_S
        while any(map(_occupied, groups)):
            if time.monotonic() >= deadline:
                return lambda: not any(map(_occupied, groups))
            time.sleep(0.05)
        return None


def _alive(process):
    """Whether the worker ``process`` of this process runs; one never started does not.

    Any thread that starts a process waits for every child that has ended. From then until
    that thread records the exit, the handle of a worker it waited for says that the worker
    runs, and a wait on the handle returns at once with nothing. So a worker its handle
    calls running has ended as well if the kernel says so (``budget.ended``).
    """
    try:
        if not process.is_alive():
            return False
    except ValueError:  # closed, so it had ended
        return False
    return not budget_module.ended(process.pid)


@contextlib.contextmanager
def library_pool(budget, limit=None, cancelled=None, helpers=0):
    """Run libraries on ``budget``, each in a worker process of its own.

    Yields ``submit(arch, label, layout, out_dir, deny, options)``, which returns a future of
    the library's record (``_worker``). A library starts when its slots are free; ``limit`` is
    the most slots the block holds, helpers included (the budget's with None or 0; below the
    budget's CPUs it bounds the lent helper processes too, ``budget``). ``helpers`` is the
    helper processes of each library, whatever ``options`` say, as a count or ``SPARE`` (a
    worker without helpers is given no such option).

    A count starts that many with the library, which asks for a slot for each and its own
    (``helper_slots``). The request is cut to what the budget and ``limit`` can ever grant,
    so a count they cannot hold still runs, alone and on more CPUs than it holds slots. A
    ``SPARE`` library starts on one slot, and once ``submit.lend()`` has said that nothing
    more is to be submitted the budget lends the running ones helper processes,
    ``SPARE_MOST`` each at most. A helper computes on a slot no library holds itself, which
    it takes for as long as it has work, so the processes that compute do not outnumber the
    slots (``budget``, with what is excepted). A helper process stays until its library
    ends, so call ``submit.lend(False)`` before submitting again.

    Leaving the block waits for the running libraries, and raises ``jobs.Cancelled`` once
    ``cancelled()``, read twice a second, has turned true. The thread that reads it sets the
    workers' event and nothing else; ``submit.stopped()`` says whether it has seen the
    cancellation (a flag of this process, so reading it takes no lock, unlike the workers'
    event, in whose lock an interrupt could leave the caller). The libraries still queued when
    the block is left are cancelled by the thread that leaves it. Their callbacks run on that
    thread and must not block on what it holds or on another library of the pool. So a caller
    that waits for its futures inside the block leaves it once ``submit.stopped()``
    (``_completed`` waits that way, for ``build_all``). Until then a queued library stays
    queued, also after a cancellation. A library's slots are free once its worker has exited
    and nothing is left of what it started; until then they stay charged to the budget, which
    does not hold up the block (``_Library``).
    """
    slots = helper_slots(helpers)
    most = SPARE_MOST if helpers == SPARE else 0
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    groups, cell = budget_module.cells(), itertools.count()  # the workers' start-up reports

    def executor(lent=None):
        mine, spawned = next(cell), _Spawned(context)
        # A worker that cannot report its group fails at start.
        started = _unreported if groups is None else functools.partial(groups.write, mine)
        group = None if groups is None else functools.partial(groups.read, mine)
        initargs = budget.pool_options(lent)["initargs"]
        start = (stop, budget_module.start_worker, initargs, started)
        return _Library(
            ProcessPoolExecutor(
                max_workers=1, mp_context=spawned, initializer=_start_worker, initargs=start
            ),
            group,
            spawned.processes,
        )

    def submit(arch, label, layout, out_dir, deny, options):
        # What a worker is given; the job's recorded options hold the search settings only.
        # The helpers are the pool's to decide, so a count among the options is not passed on.
        mine = {name: value for name, value in options.items() if name != "helpers"}
        if helpers:
            mine["helpers"] = helpers
        arguments = (arch, label, layout, str(out_dir), list(deny), mine)
        return pool.submit(_worker, *arguments, slots=slots, most=most)

    halted = threading.Event()

    def seen():  # what the watching thread reads, so the caller's flag goes up with the workers'
        if cancelled():
            halted.set()
            return True
        return False

    with budget.gate(executor, limit) as pool, _relay(cancelled and seen, stop):
        submit.lend, submit.stopped = pool.lend, halted.is_set
        yield submit


def _completed(futures, stopped, period=0.5):
    """``futures`` as they complete, until ``stopped()`` is true. It is read after each
    future and after ``period`` seconds without one. What has completed by then is still
    given, and the rest is not waited for. So a build that is cancelled leaves its pool's
    block, which cancels the libraries still queued, instead of waiting for libraries that
    slots which may not come back keep in the line.

    The futures come from ``as_completed``, which is told of a future's end before the
    future's callbacks run, asked again after each ``period``. The order is the order they
    complete in while it waits, and no particular order for those that completed between two
    of its waits, as with those that completed before a single ``as_completed`` began. A
    future its caller cancelled while it waited for a slot is given after the next wait. It
    is done, though whoever waits for it is told only when its turn for a slot comes."""
    pending = set(futures)
    while pending and not stopped():
        try:
            with contextlib.closing(as_completed(pending, timeout=period)) as completed:
                for future in completed:
                    pending.discard(future)
                    yield future
                    if stopped():
                        break
        except FutureTimeout:  # none completed in time, so look again
            pass
        for future in [found for found in pending if found.cancelled()]:
            pending.discard(future)
            yield future
    yield from [future for future in pending if future.done()]


def build_all(
    arch,
    out_dir,
    *,
    deny=(),
    workers=None,
    helpers=0,
    cancelled=None,
    progress=print,
    budget=None,
    options=None,
    types=None,
    always_on=None,
    session=None,
    probe=None,
    stages=None,
    attestation=None,
    request=None,
    variants=None,
    mx_cases=None,
    discovery_workers=1,
    shares=None,
):
    """Synthesize every served (type, layout) of ``arch`` into ``out_dir``; return the job record.

    A library starts when ``budget`` (a ``budget.Budget``, shared by the builds of one process;
    made from ``workers`` if omitted) has a free CPU slot, the longest first, in a worker
    process of its own. ``workers`` is the most slots this build holds at once, for its
    libraries and their helpers (the budget's with None or 0). Neither changes a library's
    record.

    There is no kernel budget and no time budget. Each library stops on its certificate or
    when the search aimed at its failing sizes stalls or its rounds run out, and says which.

    ``helpers`` are processes that derive candidates and score beside each library's worker. A
    count gives every library exactly that many, and the library holds a slot for each as far
    as the budget has them; ``SPARE`` lends the running libraries helper processes that compute
    on the slots no library holds itself, each only while it has work (``library_pool``). The
    libraries and their records do not depend on it.

    ``cancelled`` is a callable read twice a second; once true, unstarted libraries are
    skipped, running ones stop with their helpers, and ``jobs.Cancelled`` is raised. A caller
    on the main thread that leaves the interpreter's own handling of an interrupt in place can
    be interrupted in the middle of the standard library's wait for the libraries
    (``as_completed`` installs its waiter under the futures' locks, without a rollback) or of
    this build's clean-up. A library can then stay charged and the build not end. The command
    takes its interrupts as a flag instead and hands it in here (``_interrupts``); such a
    caller should do the same.

    For ``options`` see ``search_configuration``, and for ``always_on`` see
    ``always_on.parse``; omitted, the build is unchanged. ``session`` is ``provenance.base``
    taken before a guard started (collected here if omitted), ``probe`` the scorer probe of
    ``arch``, and ``attestation`` returns the session's part of the file-read audit at job end
    (``attest.session``). ``request`` is the effective request, recorded in the job with the
    scope's types before the freeze seals it.

    ``variants`` are the forms to build beside the base types (``coverage.form_selection``
    takes ``"all"`` or class and form names; ``coverage.buildable`` lists them). Each named
    form with a kernel gets a library unless another library of the job admits it.
    ``mx_cases`` are the MX cases of the scope's types a request restricts the job to
    (``mx.scope_cases`` gives the served ones it builds and the ones it leaves out); omitted,
    every served MX case of those types is built. The scope records the restriction and the
    gate follows it.

    ``stages`` is a ``stages.Stages`` the caller started when the request arrived, so the job's
    ``timing`` counts from there (a new one if omitted). ``discovery_workers`` are the
    processes probing the types when they are not known yet (with 1, in this process; see
    ``coverage.matrix``), and the forms if above 1 (else the job's worker count probes them);
    the job is the same for any count. Where neither count is stated, a build that made its
    budget here probes the forms with that budget's CPUs; under a ``budget`` it was given, with
    a third of the machine's.

    With ``shares``, a ``shares.Share`` builds its share of the job's first libraries into its
    own directory and returns once they have ended (the caller then writes the share's
    outcome); a ``shares.Merge`` takes those libraries from the shares of the job instead of
    building them, makes ``out_dir`` itself and goes on as any build does. See ``shares``.
    """
    if isinstance(shares, (shares_module.Share, shares_module.Merge)) and not shares.building:
        # The hosts of a job share nothing but a prepared coverage cache that each of them
        # only reads. For as long as this build runs, and in every process it starts, no
        # other cache is used (``shares.alone``).
        given = dict(locals())
        with shares.alone():
            return build_all(given.pop("arch"), given.pop("out_dir"), **given)
    share = shares if isinstance(shares, shares_module.Share) else None
    merge = shares if isinstance(shares, shares_module.Merge) else None
    if shares is not None and share is None and merge is None:
        raise ValueError("shares is a shares.Share or a shares.Merge")
    if shares is not None and shares.uncached:
        progress(
            f"a share and a merge do not use the coverage cache: {coverage.CACHE_ENV} is ignored"
        )
    if shares is not None and shares.prepared:
        progress(
            "a share and a merge read the prepared coverage cache "
            f"{shares.prepared}, probe nothing in its place and write none"
        )
    deny = list(deny)  # read once, so every guard, the provenance and the plan get the same
    started = time.monotonic()
    stages = stages or stages_module.Stages()
    stages.lap("discovery")
    settings = always_on_module.parse(always_on)
    if helpers != SPARE and (type(helpers) is not int or helpers < 0):
        raise ValueError(f"helpers must be a non-negative integer or {SPARE!r}")
    selection = coverage.form_selection(variants)  # ValueError before anything is written
    own = budget is None  # a budget made here, on whose CPUs no other build draws
    budget = budget or budget_module.Budget(workers)  # ValueError before anything is written
    # The operator's cap on the slots of this build's libraries, helpers included.
    limit = budget_module.cap(workers)
    out_dir = Path(out_dir).resolve()
    kept, only_read = coverage._settings()
    if only_read and _inside_one_another(out_dir, Path(kept).resolve()):
        raise ValueError(  # before anything is made
            f"{out_dir} and the coverage cache {kept}, which this process only reads, lie "
            "inside one another: nothing is written there"
        )
    if shares is not None:  # the merge makes the directory, and it alone
        if shares.job != out_dir:
            raise ValueError(f"shares is of {shares.job}, not of {out_dir}")
    elif out_dir not in _MADE and os.path.lexists(out_dir):
        if os.path.lexists(shares_module.home(out_dir)):
            raise shares_module.ShareError(
                f"{out_dir} has shares beside it ({shares_module.home(out_dir)}): it is "
                "their merge's to make, not a build's"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
    elif out_dir not in _MADE:
        # A directory that is not there is this build's to make, and its alone. One that
        # another build (a merge of shares) makes meanwhile is not entered.
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        os.mkdir(out_dir)
    search = search_configuration(options)
    options = {name: search[name] for name in SEARCH_OPTIONS}
    if settings:
        options["always_on"] = settings.as_dict()
    mx_workers = workers
    if shares is not None:
        # A share and a merge probe everything themselves, whatever a cache holds, with the
        # processes a build probes with, and no more of them than the CPU budget has slots.
        mx_workers = workers or int(
            os.environ.get(mx_module.WORKERS_ENV) or (os.cpu_count() or 2) // 3
        )
        mx_workers = min(mx_workers, budget.cpus)
        if not callable(discovery_workers):
            discovery_workers = min(discovery_workers, budget.cpus)
    served, not_served = served_types(arch, progress, discovery_workers)
    # The scope is fixed before synthesis, because the gate, MCP and the CLI all read it back.
    scope = {"all_types": not types, "types": sorted(types or [v["type"] for v in served])}
    if request and "constraints" in request:
        scope["constraints"] = request["constraints"]
    if not scope["types"]:
        raise ValueError(f"nothing to build on {arch}: no served type in scope")
    if selection:
        scope["variants"] = selection
    mx_scope = None if scope["all_types"] else scope["types"]
    if mx_cases is not None:
        # ValueError before scope.json is written, against the cases the job is about to plan.
        scope["mx_cases"] = mx_module.scope_cases(
            coverage.mx_matrix(arch, progress, mx_workers), mx_scope, mx_cases
        )
    # The forms are probed with the job's worker count unless discovery was given its own,
    # and before any library is written, so that nothing is left behind if they cannot be
    # probed. Without either count they take the CPUs of a budget made here, not the
    # machine's, because an allocation can be a small part of it. A budget that was given is
    # other builds' too, and probes hold none of its slots, so they take a third of the
    # machine's CPUs.
    form_workers = discovery_workers
    if not callable(form_workers) and form_workers <= 1:
        form_workers = workers or (budget.cpus if own else max(1, (os.cpu_count() or 2) // 3))
    if shares is not None and not callable(form_workers):
        form_workers = min(form_workers, budget.cpus)
    variant_list = coverage.variant_rows(arch, progress, form_workers)
    if shares is None:
        (out_dir / "scope.json").write_text(json.dumps(scope, indent=1) + "\n")
    stages.lap("provenance")
    provenance = provenance_module.collect(
        arch, session=session, probe=probe, settings=settings, deny_roots=deny, search=search
    )
    resolved = ((provenance.get("scorer") or {}).get("probe") or {}).get("device_profile") or {}
    if resolved.get("device"):
        from .scoring import POLICY_FIELDS

        # One device record and launch policy for every worker and for the parity replay.
        options["profile"] = {
            "device": resolved["device"],
            "policy": {key: resolved["policy"][key] for key in POLICY_FIELDS},
        }
    if types:
        served = [verdict for verdict in served if verdict["type"] in types]
    tasks = [
        (verdict["type"], layout)
        for verdict in served
        for layout, v in verdict["layouts"].items()
        if v["status"] == "served"
    ]
    # A base library of a type with a 4- or 6-bit input is built from its MX plan (its kernel
    # rules); an MX case is a task of its own, (type, layout, plan).
    narrow = {
        (verdict["type"], layout): _narrow_plan(arch, verdict["type"], layout)
        for verdict in served
        if mx_module.narrow(verdict["key"])
        for layout, v in verdict["layouts"].items()
        if v["status"] == "served"
    }
    cases = coverage.mx_matrix(arch, progress, mx_workers)
    mx_tasks = [
        (plan["case"].split(" ")[0], plan["case"].split(" ")[1], plan)
        for plan in mx_module.plans(
            cases, mx_scope, (scope.get("mx_cases") or {}).get("excluded") or ()
        )
    ]
    probed, served_by, in_scope = [], {}, set(scope["types"])
    if selection:
        # Planned from the probes, before synthesis, as one library per form no other one admits.
        probed = variant_list
        form_tasks, served_by = coverage.plan_forms(probed, selection, in_scope)
        tasks += form_tasks
    count = len(tasks) + len(mx_tasks)
    workers = budget.workers(count, limit)
    # What the gate grants a library, and so how many run at once on the build's slots.
    capacity = min(limit or budget.cpus, budget.cpus)
    held = min(helper_slots(helpers), capacity)
    counted = support_module.counted
    progress(
        f"building {counted(count, 'library', 'libraries')} ({len(mx_tasks)} of them for MX "
        f"cases) for {counted(len(served), 'data type')} on {arch}, "
        f"{max(1, min(count, capacity // held))} at a time on {counted(capacity, 'CPU slot')}"
        + (", their helper processes computing on the spare ones" if helpers == SPARE else "")
        + (
            f", {counted(helpers, 'helper process', 'helper processes')} each"
            if helpers and helpers != SPARE
            else ""
        )
        + ": "
        + ", ".join(v["type"] for v in served)
    )
    stages.lap("synthesis", workers=workers, libraries=count)
    records = []

    def given_to(label, layout, given, common):
        """The MX plan of a library, if it has one, and what its worker is given."""
        plan = given[0] if given else narrow.get((label, layout))
        mine = common
        if coverage.base(label) != label:
            mine = dict(common, form=coverage.task_form(probed, label, layout))
        if plan:
            mine = dict(mine, mx=plan)
        return plan, mine

    def run(batch, stage=None):
        with library_pool(budget, limit, cancelled, helpers) as submit:
            futures = {}
            ordered = budget_module.longest_first(batch, _expected_cost(served))
            for label, layout, *given in ordered:
                plan, mine = given_to(label, layout, given, options)
                if stage:
                    mine = dict(mine, stage=stage)
                future = submit(arch, label, layout, out_dir, deny, mine)
                futures[future] = (label, layout, plan)
            submit.lend()  # the batch is in, so what no library waits for goes to the running ones
            for done, future in enumerate(_completed(futures, submit.stopped), 1):
                label, layout, plan = futures[future]
                try:
                    record = future.result()
                except Exception as error:  # a worker died
                    record = {
                        "type": label,
                        "layout": layout,
                        "outcome": "failed",
                        "error": f"worker: {type(error).__name__}: {error}",
                    }
                if plan:
                    record.setdefault("mx", {"case": plan["case"]})
                    record["mx_library"] = not plan["base"]
                records.append(record)
                progress(f"[{done}/{len(batch)}] {support_module.library_line(_summary(record))}")

    if shares is None:
        run(tasks + mx_tasks)
    else:
        # The libraries in the order they start, each with all its worker is given but
        # what only a host decides (its helpers). This is what a share and the merge agree on.
        first = budget_module.longest_first(tasks + mx_tasks, _expected_cost(served))
        shares.plan(
            arch,
            scope,
            [
                [label, layout, given_to(label, layout, given, options)[1]]
                for label, layout, *given in first
            ],
            {
                "options": options,
                # as a guard takes them (``guard.LibraryFree``)
                "deny": sorted({os.path.abspath(str(root)) for root in deny if root}),
                "request": None if request is None else dict(request, types=scope["types"]),
            },
        )
        if share is not None:
            mine = share.mine(first)
            progress(f"share {share.share}/{share.shares} builds {len(mine)} of them")
            run(mine, stage=str(share.tree))
            share.built(records)
            stages.close()
            return {
                "schema": shares_module.SCHEMA,
                "kind": "share",
                "arch": arch,
                "libraries": [_summary(record) for _, record in share.records],
            }
        # Under the driver's command line (``coverage.beside``) check processes on the build's
        # slots write the records of the shares down again beside the check, which takes
        # each in plan order and decides. Their claim waits at most as long as the job runs.
        claim = (lambda most: budget.slots(min(most, workers), cancelled)) if workers > 1 else None
        try:
            with coverage.checking(claim, cancelled):
                merge.check()  # every share whole and of this plan, before anything is created
        finally:
            for note in merge.notes:  # what was passed over or not read, also when refused
                progress(note)
        merge.make()
        (out_dir / "scope.json").write_text(json.dumps(scope, indent=1) + "\n")
        records += merge.take()
    if selection:
        # Synthesis may have dropped the epilogue a form was left to, so plan again against the
        # headers of the accepted libraries and build what none of them admits. The headers
        # are taken in task order, not as they finished, because the first library that admits
        # a form serves it.
        position = {task: index for index, task in enumerate(tasks)}
        built = coverage.accepted_headers(
            sorted(
                (r for r in records if not r.get("mx_library")),
                key=lambda r: position.get((r.get("type"), r.get("layout")), len(tasks)),
            )
        )
        again, served_by = coverage.plan_forms(probed, selection, in_scope, built)
        late = [task for task in again if task not in tasks]
        if late:
            progress(
                f"building {counted(len(late), 'more library', 'more libraries')} for "
                "problem-type variants that no built library covers"
            )
            tasks += late
            run(late)
    order = {task: index for index, task in enumerate(tasks)}
    order.update(
        {(t[0], t[1], t[2]["case"]): len(tasks) + index for index, t in enumerate(mx_tasks)}
    )

    def place(row):
        key = (row["type"], row["layout"], row["mx"]) if row["mx"] else (row["type"], row["layout"])
        return order.get(key, 1 << 30)

    def listed(wanted):
        """The summaries of the base and form (False) or the MX (True) libraries, in task
        order."""
        return sorted(
            (_summary(r) for r in records if bool(r.get("mx_library")) == wanted), key=place
        )

    rows, mx_rows = listed(False), listed(True)
    per_type = {}
    for row in mx_rows:
        entry = per_type.setdefault(
            row["type"],
            {"kernels": 0, "libraries": 0, "built": 0, "selection_checks_passed": 0, "layouts": {}},
        )
        entry["mx_libraries"] = entry.get("mx_libraries", 0) + 1
        entry["mx_built"] = entry.get("mx_built", 0) + (row["outcome"] == "built")
    for row in rows:
        entry = per_type.setdefault(
            row["type"],
            {"kernels": 0, "libraries": 0, "built": 0, "selection_checks_passed": 0, "layouts": {}},
        )
        entry["kernels"] += row["kernels"] or 0
        entry["libraries"] += 1
        entry["built"] += row["outcome"] == "built"
        entry["selection_checks_passed"] += bool(row["selection_check_passed"])
        entry["layouts"][row["layout"]] = row["kernels"]
        if row["ranked_by_origami"] is not None:
            entry["ranked_by_origami"] = row["ranked_by_origami"]
    audits = [r.get("file_read_audit") or {} for r in records]
    # Straight from the workers, never read back from the job directory.
    written = {name: sha256 for r in records for name, sha256 in (r.get("written") or {}).items()}
    audited = len(audits) == len(tasks) + len(mx_tasks) and all(
        a.get("clean") is True
        and Path(a.get("file", "")).is_file()
        and helpers_module.unaccounted(a) is None
        for a in audits
    )
    if not audited:
        # A missing or failed audit withdraws every library of the job. Nothing is published
        # whose synthesis has no clean file-read audit.
        quarantine = out_dir / "withdrawn-audit"
        quarantine.mkdir(exist_ok=True)
        _withdraw_unreported(out_dir, quarantine, records)
        for record in records:
            logic = record.get("logic_file")
            if logic and Path(logic).is_file():
                Path(logic).rename(quarantine / Path(logic).name)
                record["logic_file"] = None
                record["outcome"] = "withdrawn: file-read audit missing or failed"
        rows, mx_rows = listed(False), listed(True)
    stages.lap("gate")
    # Under the driver's command line (``coverage.beside``) the gate and the freeze read the
    # logic files a few rows ahead of the row they judge and have them parsed meanwhile by
    # check processes on the build's slots, within its worker count.
    slots = (lambda most: budget.slots(min(most, workers))) if workers > 1 else None
    with coverage.checking(slots, cancelled):
        gate = coverage.report(
            arch,
            coverage.matrix(arch),
            rows + mx_rows,
            types=None if scope["all_types"] else scope["types"],
            out_dir=out_dir,
            variant_list=variant_list,
            always_on=settings.as_dict(),
            forms=selection,
            mx_rows=cases,
            **({"mx_cases": scope["mx_cases"]} if "mx_cases" in scope else {}),
        )
    built = rows + mx_rows
    if "forms" in gate:
        gate["forms"]["served_by"] = [
            {"type": label, "layout": layout, "library": server}
            for (label, layout), server in served_by.items()
        ]
    forms = gate.get("variants") or {}
    if forms.get("rows"):
        text = json.dumps(forms.pop("rows"), indent=1) + "\n"
        (out_dir / freeze_module.FORMS).write_text(text)
        forms["rows_file"] = freeze_module.FORMS
        forms["rows_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    outcome = (
        "built"
        if built and all(r["outcome"] == "built" for r in built) and gate["passes"]
        else "failed" if not any(r["logic_file"] for r in built) else "partial"
    )
    stages.lap("record")
    result = {
        "schema": SCHEMA,
        "kind": "library",
        "source": "zero-shot",
        "arch": arch,
        "out_dir": str(out_dir),
        "scope": scope,
        "outcome": outcome,
        "selection_family": "Origami (Prediction) libraries only",
        "served_types": served,
        "not_served": not_served,
        "coverage": gate,
        "per_type": per_type,
        "libraries": rows,
        "mx_libraries": mx_rows,
        "file_read_audit": {
            "worker_audits": sum(1 for audit in audits if audit),  # those that exist
            "violations": sum(a.get("violations", 0) for a in audits),
            "all_clean": audited,
            "audit_dir": str(out_dir / "audit"),
            "session": (attestation or (lambda: attest_module.session(None)))(),
        },
        # {path in the job: sha256} of every record, audit and published logic file, as its
        # worker reported writing it; the freeze seals these bytes and no others.
        "written": written,
        # As the workers took them, but for the name of the required settings. ``always_on``
        # is the keyword of ``synth.synthesize``, not a name of the record.
        "options": {
            ("required_settings" if name == "always_on" else name): value
            for name, value in options.items()
        },
        "required_settings": {
            **settings.as_dict(),
            # Refused epilogue features, and libraries that failed while kernel parameters
            # were required (a required parameter is never dropped).
            "unmet": [
                {
                    "type": r["type"],
                    "layout": r["layout"],
                    "refused": r["required_settings"]["refused"],
                }
                for r in built
                if r["required_settings"]["refused"]
            ]
            + [
                {"type": r["type"], "layout": r["layout"], "failed": r["error"]}
                for r in built
                if settings.in_process and r["outcome"] == "failed"
            ],
        },
        "provenance": provenance,
        "request_assumptions": request_assumptions(),
        "workers": workers,
        "cpu_budget": budget.record,
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    if merge is not None:
        result["shards"] = merge.section()
    # What the job built per data type and transpose, for the end summary and the MCP result.
    result[support_module.KEY] = support_module.matrix(result, coverage.matrix(arch))
    if request is not None:
        result["effective_request"] = dict(request, types=scope["types"])
    failed = [
        f"{r['mx'] or r['type'] + ' ' + r['layout']}: {r['error']}" for r in built if r["error"]
    ]
    if failed and outcome != "built":
        result["detail"] = "; ".join(failed)[:2000]
    result["verdict"] = verdict(result)  # sealed by the freeze; the published one follows it
    # The stages before this record; the result returned adds writing it, freeze and verify.
    result["timing"] = _timing(stages, arch)
    record = out_dir / "zero-shot-job.json"
    data = (json.dumps(result, indent=1, default=str) + "\n").encode()
    record.write_bytes(data)
    stages.lap("freeze")
    if any(row["logic_file"] for row in built):
        # The last step, so it cannot be skipped. The freeze seals the sha256 of these bytes.
        try:
            sealed = hashlib.sha256(data).hexdigest()
            with coverage.checking(slots, cancelled):
                result["freeze"] = freeze_module.freeze(out_dir, result, sealed)
        except freeze_module.FreezeError as error:
            result["freeze"] = {"status": "refused", "reason": str(error)}
            record.write_text(json.dumps(result, indent=1, default=str) + "\n")
    publish(result, stages)
    return result


def _share(text):
    """The value of ``--share`` as ``(K, N)``."""
    try:
        return shares_module.parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


@contextlib.contextmanager
def _interrupts():
    """Take the interrupts of the main thread (Ctrl-C) as a flag while the block runs, instead
    of a ``KeyboardInterrupt`` raised wherever that thread happens to be, which can be inside
    a lock of the standard library's, or in the middle of the build's own clean-up, which it
    could leave half done. Yields ``interrupted()``, which a build takes as its ``cancelled``,
    so the build then ends as for any cancellation. When the block has ended, and so the
    build's clean-up, ``KeyboardInterrupt`` is raised if an interrupt came.

    A second interrupt puts the handler back that was there before, so a third one raises at
    once. In a thread that is not the main one nothing is changed (no interrupt is delivered
    there) and None is yielded."""
    noted, ended = [], None

    def note(signum, frame):
        if noted:
            signal.signal(signal.SIGINT, previous)
        noted.append(signum)

    try:
        previous = signal.signal(signal.SIGINT, note)
    except ValueError:  # not the main thread
        yield None
        return
    try:
        yield lambda: bool(noted)
    except Cancelled as error:  # the build's answer to the flag
        if not noted:
            raise
        ended = error
    finally:
        signal.signal(signal.SIGINT, previous)
    if noted:
        raise KeyboardInterrupt from ended


def _helpers_argument(text):
    """The value of ``--helpers``, a count or ``SPARE``."""
    if text == SPARE:
        return text
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a count or {SPARE}, not {text!r}") from None


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.driver",
        description="Build zero-shot Origami libraries for an architecture (CPU only).",
    )
    parser.add_argument("--arch", required=True)
    parser.add_argument("--out", help="a new directory for the job (not with --prepare)")
    parser.add_argument(
        "--type",
        action="append",
        dest="types",
        help="data type, such as f16->f16/f32 (repeatable)",
    )
    parser.add_argument(
        "--variant",
        action="append",
        dest="variants",
        metavar="CLASS|VARIANT|all",
        help="also build libraries for these problem-type variants (repeatable): a class "
        "such as scale or amax, one variant such as UseScaleAB=Scalar, or all",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="the most CPU slots the build holds at once, for its libraries and their helpers "
        "together (default, and 0: every CPU the process may use, within KINTSUGI_CPU_BUDGET, "
        "its Slurm allocation, its memory and its open-file limit) and, when given, the "
        "processes of the support check too",
    )
    parser.add_argument(
        "--helpers",
        type=_helpers_argument,
        default=SPARE,
        metavar=f"N|{SPARE}",
        help="helper processes per library that derive candidates and score beside its worker. "
        f"{SPARE} (the default): the running libraries are lent helper processes once none "
        f"waits for a CPU slot, {SPARE_MOST} each at most and as many as memory holds, and a "
        "helper computes only while it holds a slot no library holds itself (a tool a worker "
        "waits for holds none). "
        "N: exactly N per library, which is charged N + 1 slots or, if the build has fewer, "
        "all it has: such a count still starts, on more CPUs than the build was given. "
        "The libraries are the same either way",
    )
    parser.add_argument(
        "--share",
        type=_share,
        metavar="K/N",
        help="build share K of the N shares of the job --out names, on this host: the job is "
        "planned whole and its libraries are dealt in start order, library i to share "
        "i mod N + 1. The share is written to OUT.shares/K-of-N/ in a new directory of "
        "its own, and the job is made later by --merge-shares N. A share that stops is "
        "built again",
    )
    parser.add_argument(
        "--merge-shares",
        type=int,
        metavar="N",
        help="make the job --out names from its N shares (see --share): every share must "
        "have a complete attempt of this very plan, by a host like this one, with every "
        "file as its records state; the libraries for problem-type variants that no built "
        "library covers, the problem-type coverage check, the job record and the freeze "
        "follow as in any build. --out must not exist",
    )
    parser.add_argument(
        "--mixed-cpus",
        action="store_true",
        help="with --merge-shares: take shares built on another CPU model (recorded in the job)",
    )
    parser.add_argument(
        "--pin",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a kernel parameter required of every kernel, such as StreamK=3 (repeatable)",
    )
    parser.add_argument(
        "--attach",
        action="append",
        default=[],
        metavar="PATTERN",
        help="an epilogue feature required of every library, attached after its kernels "
        "are selected, or 'shipped' for all (repeatable): " + ", ".join(always_on_module.PATTERNS),
    )
    parser.add_argument(
        "--coverage-cache",
        metavar="DIR",
        help="read the problem types, the forms and the MX cases of the architecture from this "
        "directory where it holds them, and keep there what had to be probed (default: "
        f"{coverage.CACHE_ENV}, else no cache). An entry is used only under its key: the "
        "architecture, toolchain, generator, sources, scorer and device profile. The "
        "directory is this command's: the process has its own cache settings back afterwards",
    )
    parser.add_argument(
        "--read-only-cache",
        action="store_true",
        help="plan from a prepared coverage cache or stop: an entry is taken only as --prepare "
        "published it, what the cache lacks is not probed, and the directory stays byte for "
        "byte as it was. Without an entry for this toolchain and these sources the command "
        "names what is missing and makes nothing",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="probe the architecture into the coverage cache and exit: the problem types, the "
        "forms and the MX cases that every build of it plans from. It builds nothing and "
        "takes no --out; exit 0 once every entry reads back as it was probed. Run it once, "
        "in a process of its own, with the toolchain and the sources of the builds",
    )
    args = parser.parse_args(argv)
    if args.prepare:
        return _prepare(parser, args)
    if not args.out:
        parser.error("the following arguments are required: --out")
    budget_module.limit_threads()  # this process and every worker and tool it starts
    budget_module.raise_file_limit()  # before the budget is detected
    out = Path(args.out)
    if args.share and args.merge_shares is not None:
        parser.error("--share builds one share and --merge-shares merges them: give one")
    if args.merge_shares is not None and args.merge_shares < 1:
        parser.error("--merge-shares takes the number of shares, 1 or more")
    if args.mixed_cpus and args.merge_shares is None:
        parser.error("--mixed-cpus needs --merge-shares")
    if args.share or args.merge_shares is not None:
        if os.path.lexists(out):  # before anything is read or written
            parser.error(f"--out {out} exists: a job is made once, by the merge of its shares")
    elif out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"--out {out} exists and is not an empty directory")
    if args.helpers != SPARE and args.helpers < 0:
        parser.error("--helpers must not be negative")
    try:  # a bad limit or setting is refused before the job directory is made
        budget_module.cap(args.workers)
        budget_module.settings(args.workers)
    except ValueError as error:
        parser.error(str(error))
    try:
        settings = always_on_module.from_cli(args.pin, args.attach)
    except always_on_module.AlwaysOnError as error:
        parser.error(str(error))
    try:
        coverage.form_selection(args.variants)
    except ValueError as error:
        parser.error(str(error))
    out = out.resolve()
    # Decided once, on the path the build writes to, where a link that leads nowhere is not there.
    existed = os.path.lexists(out)
    # The check above read the path as written, where ".." after a name that does not exist
    # hides the directory the path leads to, so a plain build is judged again where it writes.
    if existed and not (args.share or args.merge_shares is not None):
        try:
            taken = not out.is_dir() or any(out.iterdir())
        except PermissionError:
            taken = False  # it may not be listed, so nothing is known that the check above missed
        if taken:
            parser.error(
                f"--out {args.out} leads to {out}, which exists and is not an empty directory"
            )
    deny = [root for root in [os.environ.get("KINTSUGI_LOGIC_ROOT")] if root]
    part = None
    try:  # a job that cannot be built as shares is refused before anything is scanned
        if args.share:
            part = shares_module.Share(out, *args.share)
        elif args.merge_shares is not None:
            part = shares_module.Merge(out, args.merge_shares, mixed_cpus=args.mixed_cpus)
    except shares_module.ShareError as error:
        parser.error(str(error))
    kept, only_read = coverage._settings()
    if only_read:  # whatever cache this command names, nothing is written inside that one
        if _inside_one_another(out, kept.resolve()):
            parser.error(
                f"--out {out} and the coverage cache {kept}, which this process only reads, "
                "lie inside one another: nothing is written there"
            )
        _no_scratch_inside(parser, kept.resolve(), "the coverage cache of this process")
    # A cache that the process has set to be read only is this command's when it names
    # none. It is held to every rule of --read-only-cache, and pinned while the command runs.
    reads = args.read_only_cache or (only_read and args.coverage_cache is None)
    cache = rules = None  # the coverage cache this command names or reads only, else the process's
    if args.coverage_cache is not None or reads:
        rules = _rules(out, deny, part)
        cache = _use_cache(parser, args, rules, out, part, reads)
    # before any guard starts
    session = provenance_module.base(library_free=True, deny_roots=deny)
    try:
        if args.share:
            # A share writes into a directory of its own and nowhere else, so its session
            # audit goes there too, and its guard denies the job and every other share.
            audit = part.reserve() / shares_module.AUDIT
            guard = _guard(out, deny, audit, stage=part.root)
        elif args.merge_shares is not None:
            # The job directory is the merge's to make, once the shares were checked, so the
            # session audit is written into it only then.
            audit = out / "library-free-audit.json"
            guard = _guard(out, deny, None, also=[shares_module.home(out)])
            part.owned = lambda: setattr(guard, "log_path", audit)
        else:
            if existed:
                # An empty directory that has shares beside it is their merge's, which has
                # just made it or was stopped there, so no build goes on in it.
                if os.path.lexists(shares_module.home(out)):
                    parser.error(
                        f"--out {out} has shares beside it ({shares_module.home(out)}): it "
                        "is their merge's to make, not a build's"
                    )
                out.mkdir(parents=True, exist_ok=True)
            else:
                # A directory that was not there is this command's to make, and its alone.
                # One that appeared since is another build's (a merge of shares, a build).
                out.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.mkdir(out)
                except FileExistsError:
                    parser.error(f"--out {out} was made by another build meanwhile")
                _MADE.add(out)  # only for this command's build
            # The parent runs under the workers' rules, as an MCP session does under its guard.
            audit = out / "library-free-audit.json"
            guard = _guard(out, deny, audit)
        if rules is not None:  # what the check of the cache read, under these very rules
            guard.events += rules.events
            for path, count in rules.accessed.items():
                guard.accessed[path] = guard.accessed.get(path, 0) + count
        held = _cache(cache, reads)  # the coverage cache of this command
        # An interrupt cancels the build like any caller's flag, and is raised once it has
        # ended. A build of this command line has its gate and freeze parsed beside their
        # loops.
        with held, guard, _interrupts() as interrupted, coverage.beside():
            result = build_all(
                args.arch,
                out,
                deny=deny,
                workers=args.workers,
                discovery_workers=args.workers or 1,
                helpers=args.helpers,
                types=args.types,
                always_on=settings,
                session=session,
                attestation=lambda: attest_module.session(guard, audit),
                variants=args.variants,
                cancelled=interrupted,
                shares=part,
            )
        if args.share:
            # After the guard wrote its audit, because the outcome is the share's last file.
            said = {
                "sha256": guard.log_sha256,
                "violations": len(guard.violations),
                "clean": not guard.violations,
            }
            done = part.finish(said)
    except shares_module.ShareError as error:
        parser.error(str(error))
    finally:
        _MADE.discard(out)
    if args.share:
        print(
            f"SHARE {done['share']}/{done['shares']}: {done['libraries']} libraries in "
            f"{done['directory']}, outcome sha256 {done['outcome_sha256']}"
        )
        for line in done["failed"]:
            print(f"  {line}", file=sys.stderr)
        if done["failed"]:
            print(f"  to build the share again, remove {done['directory']} first", file=sys.stderr)
        if said["violations"]:
            print(f"  its session audit recorded {said['violations']} violations", file=sys.stderr)
        return 1 if done["failed"] or said["violations"] else 0
    status = result["verdict"]["status"]
    built = result["libraries"] + result["mx_libraries"]
    timing = result["timing"]
    table = support_module.of(result)
    # The table first, so the verdict stays the last line of the output.
    print("\n".join(table["text"]))
    counts = table["libraries"]
    print(
        f"{printed(status)}: {counts['built']} of {counts['requested']} "
        f"libraries built for {result['arch']} in {result['out_dir']} "
        f"({timing['to_verdict_s']:.0f} s); {FREEZE_CHECKS[timing['freeze_check']]}"
    )
    for reason in result["verdict"]["reasons"]:
        print(f"  {reason}", file=sys.stderr)
    for row in built:
        if row["error"]:
            print(
                f"  {row['mx'] or row['type'] + ' ' + row['layout']}: {row['error']}",
                file=sys.stderr,
            )
            if row["refusal"]:
                print(
                    f"    most frequent TensileLite rejection ({row['refusal'][1]} starting "
                    f"kernels): {row['refusal'][0]}",
                    file=sys.stderr,
                )
    return 0 if status == "checks_passed" else 1


def _logic_roots():
    """The roots a command of this module denies beside its own, the operator's logic tree."""
    return [root for root in [os.environ.get("KINTSUGI_LOGIC_ROOT")] if root]


@contextlib.contextmanager
def _cache(directory, read_only=False):
    """The coverage cache of a command while it runs, which is ``directory`` in the mode it
    asked for, or (None) whatever the process has set. A cache that the command only reads is
    that one, read only, from its first step to its last (``coverage.pinned``). Afterwards the
    process has the settings it had, so no command leaves its cache, or its mode, to the next
    one."""
    with coverage.cache_settings(), contextlib.ExitStack() as held:
        with coverage._CACHE_LOCK:  # set and pinned in one hold, so no call falls between
            if directory is not None:
                coverage.set_cache_dir(directory, read_only=read_only)
            if directory is not None and read_only:
                held.enter_context(
                    coverage.pinned(
                        f"this command reads the coverage cache {directory} and no other"
                    )
                )
        yield


def _rules(job, deny, part=None):
    """The rules of the session guard of a command that builds ``job``, or a share of it or
    its merge (``part``), without an audit. They are for asking what that guard would refuse,
    and for reading under its rules before the session starts."""
    if isinstance(part, shares_module.Share):
        # Its guard allows the attempt it writes, a new directory of its own below this one.
        # The attempts that are there are earlier builds' and are denied, as its session does.
        place = part.place(part.share)
        return _guard(job, [*deny, *guard_module.existing_children(place)], None, stage=place)
    if part is not None:
        return _guard(job, deny, None, also=[shares_module.home(job)])
    return _guard(job, deny, None)


def _inside_one_another(one, other):
    """Whether two resolved directories are one, or one lies inside the other."""
    return one == other or one in other.parents or other in one.parents


def _scratch():
    """``(name, directory)`` of every place ``tempfile`` may put a file for this process or
    for one it starts. They are what the process has chosen, the variables it looks at, the
    directories it falls back to and, last, the working directory. Each is given as the system
    resolves the path that is written, and as ``tempfile`` uses it, which drops a ".." with
    the name before it first. After a link the two are different directories. None of them is
    made or tried here."""
    found = [("the temporary directory of this process", tempfile.tempdir)]
    found += [(name, os.environ.get(name)) for name in ("TMPDIR", "TEMP", "TMP")]
    found += [
        (f"the temporary directory {name}", name) for name in ("/tmp", "/var/tmp", "/usr/tmp")
    ]
    found.append(("the working directory", os.getcwd()))
    places = []
    for name, value in found:
        if value:
            written = os.fsdecode(value)
            both = (Path(written).resolve(), Path(os.path.abspath(written)).resolve())
            places += [(name, place) for place in dict.fromkeys(both)]
    return places


def _no_scratch_inside(parser, cache, what):
    """A usage error if a directory that ``tempfile`` may use (``_scratch``) lies inside
    ``cache``, a resolved directory that is only read, because files of the build would be
    written there. ``what`` names the cache in the message."""
    for name, place in _scratch():
        if place == cache or cache in place.parents:
            parser.error(
                f"{name} ({place}) lies inside {what} ({cache}), which is only read: the "
                "build's temporary files may be written there"
            )


def _use_cache(parser, args, rules, job=None, part=None, reads=None):
    """The directory of the coverage cache that the command names, else the one the process
    has set or the environment names, resolved, for a command that names it, reads it only
    or prepares it. Nothing is set here (``_cache``). ``part`` is the share or the merge of
    ``job`` that the command builds, which reads a prepared cache or none. ``reads`` says
    whether the command only reads the cache, which it does with ``--read-only-cache``, and
    (said by ``main``) where it names no cache and the process has set one to be read only.

    A usage error:

    - without a directory, or for a share or a merge that is given a cache it would write;
    - if ``rules``, the guard of the command's session, would refuse to read it as it is
      written or where its links lead (each read would be a violation and a miss);
    - if it lies inside what the cache key is computed from (the Kintsugi package, the
      generator, the rocisa module), because its entries would change the key they are kept
      under;
    - if this command would write it and it lies inside, or holds, a cache that the process
      has set to be read only;
    - if it and the job directory ``job`` lie inside one another, or it lies inside the
      job's shares, whether the job is built as shares or not;
    - for a cache that is only read, if it is no directory, if a directory that ``tempfile``
      may use lies inside it (``_no_scratch_inside``), if a read was refused while the key
      was computed under ``rules``, by the guard or by the system, or if it has no entry
      for this toolchain and these sources (``coverage.lacking``)."""
    named = args.coverage_cache is not None
    held = coverage._cache_dir()
    given = Path(args.coverage_cache) if named else held
    reads = args.read_only_cache if reads is None else reads
    # What the messages call a cache that is only read, the option or the process's setting.
    flag = "--read-only-cache" if args.read_only_cache else "the read-only cache of this process"
    if part is not None and not reads:
        parser.error(
            "--share and --merge-shares read a prepared coverage cache or none: give "
            "--read-only-cache with --coverage-cache, or neither"
        )
    if given is None:
        option = "--prepare" if args.prepare else "--read-only-cache"
        parser.error(f"{option} needs --coverage-cache or {coverage.CACHE_ENV}")
    source = "--coverage-cache" if named else coverage.CACHE_ENV
    if not named and coverage.CACHE_DIR is not None:
        source = "the cache directory of this process,"  # set there, not by the environment
    why = rules.reason(str(given)) or rules.reason(str(given.resolve()))
    if why:
        parser.error(
            f"{source} {given}: the file-read guard of this command refuses to read it "
            f"({why}). A directory that stands beside the job is denied as an earlier job: "
            "keep the cache elsewhere"
        )
    cache = given.resolve()
    for root in shares_module._scanned():
        root = Path(root).resolve()
        if root == cache or root in cache.parents:
            parser.error(
                f"{source} {given} lies inside {root}, which the cache key is computed from: "
                "its entries would change the key they are kept under. Keep the cache elsewhere"
            )
    if coverage.CACHE_READ_ONLY and not reads:
        if _inside_one_another(held.resolve(), cache):
            parser.error(
                f"{source} {given} lies inside, or holds, the cache that this process only "
                f"reads ({held}): this command would write there"
            )
    if job is not None and _inside_one_another(job, cache):
        parser.error(
            f"{source} {given} and the job {job} lie inside one another: a job holds what "
            "its build wrote, and the cache what was probed"
        )
    if job is not None:  # a plain build too, because the directory is the shares' own
        beside = shares_module.home(job)
        if beside == cache or beside in cache.parents:
            parser.error(
                f"{source} {given} lies inside the shares of the job ({beside}): a share "
                "writes into its own directory only"
            )
    if not reads:
        return cache
    if not cache.is_dir():
        parser.error(f"{flag}: {given} is no directory, so nothing was prepared there")
    what = "the cache of --read-only-cache" if args.read_only_cache else flag
    _no_scratch_inside(parser, cache, what)
    lacking = []
    try:
        # Under the session's rules, so what the key is computed from is read as the build reads it.
        with _cache(cache, True), rules:
            lacking = coverage.lacking(args.arch)
    except coverage.CoverageError as error:
        parser.error(f"{flag}: {error}")
    except PermissionError as error:
        # A read the guard refused leaves the reader as this error and is reported below, with
        # the path. One the system refused is reported here.
        if not rules.violations:
            parser.error(f"{flag}: {error}")
    if rules.violations:
        parser.error(
            f"{flag}: the file-read guard of this command refused a read while the "
            f"cache key was computed ({rules.violations[0].get('path')}): nothing was made"
        )
    if lacking:
        more = f" and {len(lacking) - 3} more entries" if len(lacking) > 3 else ""
        parser.error(
            f"{flag}: {cache} lacks {', '.join(lacking[:3])}{more} of {args.arch} "
            "for this toolchain and these sources (an entry is kept under the architecture, "
            "toolchain, generator, Kintsugi sources, scorer and device profile). Nothing is "
            "probed and nothing was made: prepare the cache again here (--prepare), then build"
        )
    return cache


def _prepare(parser, args):
    """For ``--prepare``, probe the architecture into the coverage cache, under a guard with
    the rules of a build's session, and print what the cache then holds. Nothing is built."""
    unused = [
        option
        for option, given in (
            ("--out", args.out),
            ("--type", args.types),
            ("--variant", args.variants),
            ("--pin", args.pin),
            ("--attach", args.attach),
            ("--read-only-cache", args.read_only_cache),
        )
        if given
    ]
    if unused:
        parser.error(
            "--prepare probes the whole architecture and builds nothing: it takes --arch, "
            f"--coverage-cache and --workers, not {', '.join(unused)}"
        )
    kept, only_read = coverage._settings()
    if only_read:  # whatever cache it prepares, its probes' temporary files are not written there
        _no_scratch_inside(parser, kept.resolve(), "the coverage cache of this process")
    budget_module.limit_threads()  # this process and every probe process it starts
    budget_module.raise_file_limit()  # before the budget is detected
    try:
        workers = budget_module.cpus(args.workers)
    except ValueError as error:
        parser.error(str(error))
    table = always_on_module.SHIPPED_FILE
    guard = guard_module.LibraryFree(
        denied_roots=_logic_roots(), allowed_roots=[table, os.path.realpath(table)]
    )
    cache = _use_cache(parser, args, guard)
    try:
        # The MX cases are probed in the processes a build would start for them, as many as
        # --workers says, else its default within the CPUs this process may use.
        with _cache(cache), guard:
            found = coverage.prepare(args.arch, workers, print, mx_workers=args.workers or None)
    except coverage.CoverageError as error:
        print(f"NOT PREPARED: {error}", file=sys.stderr)
        return 1
    entries = found["entries"]
    states = [entry["state"] for entry in entries]
    counts = ", ".join(f"{states.count(state)} {state}" for state in dict.fromkeys(states))
    print(
        f"{'PREPARED' if found['complete'] else 'NOT PREPARED'}: {args.arch} in "
        f"{found['directory']}: {len(entries)} entries ({counts})"
    )
    for entry in entries:
        name = entry["name"]
        what = {"matrix": "problem types", "variants": "form rows"}.get(name)
        what = what or f"MX cases of {name.partition(' ')[2]}"
        print(f"  {entry['state']:8} {entry['file']}: {entry['rows']} {what}")
    if not found["complete"]:
        print(
            "  a build that only reads this cache stops at what it does not hold: prepare "
            "again, in a new process",
            file=sys.stderr,
        )
    return 0 if found["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
