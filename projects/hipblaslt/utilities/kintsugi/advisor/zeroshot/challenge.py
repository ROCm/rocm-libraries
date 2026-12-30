# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A sealed challenge set for the post-hoc evaluation of a frozen zero-shot job.

Kintsugi draws after freeze verification. The architecture and the library list determine the seed
(``kintsugi.challenge/3 | arch | list digest``). Identical inputs and draw settings reproduce the
sizes. Per frozen (type, layout) there are two samples, kept apart. ``fresh`` draws come from the
library's recorded sampling domain inside the caps (the Sobol draws, with their batch marginal, and
the boundary strata of ``shapes``), without any size a search of the job gave its scorer.
``known_failing`` diagnostics are the known failing sizes, that is the sizes a library's last round
reported above the throughput-loss limit, without a kernel, or without a model score, and that the
search did not train on. A library whose synthesis sizes are not in the freeze cannot show a draw
independent, and a pair without a fresh case has nothing to measure. Both refuse the draw and
nothing is written.

The set and its manifest are published once, atomically, to ``evaluation/challenge/``; a later call
recomputes both from the freeze and returns the stored set only if it is identical. A set published
under the earlier manifest schema is held, as exactly, to what that schema's writer published for
the same draw (``names.earlier``), and is returned under the current names.

Usage: ``python -m kintsugi.advisor.zeroshot.challenge DIR [--draws N] [--per-stratum N]
[--max-mnk N] [--max-elements N]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import freeze as freeze_module
from . import names
from . import shapes as shape_module

# The sampling protocol. 3 draws batch counts by the batch marginal and adds the batch strata
# (``shapes``), so a set of protocol 2 is not the set this code draws and is refused as such.
DOMAIN = "kintsugi.challenge/3"
# Schema 4 holds the known failing sizes (sample, stratum and counts) under the current names.
SCHEMA = "kintsugi.challenge-manifest/4"
DIRECTORY = Path("evaluation") / "challenge"
DEFAULTS = {"draws": 64, "per_stratum": 4, "max_mnk": 1 << 40, "max_elements": 1 << 30}
MINIMUM = {"draws": 1, "per_stratum": 0, "max_mnk": 1, "max_elements": 1}
FRESH, KNOWN_FAILING = "fresh", "known_failing"
# How a refusal names the stored manifest, and the two files a job's evaluation sizes are.
MANIFEST = f"{DIRECTORY.as_posix()}/manifest.json"
STORED = f"{MANIFEST} or sizes.json"
# What a manifest says of the sizes no fresh case may be.
EXCLUDED = (
    "every size a search of the job gave its scorer, from each library's record: the splits, "
    "the probes, each round's worst-case search sample and feedback, and the sizes a failed "
    "search had scored; a known failing size is never a fresh case"
)
HOLE_KINDS = ("worst_sizes", "uncovered_sizes", "unscored_sizes")


class ChallengeError(RuntimeError):
    """A job that may not get a challenge set, or a set that does not verify."""


def seed(arch, list_digest):
    text = f"{DOMAIN}|{arch}|{list_digest}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


def _pair_seed(base, label, layout):
    return int(hashlib.sha256(f"{base}|{label}|{layout}".encode()).hexdigest()[:15], 16)


def synthesis_sizes(record):
    """Every size a library's search gave its scorer, read from its record.

    These are the splits, the probes outside them, and each round's worst-case search sample and
    feedback, or for a search that stopped on an error the sizes it had observed. Raises ValueError
    if the record is incomplete or a sampled size lies outside the recorded domain.
    """
    sizes = record["sizes"]
    if sizes["axes"] != list(shape_module.AXES):
        raise ValueError("unknown synthesis size order")

    def points(name, rows, count, sampled=True):
        if len(rows) != count:
            raise ValueError(f"{name} has {len(rows)} recorded sizes, expected {count}")
        for row in rows:
            problem = row if isinstance(row, dict) else dict(zip(sizes["axes"], row, strict=True))
            if sampled:
                reason = shape_module.outside_reason(problem, sizes)
                if reason:
                    raise ValueError(f"{name}: {reason}")
            elif not all(type(problem[axis]) is int for axis in shape_module.AXES):
                raise ValueError(f"{name}: not a size")
            yield problem

    if "observed" in sizes:
        yield from points("observed", sizes["observed"], len(sizes["observed"]), sampled=False)
        return
    for name in ("train", "unseen", "routing", "final_test"):
        yield from points(name, sizes["splits"][name], sizes[name])
    yield from points("probes", sizes["probes"], len(sizes["probes"]), sampled=False)
    if record.get("outcome") == "failed" and not record.get("rounds"):
        return  # Without a legal seed kernel the search stopped after recording its splits.
    feedback = 0
    for step in record["rounds"]:
        yield from points("worst_case", step["worst_case_sizes"], step["worst_case_searched"])
        yield from points("feedback", step["feedback_sizes"], len(step["feedback_sizes"]))
        feedback += len(step["feedback_sizes"])
    if feedback != sizes["feedback"]:
        raise ValueError(f"feedback has {feedback} recorded sizes, expected {sizes['feedback']}")


def _known_failing(record, domain):
    """The known failing sizes of a library, those its last round recorded (above the
    throughput-loss limit, without a kernel or without a model score) that the search did not
    train on."""
    trained = {tuple(size) for size in record["sizes"]["splits"]["train"]}
    trained.update(shape_module.key(h) for step in record["rounds"] for h in step["feedback_sizes"])
    last = record["rounds"][-1]
    found = shape_module.dedupe([hole for kind in HOLE_KINDS for hole in last.get(kind) or []])
    for hole in found:
        reason = shape_module.outside_reason(hole, domain)
        if reason:
            raise ValueError(reason)
    return [hole for hole in found if shape_module.key(hole) not in trained]


def floor_failures(record):
    """Why a library's recorded floor is not verified, by the one verdict every reader of a
    floor takes (``driver.floor_failures``); empty when it is. A record that cannot be read
    for it verifies nothing, and that is the reason then."""
    from . import driver

    return list(driver.floor_failures(record))


def _evidence(root, check):
    """``(domains, reserved, failing, doubted)`` from the records the verified freeze covers.

    ``reserved`` holds every size a search of the job gave its scorer, and every known
    failing size (``failing``, per library). A split is never rebuilt from a seed.
    ``doubted`` holds the libraries whose certificate found the floor of the domain not to hold,
    each with the reasons (``floor_failures``).
    """
    from .driver import slug

    document = names.current("freeze", json.loads((root / freeze_module.RECORD).read_text()))
    job = names.current("job", json.loads((root / freeze_module.JOB).read_text()))
    published = {(item["type"], item["layout"]): item for item in check["published"]}
    domains, reserved, failing, doubted = {}, set(), {}, {}
    for row in job.get("libraries") or []:
        label, layout = row["type"], row["layout"]
        item = published.get((label, layout))
        name = item["record"] if item else f"{slug(label)}/record_{layout}.json"
        try:
            if name not in document["records"]:
                raise ValueError(f"no frozen {name}")
            record = names.current("library", json.loads((root / name).read_text()))
            if (record["type"], record["layout"]) != (label, layout):
                raise ValueError("the library record belongs to another type or layout")
            reserved.update(shape_module.key(problem) for problem in synthesis_sizes(record))
            if not item:
                continue
            domain = record["selection_check"]["domain"]
            fields = {"box", "index", "memory", "compute_units", "compute_units_source", *domain}
            if any(record["sizes"][field] != domain[field] for field in fields):
                raise ValueError("the selection check and sampling domains differ")
            # The floor is taken from both sides, because a domain without it would draw sizes no
            # kernel serves. It is compared by its JSON, because the predicates read ``true``,
            # which ``==`` takes a 1 for.
            floor = shape_module.FLOOR
            both = [side[floor] for side in (record["sizes"], domain) if floor in side]
            if len(both) == 1 or len({json.dumps(found, sort_keys=True) for found in both}) > 1:
                raise ValueError("the selection check and sampling domains differ in their floor")
            domains[label, layout] = domain
            failing[label, layout] = _known_failing(record, domain)
            reserved.update(map(shape_module.key, failing[label, layout]))
            failed = floor_failures(record)
            if failed:
                doubted[label, layout] = failed
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
            raise ChallengeError(
                f"{label} {layout}: incomplete or invalid recorded synthesis sizes ({error}); "
                "without them no size can be shown independent of the job's searches"
            ) from None
    if not domains:
        raise ChallengeError("the job has no frozen library to draw evaluation sizes for")
    return domains, reserved, failing, doubted


def _digest(sizes):
    return hashlib.sha256(json.dumps(sizes, sort_keys=True).encode()).hexdigest()


def _parameters(given):
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ChallengeError(f"unknown parameters {sorted(unknown)}")
    parameters = {}
    for name, default in DEFAULTS.items():
        value = default if given.get(name) is None else given[name]
        if type(value) is not int or value < MINIMUM[name]:
            raise ChallengeError(f"{name} must be an integer of at least {MINIMUM[name]}")
        parameters[name] = value
    return parameters


def _compute(root, check, parameters):
    """``(manifest, sizes)`` this freeze draws with ``parameters``; ChallengeError if a library
    has no size history or a frozen pair would be left without a fresh case."""
    base = seed(check["arch"], check["list_digest"])
    domains, reserved, failing, doubted = _evidence(root, check)
    caps = {name: parameters[name] for name in ("max_mnk", "max_elements")}
    requested = {"challenge": parameters["draws"]}
    if parameters["per_stratum"]:
        requested.update(dict.fromkeys(shape_module.STRATA, parameters["per_stratum"]))
    sizes, counts, strata, failing_counts, empty = [], {}, {}, {}, []
    for (label, layout), domain in domains.items():
        pair = f"{label} {layout}"
        own = _pair_seed(base, label, layout)
        infeasible = {}
        try:
            limits = shape_module.capped(domain, **caps)
        except ValueError:  # the caps hold no GEMM at all
            empty.append(pair)
            continue
        try:
            drawn = shape_module.sobol(parameters["draws"], own, limits, stratum="challenge")
            drawn += shape_module.boundary_strata(
                own, parameters["per_stratum"], limits, excluded=infeasible
            )
        except ValueError as error:
            raise ChallengeError(f"{pair}: {error}") from None
        report = {
            name: {"requested": count, "drawn": 0, "duplicates": 0, "reserved": 0, "kept": 0}
            for name, count in requested.items()
        }
        for name, reason in infeasible.items():  # a tiny stratum can lose only its upper values
            if (label, layout) in doubted and reason.startswith(shape_module.NO_KERNEL):
                # The certificate found this floor not to hold, so the sizes may have a kernel.
                reason = shape_module.UNVERIFIED + reason
            report[name.split(" ")[0]].setdefault("infeasible", {})[name] = reason
        fresh, seen = [], set()
        for shape in drawn:
            size, entry = shape_module.key(shape), report[shape["stratum"]]
            entry["drawn"] += 1
            if size in seen:
                entry["duplicates"] += 1
            elif size in reserved:
                entry["reserved"] += 1
            else:
                entry["kept"] += 1
                fresh.append(dict(shape, type=label, layout=layout, sample=FRESH))
            seen.add(size)
        left = [
            dict(shape_module.to_problems([failed])[0], stratum=KNOWN_FAILING)
            for failed in failing[label, layout]
            if shape_module.outside_reason(failed, limits) is None
        ]
        counts[pair] = {FRESH: len(fresh), KNOWN_FAILING: len(left)}
        strata[pair] = report
        failing_counts[pair] = {"recorded": len(failing[label, layout]), "kept": len(left)}
        if not fresh:
            empty.append(pair)
        sizes += fresh + [
            dict(failed, type=label, layout=layout, sample=KNOWN_FAILING) for failed in left
        ]
    if empty:
        raise ChallengeError(
            f"the caps leave no fresh case for {', '.join(empty)}: nothing was drawn; raise "
            "max_mnk, max_elements or draws"
        )
    manifest = {
        "schema": SCHEMA,
        "arch": check["arch"],
        "domain": DOMAIN,
        "seed": base,
        "freeze_digest": check["digest"],
        "list_digest": check["list_digest"],
        "parameters": parameters,
        "pairs": counts,
        "sizes": len(sizes),
        "samples": {
            sample: sum(pair[sample] for pair in counts.values())
            for sample in (FRESH, KNOWN_FAILING)
        },
        "sizes_sha256": _digest(sizes),
        "reserved_sizes": len(reserved),
        # The cases of each sample by the bucket of their batch count (``shapes.batch_bucket``).
        "batch_buckets": {
            sample: shape_module.batch_buckets(s for s in sizes if s["sample"] == sample)
            for sample in (FRESH, KNOWN_FAILING)
        },
        "strata": strata,
        "known_failing_sizes": failing_counts,
        "excluded": EXCLUDED,
    }
    if doubted:
        # Only of a job with such a library. Its draws are of a domain whose floor did not
        # hold, so the sizes that floor leaves out were not drawn, and may have a kernel.
        manifest["unverified_floors"] = {
            f"{label} {layout}": reasons for (label, layout), reasons in doubted.items()
        }
    return manifest, sizes


def _stored(out):
    """``(manifest, sizes)`` of the published set as its files hold them, or None without one."""
    if not (out / "manifest.json").exists():
        return None
    try:
        manifest = json.loads((out / "manifest.json").read_text())
        sizes = json.loads((out / "sizes.json").read_text())
    except (OSError, ValueError) as error:
        raise ChallengeError(f"{STORED} is unreadable: {error}") from None
    if not isinstance(manifest, dict) or not isinstance(sizes, list):
        raise ChallengeError(f"{MANIFEST} must hold a JSON object and sizes.json a JSON array")
    return manifest, sizes


def _schemas():
    """The manifest schemas a stored set may declare, the current one and the earlier one whose
    names ``names`` knows."""
    return SCHEMA, names.earlier("sizes", {"manifest": {"schema": SCHEMA}})["manifest"]["schema"]


def _published(manifest, sizes, schema):
    """``(manifest, sizes)`` of this draw exactly as the writer of manifest ``schema`` published
    it, which is the current set itself, or the set under the earlier names (``names.earlier``)
    with the sha256 of the sizes so written."""
    if schema == SCHEMA:
        return manifest, sizes
    found = names.earlier("sizes", {"manifest": manifest, "sizes": sizes})
    return dict(found["manifest"], sizes_sha256=_digest(found["sizes"])), found["sizes"]


def _exact(document):
    """A document as canonical JSON, in which 1, 1.0 and true are three values, as in the files."""
    return json.dumps(document, sort_keys=True)


def _publish(out, manifest, sizes):
    """Publish the set as one directory rename; False if a set is already there."""
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".challenge-", dir=out.parent))
    try:
        (staging / "sizes.json").write_text(json.dumps(sizes, indent=0) + "\n")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        try:
            os.rename(staging, out)  # fails on an existing, non-empty directory
        except OSError:
            return False
        return True
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def draw(job_dir, freeze_digest=None, **parameters):
    """Publish (or verify and return) the job's challenge set, as ``{status, manifest, sizes}``.

    An existing set is returned under the current names, whichever manifest schema it was
    published under; its ``sizes_sha256`` is of the sizes as they are stored.

    Raises ChallengeError if the freeze does not verify or is not the one issued under
    ``freeze_digest`` (when the caller kept it), a library's synthesis sizes are not on
    record, the caps leave a pair without a fresh case, or an existing set is not the one
    this freeze draws with these parameters.
    """
    parameters = _parameters(parameters)
    root = Path(job_dir).resolve()
    check = freeze_module.verify(root)
    if check["status"] != "verified":
        raise ChallengeError(f"the job's freeze is {check['status']}: {check.get('detail', '')}")
    if freeze_digest not in (None, check["digest"]):
        raise ChallengeError(
            "the job directory holds another freeze, not the one issued under this freeze_digest"
        )
    out = root / DIRECTORY
    stored = _stored(out)
    if stored is not None:
        _same_request(stored[0], check, parameters)
    manifest, sizes = _compute(root, check, parameters)
    if stored is None and _publish(out, manifest, sizes):
        return {"status": "drawn", "manifest": manifest, "sizes": sizes, "dir": str(out)}
    stored = stored or _stored(out)  # a concurrent call published first
    if stored is None:
        raise ChallengeError("the evaluation sizes could not be published")
    _same_request(stored[0], check, parameters)
    if _digest(stored[1]) != stored[0].get("sizes_sha256"):
        raise ChallengeError(f"{STORED} was edited: sizes.json does not match")
    # The stored files are compared with what the writer of their schema published for this
    # draw, as canonical JSON. A name in the other schema's spelling, 11.0 for 11 or true for 1
    # is an edit, and so is anything else that differs.
    if _exact(stored) != _exact(_published(manifest, sizes, stored[0]["schema"])):
        raise ChallengeError(f"{STORED} was edited: not the set this freeze draws")
    # The current names; the sha256 stays that of the sizes as they are stored.
    held = dict(manifest, sizes_sha256=stored[0]["sizes_sha256"])
    return {"status": "existing", "manifest": held, "sizes": sizes, "dir": str(out)}


def _same_request(manifest, check, parameters):
    if manifest.get("schema") not in _schemas() or manifest.get("domain") != DOMAIN:
        raise ChallengeError(f"{MANIFEST} states another sampling protocol, or none")
    if manifest.get("freeze_digest") != check["digest"]:
        raise ChallengeError(f"{MANIFEST} states another freeze, or none")
    if manifest.get("parameters") != parameters:
        found = (
            f"are {manifest['parameters']}, not the ones given"
            if "parameters" in manifest
            else "are missing"
        )
        raise ChallengeError(
            f"the parameters in {MANIFEST} {found}; evaluation sizes are never redrawn"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.challenge",
        description="Draw (or verify) the evaluation sizes of a frozen zero-shot job; they are "
        "fixed once drawn.",
    )
    parser.add_argument("dir")
    for name, value in DEFAULTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    args = parser.parse_args(argv)
    try:
        result = draw(args.dir, **{name: getattr(args, name) for name in DEFAULTS})
    except ChallengeError as error:
        print(f"challenge: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result["manifest"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
