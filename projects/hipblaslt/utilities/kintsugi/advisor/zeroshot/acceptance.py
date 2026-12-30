# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Whether a frozen zero-shot job passes the acceptance check, which is advisory only.

Every check is ``pass``, ``fail`` or ``unavailable``, and ``unavailable`` is not a pass. Nothing
recorded earlier is taken on trust. The freeze is verified, the verdict recomputed, the
external audit validated, the plan re-derived from its own inputs (``evaluation.check_plan``)
and the results re-derived from the plan and every stored result set (``evaluation.review``),
with each of the acceptance criteria, which were registered with the plan before any
measurement, evaluated on the measurements. A job passes only if the kernel selection of each
side was replayed and agrees with what ran (``kernel_match``, ``baseline_kernel_match``).
Criteria that cannot be evaluated, bench flags that were not validated and a registered
dataset not shown to have been withheld from the build all keep a job from passing. So does a
plan that leaves a run-time condition of a library without timing cases. The check changes
nothing and installs nothing.

A caller that kept what was issued passes it in. That is the freeze digest of the build, the
plan's sha256 and the sha256 a record call returned. A directory that holds another freeze, another
plan or a changed history of result sets then fails, however consistent it is in itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ...schema import decode
from . import attest, driver
from . import evaluation as evaluation_module
from . import freeze as freeze_module
from . import names, records

SCHEMA = "kintsugi.acceptance-check/1"
# The checks that need a verified freeze, in the order the record lists them.
AFTER_FREEZE = (
    "verdict",
    "problem_type_coverage",
    "external_audit",
    "plan",
    "bench_flags",
    "results",
    "kernel_match",
    "baseline_kernel_match",
    "acceptance_criteria",
    "device_profile",
)


def _entry(status, detail=""):
    """What the record holds of one check."""
    return {"status": status, "detail": str(detail)[:2000]}


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _uncovered(plan):
    """Why a plan's condition coverage is incomplete (empty when every planned condition of
    every covered library has timing cases)."""
    catalog = plan.get("conditions") or {}
    if catalog.get("status") == "unavailable" or "libraries" not in catalog:
        return [f"no condition catalog: {catalog.get('reason', 'absent')}"]
    return [
        f"{library['type']} {library['layout']}: {row['condition']} has no timing case"
        for library in catalog["libraries"]
        for row in library["conditions"]
        if row["status"] == "planned" and not row.get("cases")
    ]


def _summary(path):
    """``(document, problem)`` of the stored summary, read as strictly as the result sets. Both
    are None if there is none. If it repeats a JSON field or is not JSON, the document is None
    and the problem says why."""
    try:
        return decode(path.read_bytes()), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError, RecursionError) as error:
        return None, f"{type(error).__name__}: {error}"[:200]


def _plan_checks(root, frozen, plan_sha256):
    """The stored plan if it holds, and the plan and bench-flags checks, as ``(plan, checks)``."""
    try:
        plan, _ = evaluation_module.check_plan(root, frozen, plan_sha256)
    except evaluation_module.EvaluationError as error:
        status = "unavailable" if str(error).startswith("no evaluation plan") else "fail"
        return None, {
            "plan": _entry(status, error),
            "bench_flags": _entry("unavailable", "no plan"),
        }
    if plan.get("label") != evaluation_module.ACCEPTANCE:
        why = "; ".join(plan.get("diagnostic_reasons") or [])
        found = _entry(
            "fail", "a diagnostic plan cannot count for acceptance" + (": " + why) * bool(why)
        )
    elif _uncovered(plan):
        found = _entry("fail", "; ".join(_uncovered(plan)))
    elif not plan.get("acceptance_criteria"):
        found = _entry("fail", "no acceptance criteria were registered with the plan")
    else:
        found = _entry("pass", f"acceptance criteria {plan['acceptance_criteria']['sha256'][:12]}")
    # A changed methodology does not fail the check; the detail says which one the plan was
    # made with.
    found["detail"] += f"; methodology: {plan['methodology']['source']}"
    flags = _entry(
        "pass" if plan.get("flags_validated") is True else "unavailable",
        plan.get("flags_detail") or "",
    )
    return plan, {"plan": found, "bench_flags": flags}


def _result_checks(root, plan_sha256, result_set_sha256):
    """The results, kernel-match and acceptance-criteria checks, from a fresh
    ``evaluation.review``."""
    every = ("results", "kernel_match", "baseline_kernel_match", "acceptance_criteria")
    try:
        results = evaluation_module.review(
            root, plan_sha256=plan_sha256, result_set_sha256=result_set_sha256
        )
    except evaluation_module.EvaluationError as error:
        missing = str(error).startswith(("no recorded results", "no evaluation plan"))
        return {name: _entry("unavailable" if missing else "fail", error) for name in every}
    checks = {}
    stored, problem = _summary(root / evaluation_module.DIRECTORY / "results.json")
    if problem:
        checks["results"] = _entry("fail", f"results.json is unreadable: {problem}")
    elif not evaluation_module.same_summary(root, stored, results):
        checks["results"] = _entry(
            "fail", "results.json is not what the plan and the stored result sets produce"
        )
    else:
        checks["results"] = _entry(
            "pass" if results["status"] == evaluation_module.PASSED else "fail",
            "; ".join(results["reasons"]),
        )
    parity = results["kernel_match"]
    checks["kernel_match"] = _entry(
        {"ok": "pass", "mismatch": "fail"}.get(parity.get("status"), "unavailable"),
        parity.get("reason") or f"{parity.get('agree')}/{parity.get('cases')} agree",
    )
    baseline = results["baseline_kernel_match"]
    checks["baseline_kernel_match"] = _entry(
        {"ok": "pass", "mismatch": "fail"}.get(baseline.get("status"), "unavailable"),
        baseline.get("reason") or f"{baseline.get('agree')}/{baseline.get('cases')} agree",
    )
    criteria = results["speedup"]["criteria"]
    if criteria is None:
        checks["acceptance_criteria"] = _entry("unavailable", "no acceptance criteria to evaluate")
    else:
        states = {item["status"] for item in criteria.values()}
        checks["acceptance_criteria"] = _entry(
            "fail" if "fail" in states else "unavailable" if "unavailable" in states else "pass",
            "; ".join(
                f"{name} {item['status']}: measured {item['measured']}, required {item['required']}"
                for name, item in criteria.items()
            ),
        )
    return checks


def profile_check(profile, kernel_match_passed):
    """The device-profile check, from the profile a job recorded (``scoring.runtime_profile``).

    Only a ``matches_runtime`` profile, built from device properties as the runtime builds
    it, claims to be the runtime's and passes this check by itself. Any other status
    (``nominal``, ``unknown``) passes once the kernel match passed and is unavailable until
    then. The kernel match is a check of its own (``kernel_match``), and a job needs it to pass
    whatever the profile.
    """
    status = profile.get("status") or "unknown"
    if status == "matches_runtime":
        return _entry("pass", profile.get("source", ""))
    if kernel_match_passed:
        return _entry("pass", f"{status} profile; the kernel match passed")
    return _entry(
        "unavailable",
        f"{status} profile does not claim to be the runtime's and the kernel match did not pass",
    )


def check(job_dir, plan_sha256=None, *, freeze_digest=None, result_set_sha256=None):
    """The advisory check of a frozen job. What the caller kept is held against the directory.
    That is ``freeze_digest`` (the digest the build issued), ``plan_sha256`` (the plan's sha256) and
    ``result_set_sha256`` (what a record call returned). A freeze, a plan or a history of
    result sets that is not the one issued under them fails."""
    root = Path(job_dir).resolve()
    checks = {}
    frozen = freeze_module.verify(root)
    if frozen["status"] == "verified" and freeze_digest not in (None, frozen["digest"]):
        frozen = {"status": "mismatch", "detail": "not the freeze the job's build issued"}
    checks["freeze"] = _entry(
        "pass" if frozen["status"] == "verified" else "fail",
        frozen.get("detail") or frozen["status"],
    )
    job = _read(root / freeze_module.JOB) if frozen["status"] == "verified" else None
    job = names.current("job", job)
    if job is None:
        checks.update({name: _entry("unavailable", "no verified freeze") for name in AFTER_FREEZE})
    else:
        verdict = driver.verdict(dict(job, freeze={"status": "frozen"}))
        checks["verdict"] = _entry(
            "pass" if verdict["status"] == "checks_passed" else "fail",
            "; ".join(verdict["reasons"]),
        )
        coverage = job.get("coverage") or {}
        checks["problem_type_coverage"] = _entry(
            "pass" if coverage.get("passes") is True else "fail",
            "; ".join(coverage.get("reasons") or []),
        )
        # ``load`` reviews the kept trace again; a record it refuses contradicts the evidence.
        audit = attest.load(root, frozen["digest"])
        states = {"clean": "pass", "violations": "fail", "refused": "fail"}
        checks["external_audit"] = _entry(
            states.get(audit.get("status"), "unavailable"),
            audit.get("reason") or audit.get("status", ""),
        )
        # One view of the plan, the result sets and their summary. A call that writes them waits.
        with records.locked(root, shared=True):
            plan, found = _plan_checks(root, frozen, plan_sha256)
            checks.update(found)
            checks.update(_result_checks(root, plan_sha256, result_set_sha256))
        profile = (((job.get("provenance") or {}).get("scorer") or {}).get("probe") or {}).get(
            "device_profile"
        ) or {}
        checks["device_profile"] = profile_check(
            profile, checks["kernel_match"]["status"] == "pass"
        )
        dataset = (plan or {}).get("dataset")
        if dataset:
            # Registering a dataset claims the build never read it, and the claim has to be proven.
            checks["dataset"] = _entry(
                "pass" if dataset.get("withheld_from_build") == "proven" else "fail",
                f"{dataset.get('withheld_from_build')}: {dataset.get('detail')}; "
                f"{dataset.get('use')}",
            )
    not_passed = [name for name, entry in checks.items() if entry["status"] != "pass"]
    return {
        "schema": SCHEMA,
        "passes": not not_passed,
        "not_passed": not_passed,
        "checks": checks,
        "advisory": "this check changes nothing and installs nothing",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.acceptance",
        description="Advisory acceptance check of a frozen zero-shot job (exit 0 if it passes).",
    )
    parser.add_argument("dir")
    parser.add_argument("--plan-sha256", help="the sha256 the plan command printed")
    parser.add_argument("--result-set-sha256", help="the digest a record command printed")
    args = parser.parse_args(argv)
    result = check(args.dir, args.plan_sha256, result_set_sha256=args.result_set_sha256)
    print(json.dumps(result, indent=1))
    return 0 if result["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
