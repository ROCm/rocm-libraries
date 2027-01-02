# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Report both Kintsugi trees from the fresh pytest-cov database of run-tests.sh."""

import json
import os
import sys
from pathlib import Path


def inventory(utility, generator):
    """The files of both Kintsugi trees that the coverage total counts.

    Tests are left out at any depth. The utility's own ``docs`` directory is left out too.
    It holds the Sphinx project of the generated reference, which is not installed with the
    package.
    """
    found = []
    for root in (utility, generator):
        for path in root.rglob("*.py"):
            parts = path.relative_to(root).parts
            if "tests" not in parts and not (root == utility and parts[0] == "docs"):
                found.append(str(path))
    found.append(str(utility / "hipblaslt-kintsugi"))
    return found


def main(mode):
    import coverage

    utility = Path(__file__).resolve().parents[1]
    generator = utility.parents[1] / "tensilelite/tensilelite/Kintsugi"
    # Explicit sources keep a never-imported module and the extensionless launcher in the total.
    sources = inventory(utility, generator)
    data = Path(os.environ["COVERAGE_FILE"])
    report = Path(os.environ.get("KINTSUGI_COVERAGE_JSON", data.with_suffix(".json")))
    cov = coverage.Coverage(data_file=str(data), branch=True, config_file=False)
    cov.load()
    cov.report(morfs=sources, show_missing=True, precision=2)
    cov.json_report(morfs=sources, outfile=str(report))
    result = json.loads(report.read_text())
    if not result["meta"]["branch_coverage"] or len(result["files"]) != len(sources):
        raise SystemExit("Expected branch coverage for every Kintsugi Python source")
    # The same report as Cobertura XML, which Codecov reads. Its file names are relative
    # to the directory this runs in, so the two trees keep their own paths.
    if os.environ.get("KINTSUGI_COVERAGE_XML"):
        cov.xml_report(morfs=sources, outfile=os.environ["KINTSUGI_COVERAGE_XML"])
    check_totals(result["totals"], mode)


def check_totals(counts, mode):
    """Only a complete run of both suites has a coverage requirement."""
    failed = []
    for label, key in (("lines", "num_statements"), ("branches", "num_branches")):
        hits, total = counts[f"covered_{label}"], counts[key]
        print(f"{mode} {label}: {hits} of {total} ({100 * hits / total:.4f}%)")
        if mode == "full" and 100 * hits <= 95 * total:
            failed.append(label)
    if failed:
        raise SystemExit(f"Coverage must exceed 95% for {' and '.join(failed)}")


if __name__ == "__main__":
    main(sys.argv[1])
