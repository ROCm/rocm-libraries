# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A zero-shot job in real spawned processes with a stub generator, and the comparison of two
such jobs.

Use ``install`` then ``build``; compare runs with ``comparable``. The stub runs in spawned
processes, so tests steer it through ``STUB_ENV``, which they inherit (``steer`` sets it):

- ``failures`` is ``{"label layout": how}``. ``raise`` and ``die`` fail the library's worker
  before it publishes, ``die-published`` ends it right after it published, ``derive-raise``
  and ``derive-die`` fail one derivation of the library.
- ``helpers`` is the number of processes that derive beside each library's worker. With
  helpers, a failing derivation fails in a helper process, not in the worker.

Everything here must stay importable by a spawned process.
"""

import contextlib
import hashlib
import json
import multiprocessing
import os
import random
import time
import types
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from kintsugi.advisor import library as advisor_library
from kintsugi.advisor.zeroshot import driver, freeze
from kintsugi.advisor.zeroshot import oracle as oracle_module
from kintsugi.advisor.zeroshot import stages as stages_module
from kintsugi.advisor.zeroshot import synth

from . import zeroshot_fakes

ARCH = "gfx1201"
REAL_WORKER = driver._worker
STUB_ENV = "KINTSUGI_TEST_STUB"  # JSON: {"helpers": count, "failures": {"label layout": how}}
REFUSE_ALL = "refused"  # a label whose every candidate the stub refuses
DIE, RAISE = 97, 98  # values of ``a`` that end the deriving process, or raise in it
DELAY_S = 0.002
# The first library waits for the last one, so that with enough workers it finishes after it.
WAITS = {("a", "NN"): ("b", "TT")}
WAIT_S = 3.0


class HelperDied(RuntimeError):
    """A process deriving for a library ended without an answer."""


class StubOracle(oracle_module.Oracle):
    """An Oracle whose generator is a rule on the parameters ``{"a", "b", "pad"}``.

    Refused when ``a * b`` is a multiple of 7; refused in code generation when ``a + b`` is a
    multiple of 11; else legal with the state ``{"a", "b"}``, so candidates that differ only in
    ``pad`` share a digest. ``a`` of ``DIE`` ends the process, ``RAISE`` raises. Each
    derivation sleeps a few milliseconds that depend on the candidate, so that work spread over
    processes finishes out of order.
    """

    def _generator(self):
        return contextlib.nullcontext()

    def _setup(self):
        self.problem = types.SimpleNamespace(state=dict(self.requested_type))
        self.problem_name = "Stub_" + "_".join(str(v) for v in self.requested_type.values())
        self.constants = {}
        self.isa = (0, 0, 0)
        self.facts = {"isa": [0, 0, 0], "stub": True}

    def _derive(self, genome):
        self.derived += 1
        a, b, pad = genome["a"], genome["b"], genome.get("pad", 0)
        time.sleep(DELAY_S * ((a * 31 + b * 17 + pad * 13) % 5))
        if a == DIE:
            os._exit(70)
        if a == RAISE:
            raise RuntimeError("stub: the derivation failed")
        if (a * b) % 7 == 0:
            return oracle_module.Certificate(genome, False, [f"stub: a*b={a * b} divides by 7"])
        self.codegens += 1
        if (a + b) % 11 == 0:
            return oracle_module.Certificate(genome, False, [f"codegen: stub: a+b={a + b}"])
        state = {"a": a, "b": b}
        digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        return oracle_module.Certificate(genome, True, [], state, None, digest)


_IN_HELPER = {}


def _helper_derive(arch, ptype, genome):
    """One derivation in a helper process, by the stub oracle that process keeps."""
    key = (arch, oracle_module.genome_key(ptype))
    if key not in _IN_HELPER:
        _IN_HELPER[key] = StubOracle(arch, ptype)
    return _IN_HELPER[key]._derive(genome)


class HelperStubOracle(StubOracle):
    """A StubOracle that derives in ``helpers`` spawned processes (``start``), or in this one
    when ``helpers`` is 0.

    The owner keeps the cache and the counters. Each distinct uncached candidate of a batch is
    sent once, and the answers are placed by position, never by completion order. A helper
    that raises fails the batch with its exception, as in process; one that dies fails it with
    HelperDied. The stub opens no file, so its helpers run without a guard.
    """

    pool = None

    def start(self, helpers):
        if helpers:
            context = multiprocessing.get_context("spawn")
            self.pool = ProcessPoolExecutor(max_workers=helpers, mp_context=context)
        return self

    def stop(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def derive_many(self, genomes):
        if self.pool is None:
            return super().derive_many(genomes)
        keys = [oracle_module.genome_key(genome) for genome in genomes]
        missing = {}
        for key, genome in zip(keys, genomes):
            if key not in self.cache:
                missing.setdefault(key, genome)
        sent = [
            self.pool.submit(_helper_derive, self.arch, self.requested_type, genome)
            for genome in missing.values()
        ]
        for key, future in zip(missing, sent):
            try:
                self.cache[key] = future.result()
            except BrokenProcessPool:
                raise HelperDied("a process deriving for this library died") from None
            self.derived += 1
        return [self.cache[key] for key in keys]


def score(state):
    """The stub's utility of a kernel, which has few values, so kernels tie."""
    return (state["a"] * state["b"]) % 5


def stub_batches(seed=1, batches=6, size=24):
    """Batches of parameters with duplicate requests within and across batches, ties on the
    digest (``pad``), refusals before and during code generation, and nothing that fails."""
    rng = random.Random(seed)
    out, seen = [], []
    for _ in range(batches):
        batch = []
        while len(batch) < size:
            choice = rng.random()
            if seen and choice < 0.15:
                batch.append(dict(rng.choice(seen)))  # requested again
            elif seen and choice < 0.3:
                batch.append(dict(rng.choice(seen), pad=rng.randint(1, 3)))  # same digest
            else:
                item = {"a": rng.randint(1, 30), "b": rng.randint(1, 30), "pad": 0}
                batch.append(item)
                seen.append(item)
        out.append(batch)
    return out


def derivation_record(oracle, batches):
    """What synthesis keeps from deriving ``batches`` in order with ``oracle``. That is, per
    request the verdict, reasons and digest; the row of each digest (its first legal genome);
    refusals per reason, counted per request; and the oracle's count of distinct derivations."""
    rows, refusals, requests = {}, {}, []
    for batch in batches:
        for genome, certificate in zip(batch, oracle.derive_many(batch)):
            requests.append([certificate.legal, list(certificate.reasons), certificate.digest])
            if not certificate.legal:
                refusals[certificate.reasons[0]] = refusals.get(certificate.reasons[0], 0) + 1
            elif certificate.digest not in rows:
                rows[certificate.digest] = [len(rows), oracle_module.genome_key(genome)]
    return {"requests": requests, "rows": rows, "refusals": refusals, "derived": oracle.derived}


def steer(monkeypatch, helpers=0, failures=None):
    """Set ``STUB_ENV`` for the stub processes started after this."""
    monkeypatch.setenv(STUB_ENV, json.dumps({"helpers": helpers, "failures": failures or {}}))


def steering():
    """``(helpers, {(label, layout): how})`` from ``STUB_ENV``."""
    found = json.loads(os.environ.get(STUB_ENV) or "{}")
    failures = {tuple(task.rsplit(" ", 1)): how for task, how in found.get("failures", {}).items()}
    return found.get("helpers", 0), failures


def synthesize(
    arch,
    label,
    layout,
    out_dir,
    *,
    progress=print,
    limits=None,
    seed=20261225,
    generations=40,
    offspring=48,
    taken_uids=(),
    always_on=None,
    stages=None,
):
    """A stub library with ``synth.synthesize``'s signature and record fields."""
    stages = stages or stages_module.Stages()
    stages.lap("setup")
    oracle = HelperStubOracle(arch, {"label": label, "layout": layout})
    oracle.start(steering()[0])
    try:
        return _synthesize(
            oracle, arch, label, layout, out_dir, limits, seed, generations, offspring, stages
        )
    finally:
        oracle.stop()


def _synthesize(oracle, arch, label, layout, out_dir, limits, seed, generations, offspring, stages):
    started = time.monotonic()
    rng = random.Random(f"{seed}/{label}/{layout}")
    # Libraries take different times, so that a pool finishes them out of submission order.
    time.sleep(0.1 * (sum(map(ord, label + layout)) % 4))
    marker = str(Path(out_dir).parent / ".stub-finished-{}-{}")
    if (label, layout) in WAITS:
        awaited = Path(marker.format(*WAITS[label, layout]))
        deadline = time.monotonic() + WAIT_S
        while not awaited.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
    stages.counting(lambda: {"derivations": oracle.derived})
    kernels, index, refusals = [], {}, {}

    def add(genomes):
        rows = []
        for genome, certificate in zip(genomes, oracle.derive_many(genomes)):
            if not certificate.legal:
                reason = certificate.reasons[0]
                refusals[reason] = refusals.get(reason, 0) + 1
                continue
            if certificate.digest not in index:  # the first genome of a digest is kept
                index[certificate.digest] = len(kernels)
                kernels.append((certificate, genome))
            rows.append(index[certificate.digest])
        return sorted(set(rows))

    stages.lap("seeds")
    if label == REFUSE_ALL:
        seeds = [{"a": 7, "b": b, "pad": 0} for b in range(1, 9)]
    else:
        seeds = [g for batch in stub_batches(rng.randint(0, 1 << 30), 1, 24) for g in batch]
    add(seeds)
    record = {
        "schema": synth.SCHEMA,
        "arch": arch,
        "type": label,
        "layout": layout,
        "problem_type": oracle.problem_name,
        "limits": dict(synth.DEFAULT_LIMITS, **(limits or {})),
        "search": {"seed": seed, "generations": generations, "offspring": offspring},
        "starting_kernels_legal": len(kernels),
        "starting_kernels_refused": sum(refusals.values()),
    }
    how = steering()[1].get((label, layout))
    if how == "die":
        os._exit(70)
    if how == "raise":
        raise RuntimeError("stub: the library failed")
    if not kernels:
        record.update(outcome="failed", reason="the stub refused every seed", refusals=refusals)
        stages.close()
        record["timing"] = stages.record()
        return record
    stages.lap("search")
    poison = {"derive-die": DIE, "derive-raise": RAISE}.get(how)
    for generation in range(min(generations, 3)):
        elites = sorted(range(len(kernels)), key=lambda k: (-score(kernels[k][0].state), k))[:4]
        parents = [kernels[k][1] for k in elites]
        children = [
            dict(rng.choice(parents), b=rng.randint(1, 30), pad=rng.randint(0, 1))
            for _ in range(min(offspring, 12))
        ]
        if poison is not None and generation == 1:
            children[5] = dict(children[5], a=poison)
        add(children)
    chosen = sorted(range(len(kernels)), key=lambda k: (-score(kernels[k][0].state), k))[:4]
    stages.lap("write")
    uids = [f"stub-{os.urandom(6).hex()}" for _ in chosen]  # fresh, as a real writer's are
    text = f"ArchitectureName: {arch}\nSolutions:\n" + "".join(
        f"- {{SolutionUID: {uid!r}, a: {kernels[k][0].state['a']}, "
        f"b: {kernels[k][0].state['b']}}}\n"
        for uid, k in zip(uids, chosen)
    )
    target = Path(out_dir) / f"{arch}_{oracle.problem_name}.yaml"
    sha = advisor_library.publish(target, text.encode())
    if how == "die-published":
        os._exit(70)
    Path(marker.format(label, layout)).write_text("")
    record.update(
        outcome="built",
        logic_file=str(target),
        loader_check={"status": "accepted", "sha256": sha},
        selection_check={"passes": True, "reasons": []},
        kernel_count=len(chosen),
        kernels=[
            {
                "certificate_sha256": kernels[k][0].digest,
                "searched_parameters": kernels[k][1],
                "solution_uid": uid,
            }
            for uid, k in zip(uids, chosen)
        ],
        refusals_top=dict(sorted(refusals.items(), key=lambda item: (-item[1], item[0]))),
        generator_derivations=oracle.derived,
        elapsed_s=round(time.monotonic() - started, 2),
    )
    stages.close()
    record["timing"] = stages.record()
    return record


def worker(arch, label, layout, out_dir, deny, options):
    """``driver._worker`` with the stub synthesis, in the process that runs it."""
    synth.synthesize = synthesize
    return REAL_WORKER(arch, label, layout, out_dir, deny, options)


def install(monkeypatch, labels):
    """``driver.build_all`` over ``labels`` (4 layouts each) with real spawned processes."""
    zeroshot_fakes.install(monkeypatch, labels=labels, arch=ARCH)
    monkeypatch.setattr(driver, "ProcessPoolExecutor", ProcessPoolExecutor)
    monkeypatch.setattr(driver, "_worker", worker)


def build(directory, workers, completions=None):
    """One job; ``completions`` collects the order in which libraries finished."""

    def progress(message):
        if completions is not None and message.startswith("["):
            completions.append(" ".join(message.split(":")[0].split(" ")[1:]))

    return driver.build_all(
        ARCH,
        directory,
        workers=workers,
        progress=progress,
        attestation=lambda: {"status": "guarded", "violations": 0},
    )


# --- comparison ----------------------------------------------------------------------------

# What may differ between two runs of one request, by where it is. These are times, process
# details, and solution UIDs with the hashes computed over bytes that hold them. "*" is any key
# or index.
VOLATILE = (
    ("*", "elapsed_s"),
    ("*", "file_read_audit", "pid"),
    ("*", "file_read_audit", "distinct_paths"),
    ("*", "kernels", "*", "solution_uid"),
    ("*", "loader_check", "sha256"),  # of the logic file, which holds the UIDs
    ("result", "written", "*"),  # of records, audits and logic files (UIDs, times, pids)
    ("result", "freeze", "digest"),
    ("result", "freeze", "list_digest"),
    ("zero-shot-job.json", "written", "*"),
    ("freeze.json", "frozen_at"),
    ("freeze.json", "list_digest"),
    ("freeze.json", "job_record", "sha256"),  # the job record holds times
    ("freeze.json", "records", "*"),  # of records and audits (UIDs, times, pids)
    ("freeze.json", "published", "*", "sha256"),
    ("freeze.json", "published", "*", "record_sha256"),
    ("freeze.json", "published", "*", "audit_sha256"),
    ("freeze.json", "published", "*", "solution_uids"),
)
# What follows the worker count, masked only between runs that differ in it.
WORKER_COUNT = (
    ("result", "workers"),
    ("result", "cpu_budget"),  # the slots and their caps
    ("zero-shot-job.json", "workers"),
    ("zero-shot-job.json", "cpu_budget"),
)
# What a stage of a ``kintsugi.stages/1`` record measures, and what the record holds of the
# machine and of the process that made it. Everything else in it is a fact of the run.
MEASURED = (
    "wall_s",
    "cpu_s",
    "thread_cpu_s",
    "children_cpu_s",
    "peak_rss_mb",
    "children_peak_rss_mb",
    "processes_started",
)
ENVIRONMENT = ("cpus", "discovery", "to_verdict_s")


def stage_facts(timing, without=()):
    """A stage record (a library's or a job's ``timing``) as it must agree between two runs.
    It keeps the stages in order with their names, workers, facts (round, libraries, trials)
    and counter changes (derivations, scorer calls), and the same of the total. Only
    ``MEASURED`` and ``ENVIRONMENT`` are left out. ``without`` names stage keys the compared
    runs differ in by their request (``workers`` between worker counts)."""
    dropped = (*MEASURED, *without)

    def facts(entry):
        return {name: value for name, value in entry.items() if name not in dropped}

    found = {name: value for name, value in timing.items() if name not in ENVIRONMENT}
    found["stages"] = [facts(stage) for stage in timing["stages"]]
    found["total"] = facts(timing["total"])
    return found


def _volatile(path, patterns):
    for pattern in patterns:
        head, tail = pattern[0], pattern[1:]
        if head == "*":
            if len(path) > len(tail) and _matches(path[-len(tail) :], tail):
                return True
        elif len(path) == len(pattern) and _matches(path, pattern):
            return True
    return False


def _matches(path, pattern):
    return all(want in ("*", have) for have, want in zip(path, pattern))


def _masked(value, root, path, patterns=VOLATILE):
    if _volatile(path, patterns):
        return "<volatile>"
    if path[-1] == "timing" and isinstance(value, dict) and "stages" in value:
        # the facts of a stage record are compared, what it measures is not
        facts = stage_facts(value)
        # across worker counts, only the pool of the job's synthesis stage may differ
        if ("result", "workers") in patterns and path[0] in ("result", "zero-shot-job.json"):
            for stage in facts["stages"]:
                if stage["stage"] == "synthesis":
                    del stage["workers"]
        return facts
    if isinstance(value, dict):
        return {key: _masked(item, root, (*path, key), patterns) for key, item in value.items()}
    if isinstance(value, list):
        return [_masked(item, root, (*path, i), patterns) for i, item in enumerate(value)]
    if isinstance(value, str):
        if len(path) > 1 and path[-2] == "log":  # of "  12.3s message", the message only
            return value.split("s ", 1)[-1]
        return value.replace(root, "<out>")
    return value


def _bound_uids(root):
    """Check, before anything is masked, that the job's solution UIDs are distinct across all
    its libraries, that each record lists exactly its logic file's, and that the freeze binds
    each published file to the same list."""
    seen = {}
    for path in sorted(root.glob("*/record_*.json")):
        record = json.loads(path.read_text())
        if not record.get("logic_file"):
            continue
        listed = [kernel["solution_uid"] for kernel in record["kernels"]]
        logic = Path(record["logic_file"])
        if not logic.is_file():  # withdrawn by the driver after a missing or failed audit
            logic = root / "withdrawn-audit" / logic.name
        in_file = freeze._solution_uids(logic)  # parsed as the freeze does, in any YAML style
        assert listed == in_file, f"{path}: the record's UIDs are not its logic file's"
        for uid in listed:
            assert uid not in seen, f"solution UID {uid} is in {seen[uid]} and {path}"
            seen[uid] = path
    if (root / "freeze.json").is_file():
        frozen = json.loads((root / "freeze.json").read_text())
        for item in frozen["published"]:
            record = json.loads((root / item["record"]).read_text())
            listed = [kernel["solution_uid"] for kernel in record["kernels"]]
            assert item["solution_uids"] == listed, f"{item['file']}: freeze UIDs differ"


def masked_logic(path):
    """The text of a logic file with ``<volatile>`` in place of the text of each solution's
    SolutionUID, found by the position of its value in the YAML source. Everything around it
    stays and is compared, including quotes, a tag, and a UID anywhere else in the file (another
    key, a comment). AssertionError when two solutions hold one UID, or when a UID is not written
    where its key is (an alias)."""
    import yaml

    text = Path(path).read_text()
    document = yaml.compose(text, Loader=yaml.SafeLoader)
    fields = [
        (name, value)
        for key, solutions in document.value
        if key.value == "Solutions"
        for solution in solutions.value
        for name, value in solution.value
        if name.value == "SolutionUID"
    ]
    uids = freeze._solution_uids(path)  # typed, as the freeze reads them, so 7 is not "7"
    assert len(fields) == len(uids), f"{path}: a solution without a UID"
    for uid in uids:
        assert uids.count(uid) == 1, f"{path}: SolutionUID {uid} is the value of 2 fields"
    for name, value in reversed(fields):
        start, end = value.start_mark.index, value.end_mark.index
        written = text[start:end]  # the scalar with its quotes and tag
        assert (
            start >= name.end_mark.index and written.count(value.value) == 1
        ), f"{path}: SolutionUID {value.value} is not written as a plain value of its key"
        text = text[:start] + written.replace(value.value, "<volatile>") + text[end:]
    return text


def comparable(result, across_workers=False):
    """The job's result, records, freeze and files as they must agree between two runs of one
    request. Only ``VOLATILE`` is masked, and paths are relative to the job. Between runs of
    different worker counts (``across_workers``) ``WORKER_COUNT`` is masked too. AssertionError
    if the job's solution UIDs are not distinct and bound to their files (``_bound_uids``)."""
    root = Path(result["out_dir"])
    _bound_uids(root)
    patterns = VOLATILE + (WORKER_COUNT if across_workers else ())
    found = {"result": _masked(result, str(root), ("result",), patterns)}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_dir() or name.startswith(("audit/", ".stub-finished-")):
            continue
        if path.suffix == ".json":
            found[name] = _masked(json.loads(path.read_text()), str(root), (name,), patterns)
        elif path.suffix in (".yaml", ".yml"):
            found[name] = masked_logic(path)
        elif name not in ("FROZEN", "libraries.sha256"):  # hashes over the UIDs
            found[name] = path.read_text()
    found["audits"] = sorted(p.name for p in (root / "audit").glob("*.json"))
    return found
