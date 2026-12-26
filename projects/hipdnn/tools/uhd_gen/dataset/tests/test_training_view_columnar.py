# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The store's training view and row reads, against the row-at-a-time build they replaced.

`_reference_*` below is that build, as it stood: every stored row a dict, every cell through
`_native`. The store reads only the columns that decide and takes the kept rows from the frame
whole; both must give the same rows, the same summary, the same `training.parquet` bytes and
the same errors. The reference is frozen as it was before the store read by column: an intended
change to the selection rules (the tie, the record filter, a message) is made here too.
"""

from __future__ import annotations

import io
import json
import math
import random
from collections import Counter

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("pyarrow")

from uhd_gen.dataset import store  # noqa: E402
from uhd_gen.dataset.training_table import (  # noqa: E402
    BEST_STATISTIC,
    DECISION_FIELDS,
    PUBLISHED_PREFIX,
    best_per_shape,
    measurement_error,
    measurement_key,
)
from uhd_gen.immediate import binding_identity  # noqa: E402

# ---------------------------------------------------------------------------------------------
# The reference: the row-at-a-time build
# ---------------------------------------------------------------------------------------------


def _native(value):
    if value is None or isinstance(value, (str, bytes, bool, list, dict)):
        return value
    try:
        return None if pd.isna(value) else value
    except (TypeError, ValueError):
        return value


def _reference_read(path):
    frame = pd.read_parquet(path)
    return [
        {key: _native(value) for key, value in record.items()}
        for record in frame.to_dict(orient="records")
    ]


def _reference_measurements(rows, chosen, sources):
    order = {c["contribution_id"]: index for index, c in enumerate(chosen)}
    columns = {c["contribution_id"]: c.get("columns") for c in chosen}
    buckets: dict = {}
    for row in rows:
        identity = row["contribution_id"]
        if identity not in order:
            continue
        kept = columns[identity] and columns[identity].get(str(row["source"]))
        record = {
            key: value
            for key, value in row.items()
            if key not in store.BOOKKEEPING
            and (key in kept if kept else value is not None)
        }
        buckets.setdefault((row["source"], order[identity]), []).append((record, row))
    measured = {}
    for source in sources:
        key = None if source is None else str(source)
        measured[source] = [
            ((index, str(record["device"])), record, row)
            for index in range(len(chosen))
            for record, row in buckets.get((key, index), [])
        ]
    return measured


def _reference_best_per_shape(measured):
    best: dict = {}
    binding: dict = {}
    excluded: Counter = Counter()
    usable = 0
    for index, (_, row) in enumerate(measured):
        key = measurement_key(row)
        current = row.get("binding")
        if current is not None:
            current = binding_identity(
                json.loads(current) if isinstance(current, str) else current
            )
        if binding.setdefault(key, current) != current:
            raise ValueError(
                f"{key[0]} on {key[1]} was measured under two engine bindings; "
                "the selector or descriptor provenance changed between measurements"
            )
        reason = measurement_error(row)
        if reason is not None:
            excluded[reason] += 1
            continue
        usable += 1
        time = float(row[BEST_STATISTIC])
        held = best.get(key)
        if held is None or time <= held[0]:
            best[key] = (time, index)
    kept = sorted(index for _, index in best.values())
    return kept, usable - len(kept), dict(excluded)


def _reference_training_view(manifest, frame):
    chosen = store.training_contributions(manifest)
    sources = sorted(
        {source for c in chosen for source in c.get("sources") or [None]},
        key=lambda source: "" if source is None else str(source),
    )
    rows = [] if frame is None else frame.to_dict(orient="records")
    rows = [{key: _native(value) for key, value in row.items()} for row in rows]
    kept, summary = [], {}
    try:
        for source, measured in _reference_measurements(rows, chosen, sources).items():
            indices, superseded, excluded = _reference_best_per_shape(
                [(session, record) for session, record, _ in measured]
            )
            kept.extend(measured[index][2] for index in indices)
            summary[str(source)] = {
                "rows": len(indices),
                "superseded": superseded,
                "excluded": excluded,
            }
    except ValueError as error:
        raise store.DatasetError(str(error)) from None
    return pd.DataFrame(kept), {
        "file": store.TRAINING_FILE,
        "contributions": [c["contribution_id"] for c in chosen],
        "sources": summary,
    }


# ---------------------------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------------------------


def _canon(value):
    """`value` with its types spelled out, so a numpy scalar, a NaN and a None all differ, and
    array cells compare."""
    if isinstance(value, dict):
        return ("dict", [(key, _canon(item)) for key, item in value.items()])
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_canon(item) for item in value])
    if isinstance(value, np.ndarray):
        return ("ndarray", str(value.dtype), [_canon(item) for item in value.tolist()])
    if isinstance(value, float) and math.isnan(value):
        return (type(value).__name__, "nan")
    return (type(value).__name__, repr(value))


def _parquet(frame):
    """The bytes the store writes for `frame`, or why it cannot."""
    target = io.BytesIO()
    try:
        frame.to_parquet(target, index=False)
    except Exception as error:  # pyarrow refuses a column whose cells disagree on type
        return type(error).__name__
    return target.getvalue()


def _outcome(build, manifest, frame):
    try:
        return build(manifest, frame)
    except Exception as error:
        return ("raised", type(error), str(error))


def _assert_same(actual, expected):
    if isinstance(expected[0], str) or isinstance(actual[0], str):
        assert actual == expected
        return
    (view, summary), (want, want_summary) = actual, expected
    assert summary == want_summary
    assert view.columns.tolist() == want.columns.tolist()
    assert [str(dtype) for dtype in view.dtypes] == [str(d) for d in want.dtypes]
    assert _canon(view.to_dict(orient="records")) == _canon(
        want.to_dict(orient="records")
    )
    assert _parquet(view) == _parquet(want)


# ---------------------------------------------------------------------------------------------
# Generated datasets
# ---------------------------------------------------------------------------------------------

#: Mostly measured, with ties; then every way a time is no measurement.
TIMES = [1.0, 2.0] * 4 + [0.5, math.nan, math.inf, -math.inf, 0.0, -1.0, None]


def _binding(rng, how):
    binding = {"engine": "e", "provider_build": rng.choice(["b1", "b2"])}
    if how == "mixed":
        how = rng.choice(["text", "dict"])
    return json.dumps(binding) if how == "text" else binding


def _row(rng, binding, in_memory):
    """One measurement: collected (`kernel`), published (`kernel.*`) or L1 (neither). In
    memory a column may hold what Parquet refuses (strings and numbers, arrays)."""
    row = {
        "benchmark": rng.choice(["g0", "g1"]),
        "arch": rng.choice(["gfx942"] * 3 + ["gfx950"]),
        "device": rng.choice(["d0"] * 3 + ["d1"]),
    }
    kind = rng.choice(["collected", "published", "l1"])
    if kind == "collected":
        row["kernel"] = rng.choice(["k0", "k1"])
        row["knob_settings"] = rng.choice(["{}"] * 3 + ['{"a": 1}'])
    elif kind == "published":
        if rng.random() < 0.3:
            row["kernel"] = None
        for name, choices in (
            ("kernel.dtype", ["f16", "f32"]),
            ("kernel.tile", [64, 128]),
        ):
            if rng.random() < 0.8:
                row[name] = rng.choice(choices + [None])
    if rng.random() < 0.9:
        row["avgTimeMs"] = rng.choice(
            TIMES + (["1.5", " 2 ", "fast", True] if in_memory else [])
        )
    verdicts = [True, False, None] + (["unknown", "False"] if in_memory else [])
    flags = [True, False, None] + ([0, 0.0, "false", "0", "yes"] if in_memory else [])
    for name, choices in (
        ("numerically_valid", verdicts),
        ("is_valid", flags),
        ("succeeded", [True, False, None]),
        ("error", [None, "", "  ", "boom"]),
    ):
        if rng.random() < 0.3:
            row[name] = rng.choice(choices)
    if binding != "none":
        row["binding"] = _binding(rng, binding)
    row["note"] = rng.choice(["a", "b", None])
    row["count"] = rng.choice([1, 2, None])
    if rng.random() < 0.7:
        row["shape"] = rng.choice([[1, 2], [3], []])
    if rng.random() < 0.5:
        row["meta"] = {"a": rng.choice([1, 2])}
    row["empty"] = None
    if in_memory and rng.random() < 0.3:
        row["tensor"] = np.array([rng.random(), 1.0])
    return row


def _fault(rng, row):
    """One thing that makes the build refuse, at one row."""
    fault = rng.choice(["device", "benchmark", "verdict", "binding", "json"])
    if fault in ("device", "benchmark"):
        row.pop(fault, None)
    elif fault == "verdict":
        row["numerically_valid"] = "maybe"
    elif fault == "binding":
        row["binding"] = json.dumps({"engine": "other", "provider_build": "b1"})
    else:
        row["binding"] = "{"


def _dataset(seed):
    """A manifest and its stored rows: several sources, contributions with and without
    `columns`, holdout and eval among them, and rows of a contribution the manifest no
    longer holds. Half of them read back through Parquet, as a write reads its table."""
    rng = random.Random(seed)
    in_memory = rng.random() < 0.5
    binding = rng.choice(["text", "dict", "none"] + (["mixed"] if in_memory else []))
    contributions, rows = [], []
    for number in range(rng.randint(0, 5)):
        identity = f"{seed:08x}{number:08x}"
        sources = rng.choice([[None], ["s1"], ["s1", "s2"], ["s2"], None])
        purpose = rng.choice(["training"] * 4 + ["holdout", "eval"])
        at = f"2026-10-0{rng.randint(1, 3)}T00:00:00+00:00"
        own = {}
        for source in sources or [None]:
            records = [_row(rng, binding, in_memory) for _ in range(rng.randint(0, 12))]
            if rng.random() < 0.7:
                # A collection that reports `succeeded` reports it for every row; recorded
                # `columns` make a row without it not run.
                for record in records:
                    record.setdefault("succeeded", True)
            own[source] = records
            rows.extend(
                {
                    **record,
                    "contribution_id": identity,
                    "collected_at": at,
                    "source": None if source is None else str(source),
                    "purpose": purpose,
                    "corpus_id": None,
                }
                for record in records
            )
        entry = {
            "contribution_id": identity,
            "collected_at": at,
            "purpose": purpose,
            "sources": sources,
        }
        if rng.random() < 0.6:
            entry["columns"] = {
                str(source): sorted({key for record in records for key in record})
                for source, records in own.items()
            }
            if rng.random() < 0.2:
                entry["columns"][str((sources or [None])[0])] = []
        contributions.append(entry)
    if rng.random() < 0.3:
        rows.append(
            {
                **_row(rng, binding, in_memory),
                "contribution_id": "gone",
                "collected_at": "2026-10-01T00:00:00+00:00",
                "source": None,
                "purpose": "training",
                "corpus_id": None,
            }
        )
    if rows and in_memory and rng.random() < 0.4:
        _fault(rng, rng.choice(rows))
    if rng.random() < 0.3:
        rng.shuffle(rows)
    frame = pd.DataFrame(rows) if rows else rng.choice([None, pd.DataFrame()])
    if frame is not None and not in_memory and len(frame):
        frame = pd.read_parquet(io.BytesIO(_parquet(frame)))
    return {"contributions": contributions}, frame


@pytest.mark.parametrize("seed", range(200))
def test_the_view_is_the_one_built_row_at_a_time(seed):
    manifest, frame = _dataset(seed)
    _assert_same(
        _outcome(store._training_view, manifest, frame),
        _outcome(_reference_training_view, manifest, frame),
    )


# ---------------------------------------------------------------------------------------------
# Hand-written cases
# ---------------------------------------------------------------------------------------------


def _one(rows, *, columns=None, sources=(None,)):
    """One training contribution holding `rows` of source None."""
    entry = {
        "contribution_id": "c0",
        "collected_at": "2026-10-01T00:00:00+00:00",
        "sources": list(sources),
    }
    if columns is not None:
        entry["columns"] = {"None": columns}
    frame = pd.DataFrame(
        [
            {
                **row,
                "contribution_id": "c0",
                "collected_at": entry["collected_at"],
                "source": None,
                "purpose": "training",
                "corpus_id": None,
            }
            for row in rows
        ]
    )
    return {"contributions": [entry]}, frame


def _measured(time, **extra):
    return {
        "benchmark": "g",
        "arch": "gfx942",
        "device": "d0",
        "kernel": "k0",
        "avgTimeMs": time,
        **extra,
    }


CASES = {
    "a tie keeps the later row": _one(
        [_measured(1.0, note="first"), _measured(1.0, note="second")]
    ),
    "reasons in precedence": _one(
        [
            _measured(1.0, numerically_valid=False, is_valid=False, error="x"),
            _measured(1.0, is_valid=False, succeeded=False, error="x"),
            _measured(1.0, succeeded=None, error="x"),
            _measured(None, error="x"),
            _measured(math.nan),
            _measured(2.0),
        ]
    ),
    "a recorded null succeeded is not run": _one(
        [_measured(1.0, succeeded=None), _measured(2.0)],
        columns=["arch", "avgTimeMs", "benchmark", "device", "kernel", "succeeded"],
    ),
    "a missing succeeded is no answer": _one([_measured(1.0, succeeded=None)]),
    "provider_build is not the binding": _one(
        [
            _measured(1.0, binding=json.dumps({"e": 1, "provider_build": "a"})),
            _measured(2.0, binding=json.dumps({"e": 1, "provider_build": "b"})),
        ]
    ),
    "two bindings are refused": _one(
        [
            _measured(1.0, binding=json.dumps({"e": 1})),
            _measured(2.0, binding=json.dumps({"e": 2})),
        ]
    ),
    "a binding and none are refused": _one(
        [_measured(1.0, binding=json.dumps({"e": 1})), _measured(2.0, binding=None)],
        columns=["arch", "avgTimeMs", "benchmark", "binding", "device", "kernel"],
    ),
    "a device missing from its record is refused": _one(
        [_measured(1.0), {**_measured(2.0), "device": None}]
    ),
    "a recorded null device is a device": _one(
        [_measured(1.0), {**_measured(2.0), "device": None}],
        columns=["arch", "avgTimeMs", "benchmark", "device", "kernel"],
    ),
    "published fields only as recorded": _one(
        [
            {**_measured(1.0), "kernel": None, "kernel.tile": 64},
            {**_measured(2.0), "kernel": None, "kernel.tile": None},
        ]
    ),
    "a column nothing kept holds": _one(
        [_measured(1.0, unused=None), _measured(None, unused=3.5)]
    ),
    # `to_dict` boxes a numpy number in an object column, so it keys as the Python float.
    "a numpy number in an object column is the Python number": _one(
        [
            {**_measured(1.0), "kernel": None, "kernel.alpha": np.float32(0.1)},
            {**_measured(2.0), "kernel": None, "kernel.alpha": float(np.float32(0.1))},
            {**_measured(3.0), "kernel": None, "kernel.alpha": True},
        ]
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_hand_written_dataset_gives_the_same_view(name):
    manifest, frame = CASES[name]
    _assert_same(
        _outcome(store._training_view, manifest, frame),
        _outcome(_reference_training_view, manifest, frame),
    )


@pytest.mark.parametrize("frame", [None, pd.DataFrame()])
def test_no_rows_give_an_empty_view(frame):
    manifest, _ = _one([])
    _assert_same(
        _outcome(store._training_view, manifest, frame),
        _outcome(_reference_training_view, manifest, frame),
    )


class _Reads(dict):
    """A row that records every field read from it."""

    def __init__(self, row, read):
        super().__init__(row)
        self._read = read

    def __getitem__(self, key):
        self._read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._read.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._read.add(key)
        return super().__contains__(key)


def test_the_selection_reads_only_the_fields_the_store_keeps():
    """The store hands the selection rows narrowed to `DECISION_FIELDS` and the published
    fields. A field the selection also read would be missing there and present in `generate`'s
    recompute over whole rows, so the two would keep different rows."""
    rng = random.Random(0)
    read: set = set()
    rows = [
        _Reads({**_row(rng, "text", True), "unrelated": 1}, read) for _ in range(300)
    ]
    best_per_shape([((0, row["device"]), row) for row in rows])
    outside = sorted(
        key
        for key in read
        if key not in DECISION_FIELDS and not str(key).startswith(PUBLISHED_PREFIX)
    )
    assert not outside, f"add {outside} to training_table.DECISION_FIELDS"


# ---------------------------------------------------------------------------------------------
# Through the store's writes, and its reads
# ---------------------------------------------------------------------------------------------


def _contribution(rng, label, at):
    """A contribution the store accepts: every row under one binding, each run."""
    entry = {"label": label, "collected_at": at, "role": "r", "sources": [None]}
    rows = [_row(rng, "text", False) for _ in range(15)]
    for row in rows:
        row.setdefault("succeeded", True)
    return entry, {None: rows}


def test_every_write_writes_the_view_built_row_at_a_time(tmp_path, monkeypatch):
    """add_many, add_many(replace=), remove and retag each rebuild the view from the table
    they write; the reference, given the same table, gives the same file."""
    built = store._training_view
    checked = []

    def compared(manifest, frame):
        expected = _outcome(_reference_training_view, manifest, frame)
        actual = built(manifest, frame)
        _assert_same(actual, expected)
        checked.append(len(actual[0]))
        return actual

    monkeypatch.setattr(store, "_training_view", compared)
    rng = random.Random(7)
    dataset = tmp_path / "ds"
    day = "2026-10-0{}T00:00:00+00:00".format

    def check():
        manifest = store.read_manifest(dataset)
        assert store.training_view_matches(dataset, manifest)
        path = dataset / store.TRAINING_FILE
        expected = _reference_read(path) if path.is_file() else []
        assert _canon(store.read_training_rows(dataset)) == _canon(expected)

    store.add_many(
        dataset,
        [
            _contribution(rng, "a", day(1)),
            _contribution(rng, "b", day(2)),
            _contribution(rng, "c", day(1)),
        ],
    )
    check()
    store.add_many(dataset, [_contribution(rng, "d", day(3))], replace=["b"])
    check()
    store.remove(dataset, ["a"])
    check()
    store.retag(dataset, ["c"], purpose="holdout")
    check()
    store.retag(dataset, ["c"], purpose="training")
    check()
    store.remove(dataset, ["c", "d"])
    check()
    assert len(checked) == 6 and checked[-1] == 0 and min(checked[:-1]) > 0


def _zoo():
    """A table of every column type a dataset's Parquet reads back as."""
    stamp = pd.Timestamp("2026-10-01T00:00:00")
    return pd.DataFrame(
        {
            "int": [1, 2, 3],
            "int_gap": [1, None, 3],
            "int8": np.array([1, 2, 3], dtype="int8"),
            "float": [0.5, math.nan, math.inf],
            "float32": np.array([0.5, math.nan, 2.0], dtype="float32"),
            "bool": [True, False, True],
            "bool_gap": [True, None, False],
            "text": ["a", None, ""],
            "bytes": [b"a", None, b""],
            "list": [[1, 2], [], None],
            "struct": [{"a": 1}, None, {"a": None}],
            "empty": [None, None, None],
            "time": [stamp, pd.NaT, stamp],
            "time_utc": [stamp.tz_localize("UTC"), pd.NaT, stamp.tz_localize("UTC")],
            "nullable": pd.array([1, None, 3], dtype="Int64"),
            "string": pd.array(["a", None, "b"], dtype="string"),
            "category": pd.Categorical(["x", None, "y"]),
        }
    )


def test_rows_read_back_as_the_cell_at_a_time_read_gave_them(tmp_path):
    frames = [_zoo()] + [
        frame
        for frame in (_dataset(seed)[1] for seed in range(60))
        if frame is not None and len(frame)
    ]
    for number, frame in enumerate(frames):
        path = tmp_path / f"{number}.parquet"
        if not isinstance(_parquet(frame), bytes):
            continue
        frame.to_parquet(path, index=False)
        assert _canon(store._read(path)) == _canon(_reference_read(path)), number
