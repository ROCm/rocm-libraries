# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import multiprocessing
import os
import stat
from pathlib import Path

import pytest

from ..receipts import ReceiptError, Receipts
from ..schema import decode, encode, sha256

EDIT = sha256(b"edit")
INPUTS = sha256(b"measurement inputs")
RECORD = {
    "schema": "kintsugi.measurement/1",
    "edit_id": EDIT,
    "verifier": "bench",
    "decision": "skipped",
    "detail": "different incumbent",
    "noise_floor_pct": 1.0,
    "repeats": 5,
    "bitwise_ok": None,
}


def test_complete_receipt_is_canonical_and_reusable(tmp_path):
    directory = tmp_path / "receipts"
    path = directory / f"{EDIT}.json"
    with Receipts(directory).claim(EDIT, INPUTS) as receipt:
        assert receipt.status == "new" and receipt.record is None
        assert not path.exists()
        receipt.begin()
        marker = decode(path.read_bytes())
        assert marker["status"] == "in_progress" and marker["record"] is None
        receipt.finish(RECORD)
        assert receipt.status == "complete" and receipt.record == RECORD

    data = path.read_bytes()
    saved = decode(data)
    assert data == encode(saved)
    checksum = saved.pop("receipt_sha256")
    assert checksum == sha256(encode(saved))
    assert saved["attempts"] == 1 and saved["record"] == RECORD
    for retry in (False, True):
        with Receipts(directory).claim(EDIT, INPUTS, retry_interrupted=retry) as resumed:
            assert resumed.status == "complete" and resumed.record == RECORD
            with pytest.raises(ReceiptError, match="begin"):
                resumed.begin()
    assert path.read_bytes() == data


def test_no_directory_does_not_persist_or_share_records(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    receipts = Receipts(None)
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        receipt.finish(RECORD)
    with receipts.claim(EDIT, INPUTS) as fresh:
        assert fresh.status == "new" and fresh.record is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("decision", ["skipped", "unresolved", "loss", "win"])
def test_retry_errors_never_replaces_other_decisions(tmp_path, decision):
    receipts = Receipts(tmp_path)
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        receipt.finish(dict(RECORD, decision=decision))
    path = tmp_path / f"{EDIT}.json"
    original = path.read_bytes()
    with receipts.claim(EDIT, INPUTS) as receipt:
        with pytest.raises(ReceiptError, match="begin"):
            receipt.begin(retry_errors=True)
    assert path.read_bytes() == original


def test_error_retry_persists_a_new_attempt_before_replacing_the_record(tmp_path):
    receipts = Receipts(tmp_path)
    failed = dict(RECORD, decision="error", detail="launch failed")
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        receipt.finish(failed)
    path = tmp_path / f"{EDIT}.json"
    with receipts.claim(EDIT, INPUTS, retry_interrupted=True) as retry:
        assert retry.status == "complete" and retry.record == failed
        with pytest.raises(ReceiptError, match="begin"):
            retry.begin()
        retry.begin(retry_errors=True)
        marker = decode(path.read_bytes())
        assert marker["attempts"] == 2 and marker["status"] == "in_progress"
        assert retry.record is marker["record"] is None
        with pytest.raises(ReceiptError, match="begin"):
            retry.begin(retry_errors=True)
    with receipts.claim(EDIT, INPUTS) as interrupted:
        assert interrupted.status == "interrupted"
        with pytest.raises(ReceiptError, match="begin"):
            interrupted.begin(retry_errors=True)
    with receipts.claim(EDIT, INPUTS, retry_interrupted=True) as retry:
        retry.begin()
        retry.finish(RECORD)
    saved = decode(path.read_bytes())
    assert saved["attempts"] == 3 and saved["record"] == RECORD


def _crash_after_begin(directory, started, crash):
    with Receipts(directory).claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        started.set()
        if crash.wait(timeout=10):
            os._exit(42)


def test_concurrent_claim_crash_and_retry(tmp_path):
    context = multiprocessing.get_context("spawn")
    started, crash = context.Event(), context.Event()
    process = context.Process(target=_crash_after_begin, args=(tmp_path, started, crash))
    receipts = Receipts(tmp_path)
    process.start()
    try:
        assert started.wait(timeout=10)
        with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: .*locked"):
            with receipts.claim(EDIT, INPUTS, retry_interrupted=True):
                pytest.fail("claimed an edit still held by another process")
        with receipts.claim(sha256(b"other"), INPUTS) as independent:
            assert independent.status == "new"
    finally:
        crash.set()
        process.join(timeout=10)
    assert process.exitcode == 42

    with receipts.claim(EDIT, INPUTS) as interrupted:
        assert interrupted.status == "interrupted" and interrupted.record is None
        with pytest.raises(ReceiptError, match="begin"):
            interrupted.begin()
    with receipts.claim(EDIT, INPUTS, retry_interrupted=True) as retry:
        assert retry.status == "new" and retry.record is None
        retry.begin()
        retry.finish(RECORD)
    assert decode((tmp_path / f"{EDIT}.json").read_bytes())["attempts"] == 2
    with receipts.claim(EDIT, INPUTS) as complete:
        assert complete.record == RECORD


def test_abandoning_a_retry_before_begin_does_not_count_as_an_attempt(tmp_path):
    receipts = Receipts(tmp_path)
    with pytest.raises(ValueError, match="probe"):
        with receipts.claim(EDIT, INPUTS) as receipt:
            receipt.begin()
            raise ValueError("probe failed")
    path = tmp_path / f"{EDIT}.json"
    original = path.read_bytes()
    with receipts.claim(EDIT, INPUTS, retry_interrupted=True) as retry:
        assert retry.status == "new"
    with receipts.claim(EDIT, INPUTS) as receipt:
        assert receipt.status == "interrupted"
    assert original == path.read_bytes()


@pytest.mark.parametrize("data", [b'{"status":', b"\xff", b"not JSON", b'{"a":1,"a":2}'])
def test_malformed_files_are_not_retried(tmp_path, data):
    path = tmp_path / f"{EDIT}.json"
    path.write_bytes(data)
    with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: invalid JSON"):
        with Receipts(tmp_path).claim(EDIT, INPUTS, retry_interrupted=True):
            pytest.fail("invalid receipt was accepted")
    assert path.read_bytes() == data


def test_truncated_receipt_without_final_newline_is_not_canonical(tmp_path):
    receipts = Receipts(tmp_path)
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
    path = tmp_path / f"{EDIT}.json"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: .*canonical"):
        with receipts.claim(EDIT, INPUTS, retry_interrupted=True):
            pytest.fail("truncated marker was accepted")


@pytest.mark.parametrize(
    "changed",
    [
        {"attempts": True},
        {"status": "in_progress"},
        {"record": {"edit_id": EDIT}},
        {"record": dict(RECORD, verifier="fixture")},
    ],
)
def test_checksum_alone_does_not_make_a_completed_measurement(tmp_path, changed):
    receipts = Receipts(tmp_path)
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        receipt.finish(RECORD)
    path = tmp_path / f"{EDIT}.json"
    saved = decode(path.read_bytes())
    del saved["receipt_sha256"]
    saved.update(changed)
    saved["receipt_sha256"] = sha256(encode(saved))
    path.write_bytes(encode(saved))
    with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: .+"):
        with receipts.claim(EDIT, INPUTS):
            pytest.fail("invalid receipt was accepted")


def test_mismatched_inputs_or_damaged_record_cannot_be_reused(tmp_path):
    receipts = Receipts(tmp_path)
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        receipt.finish(RECORD)
    with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: .*inputs digest mismatch"):
        with receipts.claim(EDIT, sha256(b"changed"), retry_interrupted=True):
            pytest.fail("mismatched inputs were accepted")

    path = tmp_path / f"{EDIT}.json"
    saved = decode(path.read_bytes())
    saved["record"]["decision"] = "win"
    path.write_bytes(encode(saved))
    with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: .*checksum"):
        with receipts.claim(EDIT, INPUTS, retry_interrupted=True):
            pytest.fail("damaged receipt was accepted")


def test_receipt_cannot_be_moved_to_another_edit(tmp_path):
    receipts = Receipts(tmp_path)
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
    other = sha256(b"other")
    (tmp_path / f"{EDIT}.json").rename(tmp_path / f"{other}.json")
    with pytest.raises(ReceiptError, match=rf"{other}\.json: .*different edit"):
        with receipts.claim(other, INPUTS, retry_interrupted=True):
            pytest.fail("receipt belongs to a different edit")


def test_claim_guards_attempt_boundaries(tmp_path):
    receipts = Receipts(tmp_path)
    with pytest.raises(ReceiptError, match="invalid edit ID"):
        with receipts.claim("../elsewhere", INPUTS):
            pytest.fail("unsafe edit ID was accepted")
    for inputs in (INPUTS.upper(), None):
        with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: invalid inputs digest"):
            with receipts.claim(EDIT, inputs):
                pytest.fail("malformed inputs digest was accepted")
    assert not list(tmp_path.iterdir())  # a refused claim leaves no file and no lock
    with receipts.claim(EDIT, INPUTS) as receipt:
        with pytest.raises(ReceiptError, match="finish"):
            receipt.finish(RECORD)
        receipt.begin()
        with pytest.raises(ReceiptError, match="begin"):
            receipt.begin()
        with pytest.raises(ReceiptError, match="expected a measurement"):
            receipt.finish(dict(RECORD, edit_id=sha256(b"other")))
    with pytest.raises(ReceiptError, match="finish"):
        receipt.finish(RECORD)
    with receipts.claim(EDIT, INPUTS) as interrupted:
        assert interrupted.status == "interrupted"


def test_writes_sync_file_before_rename_then_directory(tmp_path, monkeypatch):
    events = []
    fsync, replace = os.fsync, os.replace

    def sync(descriptor):
        events.append("directory" if stat.S_ISDIR(os.fstat(descriptor).st_mode) else "file")
        fsync(descriptor)

    def publish(source, target):
        assert Path(source).parent == tmp_path and Path(target) == tmp_path / f"{EDIT}.json"
        events.append("replace")
        replace(source, target)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", publish)
    with Receipts(tmp_path).claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        receipt.finish(RECORD)
    assert events == ["file", "replace", "directory"] * 2


def test_failed_finish_leaves_interrupted_marker(tmp_path, monkeypatch):
    def fail(_):
        raise OSError("disk full")

    receipts = Receipts(tmp_path)
    with receipts.claim(EDIT, INPUTS) as receipt:
        receipt.begin()
        monkeypatch.setattr(os, "fsync", fail)
        with pytest.raises(ReceiptError, match=rf"{EDIT}\.json: .*disk full"):
            receipt.finish(RECORD)
    with receipts.claim(EDIT, INPUTS) as receipt:
        assert receipt.status == "interrupted" and receipt.record is None
