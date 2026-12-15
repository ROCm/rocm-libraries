# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unpack delivered sources and verify their measured, uncompressed hashes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

CASE = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
records = json.loads((CASE / 'drivers/specs/sources.json').read_text())
for record in records:
    source = CASE / record['path']
    stored = source.read_bytes()
    assert hashlib.sha256(stored).hexdigest() == record['stored_sha256'], source
    raw = gzip.decompress(stored) if source.suffix == '.gz' else stored
    assert len(raw) == record['uncompressed_bytes'], source
    assert hashlib.sha256(raw).hexdigest() == record['uncompressed_sha256'], source
    relative = Path(record['path'])
    if source.suffix == '.gz':
        relative = relative.with_suffix('')
    target = args.output / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
print('UNPACK_PASS', len(records), 'sources')
