# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Duplicate exact kernels to measure the noise of complete row normalizations."""
from pathlib import Path
import copy, json

W = Path(__file__).resolve().parents[1]
terms = {
    'prologue-trim': ['g5', 'g4', 'cost-row-predecessor-map-split-index-four-peer-context-late-reducer', 'cost-row-predecessor-four-peer-context-late-reducer'],
    'lds-ring': ['g6', 'g5', 'cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps', 'h5'],
    'k-loop-unroll': ['g10', 'g9', 'cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads', 'cost-row-unroll-native-setup-postloop-eligibility-copy-control', 'cost-row-unroll-native-setup', 'cost-row-register-no-bridge-generated-vgpr-context'],
    'specialized-prologue': ['g11', 'g10', 'h11', 'cost-row-unroll-native-setup'],
    'direct-epilogue-entry': ['g12', 'g11', 'cost-row-direct-generated-resource-fold-output-abi', 'h11', 'cost-row-specialized-native-postloop-captured-guards', 'cost-row-specialized-captured-guard-copy-control'],
}
for M in [1152, 1792]:
    data = json.loads((W / f'evidence/review1/specs/final7-m{M}-manifest.json').read_text())
    r = data[0]
    r['id'] = f'convsk32-review1-final8-m{M}'
    for label in dict.fromkeys(label for labels in terms.values() for label in labels):
        original = next(v for v in r['variants'] if v['label'] == label)
        clone = copy.deepcopy(original)
        clone['label'] = 'noise-copy-' + label
        clone['spec'] = clone['label'] + '=' + original['spec'].split('=', 1)[1]
        assert clone['sha256'] == original['sha256']
        r['variants'].append(clone)
    r['normalization_noise_copies'] = terms
    (W / f'evidence/review1/specs/final8-m{M}-manifest.json').write_text(json.dumps(data, indent=2) + '\n')
    print(M, 'IDENTICAL_NOISE_COPIES', len(set(label for labels in terms.values() for label in labels)), 'TOTAL_VARIANTS', len(r['variants']))
