# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native emission hooks selected by the Solution's MxOpts list."""
from importlib import import_module

def enabled(kernel, shortname, exclude_variants=()):
    """MT16 variants bypass existing owners because they install independent native hooks."""
    return any(x.split('.', 1)[0] == shortname and x.partition('.')[2] not in exclude_variants
               for x in kernel.get('MxOpts', []))

def variant(kernel, shortname):
    return next((x.partition('.')[2] for x in kernel.get('MxOpts', []) if x.split('.', 1)[0] == shortname), '')

def __getattr__(name):
    if name == 'common':
        return import_module(f'{__name__}.common')
    return import_module(f'{__name__}.{name}')

# "geometry" preserves the early pilot5 row before entry preload was folded.
_VARIANTS = {
    'custom-store-epilogue': {'n512', 'n2048', 'mt16'},
    'kernarg-preload-loads': {'', 'n32', 'splitk128', 'mt16'},
    'AIHPBLAS-5998-preshuffle': {'', 'n32', 'n2048', 'splitk128', 'mt16', 'n512', 'mt128'},
    'preshuffle-to-registers': {'', 'n32', 'n2048', 'mt16', 'n512', 'mt128'},
    'prefetch-lookahead': {'', 'n2048', 'splitk128', 'n512', 'mt128'},
    'AIHPBLAS-5999-compact-scales': {'', 'n512', 'mt128', 'n2048', 'mt16', 'n32splitk', 'n128'},
    'decoupled-weight-waits': {'n2048', 'mt128'},
    'ring-barrier-removal': {'n512', 'n2048'},
    'prologue-trim': {'n32', 'n2048', 'splitk128', 'n512', 'mt128'},
    'early-weight-loads': {'n512', 'n2048', 'splitk128'},
    'scale-preload': {'', 'n32', 'n2048', 'splitk128', 'n512', 'mt128'},
    'activation-lookahead': {'', 'n512', 'mt128', 'n2048'},
    'whole-line-output-store': {'n512', 'mt128', 'n2048'},
    'copy-issue-order': {'n512', 'mt128', 'n2048', 'mt16'},
    'load-spread': {'n2048-ring', 'n2048', 'mt128'},
    'epilogue-trim': {'', 'n2048', 'splitk128', 'mt256', 'n512', 'mt128'},
    'lds-ring': {'', 'n32', 'n2048', 'splitk128', 'n512', 'mt128'},
    'xcd-grouping': {'n512'},
    'specialized-prologue': {'', 'n32', 'n2048', 'splitk128', 'mt16', 'n512', 'geometry', 'mt128'},
    'k-loop-unroll': {'', 'n32', 'splitk128', 'mt256', 'full', 'mt128'},
    'coalesced-lds-reuse': {'n512', 'mt256'},
    'grouped-activation-prefetch': {'n512'},
    'direct-epilogue-entry': {'', 'n512', 'n32', 'n2048'},
    'wide-row-activation-copies': {'n512', 'n2048'},
    'mfma-lds-interleave': {'', 'mt256'},
    'cross-tile-lds-prefetch': {'', 'n2048', 'mt256'},
    'aligned-scale-reads': {''},
    'specialized-epilogue': {'', 'mt256'},
    'entry-fill': {'', 'splitk128'},
    'wide-output-store': {'', 'n32', 'n2048', 'splitk128'},
    'per-tile-scale-distribution': {''},
    'splitk-xcd-colocation': {'n32'},
    'partial-store-scope': {'', 'n32'},
    'staged-packed-sum': {'', 'n32'},
    'own-partial-in-registers': {''},
    'weight-sharing-xcd-map': {''},
    'data-flag-split-exchange': {''},
    'five-way-split-k': {'', 'n32'},
    'pipelined-polls': {''},
    'parallel-reload': {'', 'n32'},
    'early-partial-store': {''},
    'arrival-signal': {''},
    'splitk-reducer-store': {'', 'n32'},
    'last-arrival-splitk': {'', 'n32'},
    'byte-scale-reads': {'n2048'},
    'accumulator-zero-init': {'', 'mt128', 'n2048'},
}

def validate(opts):
    if not isinstance(opts, list) or any(not isinstance(x, str) for x in opts):
        return 'MxOpts must be a list of optimization names'
    seen = set()
    for entry in opts:
        name, _, suffix = entry.partition('.')
        if name not in _VARIANTS or suffix not in _VARIANTS[name]:
            return f'Unknown MxOpts optimization or variant: {entry}'
        if name in seen:
            return f'MxOpts repeats optimization: {name}'
        seen.add(name)
    return None
