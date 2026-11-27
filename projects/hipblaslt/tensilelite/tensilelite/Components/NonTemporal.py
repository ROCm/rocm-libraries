################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
################################################################################
"""Decode TensileLite NonTemporal-related parameters into rocisa modifiers."""

from rocisa.container import TENSORModifiers
from rocisa.enum import CacheScope, NonVolatile, TemporalHint

from .TDMFuse import tdmHintDeciders, tdmHintSets, tdmMemberIsLive


def _has_temporal_hint(asm_caps):
    return bool(asm_caps.get("HasTHModifier", False)) if asm_caps else False


def decodeNonTemporal(
    asm_caps,
    nt_value,
    temporal_hint=TemporalHint.TH_RT,
    non_volatile=NonVolatile.NV_NONE,
):
    """Return ``(glc, slc, nt, scope, th, nv)`` for one memory op.

    Legacy arches keep TensileLite's existing 3-bit behavior: bit0 -> glc/sc0,
    bit1 -> slc/sc1, bit2 -> nt.  On gfx1250, rocisa exposes ``th:`` and
    ``scope:`` instead, so the old sc bits become the gfx1250 scope selection
    (CU/SE/DEV/SYS) and TemporalHint selects the TH field directly.  Helpers
    return ``TemporalHint.TH_NONE`` when no rocISA ``th:`` modifier should be
    emitted.
    """
    if not _has_temporal_hint(asm_caps):
        return (
            bool(nt_value & 0x1),
            bool(nt_value & 0x2),
            bool(nt_value & 0x4),
            CacheScope.SCOPE_NONE,
            TemporalHint.TH_NONE,
            NonVolatile.NV_NONE,
        )

    scope = (
        CacheScope.SCOPE_CU,
        CacheScope.SCOPE_SE,
        CacheScope.SCOPE_DEV,
        CacheScope.SCOPE_SYS,
    )[nt_value & 0x3]
    return (False, False, False, scope, temporal_hint, non_volatile)


def ntBitIgnored(asm_caps):
    """True when TemporalHint replaces the NonTemporal nt bit (0x4): wherever th: modifiers exist.

    decodeNonTemporal then clears nt, and neither a tensor_load_to_lds nor a tensor_store_from_lds
    has an nt field, so NonTemporal 4-7 emit what NonTemporal & 3 emits, whether or not the
    assembler also takes an nt modifier.
    """
    return _has_temporal_hint(asm_caps)


def tdmCacheModifiers(asm_caps, hints, decider=None, is_store=False):
    """Return ``TENSORModifiers`` for one ``tensor_load_to_lds`` or, with
    ``is_store``, one ``tensor_store_from_lds``, or ``None``.

    ``hints`` holds one ``(nt_value, temporal_hint, non_volatile)`` tuple per
    tensor the instruction moves.  Wave-separated TDM issues a single
    instruction for every member of a descriptor set, and its TH/SCOPE/NV bits
    cannot differ per wave.  ``decider`` lists the positions in ``hints`` of the
    members that decide them: the hints of the other members are ignored, so the
    instruction follows the deciders (``None``: every member decides).  Among the
    deciders a field is kept only when all of them decode to the same value;
    otherwise it stays at the ISA default.  The defaults (SCOPE_CU, TH_RT, no nv)
    encode as zero and are left out, so a TDM instruction without hints
    carries no cache modifier.
    """
    if not _has_temporal_hint(asm_caps) or not hints:
        return None
    if decider is not None:
        hints = [hints[i] for i in decider]
        if not hints:
            return None
    decoded = [decodeNonTemporal(asm_caps, nt, th, nv)[3:] for nt, th, nv in hints]

    def agreed(values, default):
        return values[0] if all(v == values[0] for v in values) else default

    scope = agreed([d[0] for d in decoded], CacheScope.SCOPE_NONE)
    th = agreed([d[1] for d in decoded], TemporalHint.TH_NONE)
    nv = agreed([d[2] for d in decoded], NonVolatile.NV_NONE)
    if scope == CacheScope.SCOPE_CU:
        scope = CacheScope.SCOPE_NONE
    if th == TemporalHint.TH_RT:
        th = TemporalHint.TH_NONE
    if (scope, th, nv) == (CacheScope.SCOPE_NONE, TemporalHint.TH_NONE, NonVolatile.NV_NONE):
        return None
    return TENSORModifiers(scope=scope, th=th, nv=nv, isStore=is_store)


_TDM_HINT_KEYS = ("NonTemporal", "TemporalHint", "NonVolatile")
_SCOPE_BITS = (CacheScope.SCOPE_CU, CacheScope.SCOPE_SE, CacheScope.SCOPE_DEV, CacheScope.SCOPE_SYS)


def _tdmHintKeyValues(mods):
    """(NonTemporal scope bits, TemporalHint, NonVolatile) that decode to ``mods``; zeros for ``None``."""
    if mods is None:
        return 0, 0, 0
    scope = next((bits for bits, s in enumerate(_SCOPE_BITS) if s == mods.scope), 0)
    th = next((v for v in range(8) if TemporalHint(v) == mods.th), 0)
    nv = next((v for v in range(2) if NonVolatile(v) == mods.nv), 0)
    return scope, th, nv


def tdmIgnoredHints(state, asm_caps):
    """The TDM cache-hint keys no tensor_load_to_lds carries as given: ``[(key, value, emitted)]``.

    In a set of tdmHintSets one instruction moves every member, so on an ISA with th:
    modifiers it carries one NonTemporal scope, TemporalHint and NonVolatile for all of them:
    the fields tdmCacheModifiers emits for the set. A stashed member (tdmStashedMembers) issues
    its own load with those same fields. A key is listed when its value differs from that
    field; NonTemporal is compared on its scope bits, the only ones a TDM load reads.
    Under TDMFuse 1-3 a scale rides its data tensor's load, so its keys must equal that tensor's.
    """
    if not _has_temporal_hint(asm_caps):
        return []
    ignored = []
    for members in tdmHintSets(state):
        keys = [[state.get(k + tc, 0) for k in _TDM_HINT_KEYS] for tc in members]
        hints = [(nt, TemporalHint(th), NonVolatile(nv)) for nt, th, nv in keys]
        emitted = _tdmHintKeyValues(tdmCacheModifiers(asm_caps, hints, tdmHintDeciders(members)))
        for tc, (nt, th, nv) in zip(members, keys):
            for k, given, field in zip(_TDM_HINT_KEYS, (nt & 0x3, th, nv), emitted):
                if given != field:
                    ignored.append((k + tc, given, field))
    return ignored


# The tensors an unsuffixed key is copied to (Solution.assignDerivedParameters).
_UNSUFFIXED_COPIES = {"NonTemporal": ("Metadata",), "TemporalHint": ("MXSA", "MXSB", "Metadata"),
                      "NonVolatile": ("MXSA", "MXSB", "Metadata")}


def tdmAbsentHints(state):
    """Hint keys of an MX scale or sparse metadata tensor the problem does not carry: ``[(key, value)]``.

    Such a tensor is never loaded, so a nonzero key reaches no instruction. The copy an
    unsuffixed key makes is not listed: TemporalHint and NonVolatile are copied to every
    tensor, NonTemporal to A, B, C, D, Gate and Metadata.
    """
    absent = [tc for tc in ("MXSA", "MXSB") if not tdmMemberIsLive(state, tc)]
    if not (state.get("ProblemType") or {}).get("Sparse"):
        absent.append("Metadata")
    keys = []
    for tc in absent:
        for k in _TDM_HINT_KEYS:
            value, unsuffixed = state.get(k + tc, 0), state.get(k, -1)
            if value and not (unsuffixed == value and tc in _UNSUFFIXED_COPIES[k]):
                keys.append((k + tc, value))
    return keys


def _at_least_device_scope(scope):
    if scope in (CacheScope.SCOPE_NONE, CacheScope.SCOPE_CU, CacheScope.SCOPE_SE):
        return CacheScope.SCOPE_DEV
    return scope


def forceCoherentNonTemporal(
    asm_caps,
    nt=False,
    temporal_hint=TemporalHint.TH_RT,
    non_volatile=NonVolatile.NV_NONE,
    scope=CacheScope.SCOPE_DEV,
):
    """Return modifiers for store paths that require device coherence.

    Legacy callers used this by forcing glc/sc0 and slc/sc1, while keeping the
    explicit NonTemporal nt bit independent.  On gfx1250, preserve any stronger
    caller-selected scope but promote weaker scopes to device scope.
    """
    if _has_temporal_hint(asm_caps):
        return (
            False,
            False,
            False,
            _at_least_device_scope(scope),
            temporal_hint,
            non_volatile,
        )
    return (True, True, bool(nt), CacheScope.SCOPE_NONE, TemporalHint.TH_NONE, NonVolatile.NV_NONE)
