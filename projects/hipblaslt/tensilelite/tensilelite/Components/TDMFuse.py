# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""TDM descriptor grouping (TDMFuse): which tensors share one descriptor set.

  TDMFuse=0  {A,B} + {MXSA,MXSB}   default two-way parity
  TDMFuse=1  {A,MXSA} + {MXSB,B}   paired: each scale on a data tensor
             {A} + {B}             unfused: the same row with no scale to pair, nothing shares
  TDMFuse=2  {A,MXSA,MXSB} + {B}   block split; with both scales 2/1/1 on 4 waves,
                                   and on 2 waves MXSA and MXSB share wave 1
  TDMFuse=3  {B,MXSA,MXSB} + {A}   the mirror of 2, same split and wave counts
  TDMFuse=4  {A,B},{A},{B} + {MXSA,MXSB}   0's sets, region 0 fused then one at a time

A set splits its waves over the members the problem carries (tdmWaveShares), so
the waves of a missing MX scale go to the rest of its set. Without MX scales
TDMFuse 1-3 all reduce to {A} + {B}: A and B each ride every wave and the three
rows issue the same loads (tdmWavePartition). TDMFuse=0 keeps A and B on one set,
split by wave parity. With one scale, that scale takes every wave of the
TDMFuse=0 scale set, shares its data tensor's set with it on TDMFuse 1-3, and
the other data tensor of TDMFuse 1-3 rides every wave of a set of its own.
TDMFuse 1-3 need more than one wave: a one-wave kernel, like a subtile kernel at
every wave count, keeps one descriptor per tensor. TDMFuse=4 keeps 0's sets and
stages the region walk instead, so it needs UseLoopModel and a matching split.

TDM_FUSE_GROUPING maps stable, name-bearing integers to TDM_GROUPS rows.
"""

import functools
import itertools


class TdmGrouping:
    """One row of the grouping table.

    groups  member tuples, one per MOVEMENT, in issue order; member order is wave order.
            A tuple repeating a tensor already seated is a LATER step of that set's region
            walk -- the region it moves on its own, the rest of the set NULLed across it.
            Everything that asks who shares a descriptor takes the first tuple naming it.
    layout  "parity" splits a k-member group by wave index modulo k; "block"
            gives contiguous shares, remainder to the leading members.
    """

    __slots__ = ("name", "groups", "layout")

    def __init__(self, name, groups, layout="parity"):
        self.name = name
        self.groups = groups
        self.layout = layout


TDM_GROUPS = {
    "MX_AB": TdmGrouping("MX_AB", (("A", "B"), ("MXSA", "MXSB"))),
    "paired": TdmGrouping("paired", (("A", "MXSA"), ("MXSB", "B"))),
    "A_MX": TdmGrouping("A_MX", (("A", "MXSA", "MXSB"), ("B",)), layout="block"),
    "B_MX": TdmGrouping("B_MX", (("B", "MXSA", "MXSB"), ("A",)), layout="block"),
    "AB_first": TdmGrouping("AB_first", (("A", "B"), ("A",), ("B",), ("MXSA", "MXSB"))),
    # Paired with nothing to pair: the scales keep their SEATS so a dead member still
    # answers tdmWavePartition; liveGroups is what drops them, leaving {A} + {B}.
    "unfused": TdmGrouping("paired", (("A", "MXSA"), ("MXSB", "B"))),
}

# Baked into shipped solution names, so these integers cannot move.
TDM_FUSE_GROUPING = {0: "MX_AB", 1: "paired", 2: "A_MX", 3: "B_MX", 4: "AB_first"}


def tdmBothTensors(ks):
    """True when TDMInst moves both A and B (bits 0 and 1)."""
    tdmInst = ks.get("TDMInst", 0)
    return bool(tdmInst & 0x01) and bool(tdmInst & 0x02)


def _noScaleToPair(ks):
    """True when NEITHER tensor carries a scale; one live scale still rides its data set."""
    pt = ks.get("ProblemType") or {}
    return not (pt.get("MXBlockA") or pt.get("MXBlockB"))


def _tdmFuseCanShareDescriptors(ks):
    """Preconditions of every row but the default, with or without MX scales.

    The split does not refuse here: `TDMSplitA`/`TDMSplitB` are per operand, and a fused
    group's members agreeing on region count is Solution.py's rule. The sets still need
    more than one wave to split over.
    """
    if not tdmBothTensors(ks):
        return False
    if ks.get("UseSubtileImpl"):
        return False
    return ks.get("NumWaves", 1) > 1


def _acceptSharedScaleSet(ks):
    """Accept A_MX/B_MX; with both scales only the emittable 2/1/1 partitions on 2 and 4 waves."""
    bothScales = tdmLiveScales(ks) == TDM_SCALE_TENSORS
    return _tdmFuseCanShareDescriptors(ks) and (not bothScales or ks.get("NumWaves", 1) in (2, 4))


def _acceptPairedSets(ks):
    """Preconditions for a row giving each data tensor its own scale."""
    return _tdmFuseCanShareDescriptors(ks) and ks.get("NumWaves", 1) > 1


def _acceptAlways(ks):
    """The default row: defineTdmSgprs programs it for any solution."""
    return True


def _acceptStaggeredRegions(ks):
    """AB_first needs a later region to stagger, so both data tensors must be split alike.

    An unsplit member already rides region 0 and is NULLed for the rest, which IS the default
    row's behaviour -- staggering adds nothing until both members own the same later regions.
    Only GIR brackets a solo load; off UseLoopModel the row would silently be TDMFuse=0.
    """
    from .TDMSplit import split_of
    if not (ks.get("UseLoopModel") and tdmBothTensors(ks) and ks.get("NumWaves", 1) > 1):
        return False
    return split_of(ks, "A")[0] > 1 and split_of(ks, "A")[0] == split_of(ks, "B")[0]


# Every mapped row needs an acceptance predicate; tdmGroupingName rejects omissions.
_GROUPING_ACCEPTED = {
    "MX_AB": _acceptAlways,
    "paired": _acceptPairedSets,
    "A_MX": _acceptSharedScaleSet,
    "B_MX": _acceptSharedScaleSet,
    "AB_first": _acceptStaggeredRegions,
    "unfused": _acceptPairedSets,
}

# The row a declined grouping falls back to, which is also TDMFuse=0's row.
TDM_GROUPING_DEFAULT = TDM_FUSE_GROUPING[0]


def tdmGroupingName(ks):
    """Return the requested row name, failing closed on incomplete mappings."""
    fuse = ks.get("TDMFuse", 0)
    name = TDM_FUSE_GROUPING.get(fuse)
    if name is None:
        raise ValueError("TDMFuse=%r names no grouping; mapped values are %s"
                         % (fuse, sorted(TDM_FUSE_GROUPING)))
    if name not in TDM_GROUPS:
        raise ValueError("TDMFuse=%r maps to %r, which is not a row of TDM_GROUPS (%s)"
                         % (fuse, name, sorted(TDM_GROUPS)))
    if name not in _GROUPING_ACCEPTED:
        raise ValueError("TDMFuse=%r maps to the %r row, which has no _GROUPING_ACCEPTED entry"
                         % (fuse, name))
    return name


def tdmGroupingAccepted(ks):
    """True when the requested grouping can be produced."""
    return bool(_GROUPING_ACCEPTED[tdmGroupingName(ks)](ks))


def tdmGrouping(ks):
    """Return the accepted grouping, or the default when declined."""
    name = tdmGroupingName(ks)
    if not _GROUPING_ACCEPTED[name](ks):
        return TDM_GROUPS[TDM_GROUPING_DEFAULT]
    if name == "paired" and _noScaleToPair(ks):
        return TDM_GROUPS["unfused"]
    return TDM_GROUPS[name]


def tdmFusePaired(ks):
    """TDMFuse=1 with both MX scales: {A,MXSA} and {MXSB,B}. NumWaves>1.

    The paired writer arms assume both scales. With one scale the row is the
    scale's data set plus a lone data set and takes the shared-scale arms
    (tdmSharedScaleSet); without scales it is {A} + {B} on the every-wave arms
    (tdmPairOnEveryWave).
    """
    return tdmGrouping(ks).name == "paired" and tdmLiveScales(ks) == TDM_SCALE_TENSORS


def tdmWaveSeparated(ks):
    """True when TDM moves both tensors across multiple waves."""
    return bool(ks.get("enableTDMA") and ks.get("enableTDMB")
                and ks.get("NumWaves", 1) > 1)


def tdmGroupingSeparatesAB(ks):
    """True when the resolved row puts A and B in different sets."""
    return not any({"A", "B"} <= set(group) for group in tdmGrouping(ks).groups)


def tdmSeparateABDescriptors(ks):
    """True when A/B have distinct descriptor registers and tensor tokens."""
    return tdmWaveSeparated(ks) and tdmGroupingSeparatesAB(ks)


def tdmABShareOneLoad(ks):
    """True when one tensor_load_to_lds moves both A and B.

    That instruction's th/scope/nv bits are instruction-wide, so the hints of A
    and B apply only where they agree (see tdmHintDeciders and
    KernelWriterAssembly.tdmLoadModifiers, which this mirrors): the resolved
    grouping keeps A and B in one set (TDMFuse=0) on more than one wave, outside
    the subtile path, which keeps one descriptor per tensor.
    """
    return (tdmWaveSeparated(ks) and not ks.get("UseSubtileImpl")
            and not tdmGroupingSeparatesAB(ks))


def tdmMemberIsLive(ks, tc):
    """True when tensor `tc` exists on this problem; only MX scales can be absent."""
    if tc not in ("MXSA", "MXSB"):
        return True
    pt = ks.get("ProblemType") or {}
    return bool(pt.get("MXBlock%s" % tc[-1]))


def liveGroups(ks, grouping=None):
    """Each set's live members, dropping sets with none; waves come from tdmWaveShares."""
    grouping = grouping if grouping is not None else tdmGrouping(ks)
    live = []
    for group in grouping.groups:
        members = tuple(tc for tc in group if tdmMemberIsLive(ks, tc))
        if members:
            live.append(members)
    return tuple(live)


def tdmFusedGroups(ks):
    """The groups that actually ride one cooperative tensor_load_to_lds.

    A one-member set moves on its own descriptor with every wave cooperating, which is what an
    unfused operand already does, so only the sets with a member to select between are here.
    """
    if not tdmWaveSeparated(ks):
        return ()
    return tuple(group for group in liveGroups(ks) if len(group) > 1)


# Descriptor ownership expected by PrefetchAcrossPersistent.
TDM_DATA_TENSORS = ("A", "B")
TDM_SCALE_TENSORS = ("MXSA", "MXSB")


def tdmLiveScales(ks):
    """The MX scales this problem carries, in TDM_SCALE_TENSORS order."""
    return tuple(tc for tc in TDM_SCALE_TENSORS if tdmMemberIsLive(ks, tc))


def tdmOneSidedBlockFuse(ks):
    """The TDMFuse a block row degenerates to when only one MX scale is live, or None.

    A block row (`A_MX` / `B_MX`) seats BOTH scales on one data tensor.  With one scale dead the
    set is that tensor and one scale, which is a grouping another row already names -- but only
    when the survivor is the tensor's OWN scale.  The other way round the set seats a tensor with
    the PEER's scale, which no row names and nothing can address, so the answer is None.

    The surviving set is looked up in the table rather than spelled here, so the mirror row and
    any future pairing follow from TDM_GROUPS instead of from a second reading of it.
    """
    row = TDM_GROUPS.get(TDM_FUSE_GROUPING.get(ks.get("TDMFuse", 0)))
    live = tdmLiveScales(ks)
    if row is None or row.layout != "block" or len(live) != 1:
        return None
    dataTc = next((tc for tc in row.groups[0] if tc in TDM_DATA_TENSORS), None)
    if dataTc is None:
        return None
    survivor = {dataTc, live[0]}
    return next((fuse for fuse, name in sorted(TDM_FUSE_GROUPING.items())
                 if TDM_GROUPS[name].layout != "block"
                 and any(set(group) == survivor for group in TDM_GROUPS[name].groups)), None)


def tdmScaleSharesDataSet(ks, grouping=None):
    """Live groups carrying a data tensor and a scale tensor on one set."""
    return tuple(g for g in liveGroups(ks, grouping)
                 if any(tc in TDM_DATA_TENSORS for tc in g)
                 and any(tc in TDM_SCALE_TENSORS for tc in g))


def tdmHintDeciders(members):
    """Positions in `members` whose cache hints decide one tensor_load_to_lds.

    One instruction serves every member of a set, so its th/scope/nv bits are
    instruction-wide. A set that holds a data tensor (A or B) follows its data
    tensors: the scale tensors riding along (MXSA, MXSB) and any other member are
    ignored, so the generated text follows A/B. A set without one, the
    {MXSA, MXSB} set of TDMFuse=0, lets every member decide.
    """
    data = tuple(i for i, tc in enumerate(members) if tc in TDM_DATA_TENSORS)
    return data or tuple(range(len(members)))


def tdmHintSets(ks):
    """The live members of each descriptor set whose one tensor_load_to_lds carries several tensors.

    These are the sets tdmLoadModifiers merges: wave-separated TDM off the subtile path, where
    one instruction moves every live member of a set and its th/scope/nv bits follow
    tdmHintDeciders. A one-member set carries its own tensor's hints.
    """
    if not tdmWaveSeparated(ks) or ks.get("UseSubtileImpl"):
        return ()
    return tuple(group for group in liveGroups(ks) if len(group) > 1)


def tdmSetGroup(ks, tc):
    """The full group `tc` rides, or None. Not the live one: see liveGroups."""
    for group in tdmGrouping(ks).groups:
        if tc in group:
            return group
    return None


def tdmSetOwner(ks, tc):
    """The member whose name programs the descriptor set that carries `tc`.

    Other members are RegSet aliases; mutate the set through its owner only. A stashed
    member (tdmStashedMembers) answers for itself: its name holds the Group0 words it
    issues with, through the set's Group1.
    """
    group = tdmSetGroup(ks, tc)
    if group is None or tc in tdmStashedMembers(ks):
        return tc
    for member in group:
        if member in TDM_DATA_TENSORS:
            return member
    return group[0]


def tdmSetOwners(ks):
    """`{member: owner}` over the live members -- the aliasing that IS the fuse.

    Every member of a fused set but its owner is a RegSet onto the owner, so the set is one
    physical descriptor. An operand in no fused set owns its own. Subtile keeps per-wave
    descriptors, so it asks the writer's `tdmDescriptorSetOwner` instead.
    """
    owners = {member: member for group in liveGroups(ks) for member in group}
    for group in tdmFusedGroups(ks):
        for member in group:
            owners[member] = tdmSetOwner(ks, member)
    return owners


def tdmPairedSwapOwners(ks, scales=False):
    """Live descriptor-set owners among the data (or scale) tensors, in tensor order."""
    owners = []
    for member in (("MXSA", "MXSB") if scales else TDM_DATA_TENSORS):
        if not tdmMemberIsLive(ks, member):
            continue
        owner = tdmSetOwner(ks, member)
        if owner not in owners:
            owners.append(owner)
    return owners


def tdmPairedSwapMask(ks, tc):
    """The paired ping/pong mask SGPR for the descriptor SET that carries `tc`.

    THE SET IS WHAT PING/PONGS, so each live set owns a mask: fused A|B share one set and one
    mask, unfused they are two sets and need two -- one mask for both would swap the second
    set's descriptor by the first's stride. The leading owner keeps the unsuffixed name, so a
    fused kernel is unchanged.

    The name comes from the SET's owner, not from `tc`: a scale riding a data tensor's set
    shares that set's one descriptor, so it must name that set's one mask.

    A wave can program more than one set: without scales TDMFuse=1 spreads A and B over every
    wave, and with them each wave programs one set through its data tensor and the other
    through the peer's scale. One mask there would hold the value of whichever set was
    programmed last.
    """
    owner = tdmSetOwner(ks, tc)
    scales = owner.startswith("MXS")
    base = "PairedTDMScaleSwap" if scales else "PairedTDMSwap"
    owners = tdmPairedSwapOwners(ks, scales)
    return base if (not owners or owner == owners[0]) else base + owner


def tdmSetIncsSgpr(ks, tc):
    """The SGPR holding one advance of `tc`'s descriptor set.

    The two set registers keep their historical names whatever the row seats on them: the first
    set advances through `tdmABIncs` and the second through `tdmMXSAMXSBIncs`. An operand on no
    fused set advances by its own `GlobalReadIncs`.
    """
    for index, group in enumerate(tdmFusedGroups(ks)):
        if tc in group:
            return "tdmABIncs" if index == 0 else "tdmMXSAMXSBIncs"
    return "GlobalReadIncs%s" % tc


def tdmSharedScaleSet(ks, grouping=None):
    """Return the one live set carrying a data tensor and the live MX scales, or None.

    TDMFuse 2/3 seat every live scale on the owner's set, and TDMFuse=1 with one
    scale seats it on its data tensor's set; the other data tensor rides a set
    of its own. TDMFuse=1 with both scales puts a scale on each data set and
    takes the paired arms instead (tdmFusePaired), so it has no such set.
    """
    shared = tdmScaleSharesDataSet(ks, grouping)
    if len(shared) != 1:
        return None
    group = shared[0]
    if len([tc for tc in group if tc in TDM_DATA_TENSORS]) != 1:
        return None
    return group


def tdmSharedScaleSetOwner(ks, grouping=None):
    """The data tensor whose descriptor set the live MX scales ride, or None."""
    group = tdmSharedScaleSet(ks, grouping)
    if group is None:
        return None
    return next(tc for tc in group if tc in TDM_DATA_TENSORS)


def tdmSharedSetOrder(ks, tcA, tcB):
    """Return (shared-set owner, separate tensor)."""
    owner = tdmSharedScaleSetOwner(ks)
    return (tcA, tcB) if owner is None or tcA == owner else (tcB, tcA)


def tdmSharedScaleSetActive(ks):
    """True when codegen emits a shared-scale-set dispatch."""
    return tdmWaveSeparated(ks) and tdmSharedScaleSet(ks) is not None


def tdmPapRejectReason(ks):
    """Why PrefetchAcrossPersistent cannot ride this grouping, or None.

    PAP refreshes and re-banks each descriptor set once, through its owner, and refreshes
    the MX scales only as a pair: a lone scale on a data tensor's set has no arm there.
    """
    shared = tdmScaleSharesDataSet(ks)
    if not shared or len(tdmLiveScales(ks)) != 1:
        return None
    return ("PrefetchAcrossPersistent refreshes MX scale descriptors only as a pair, and the %s "
            "grouping (%s) seats the one live MX scale on a data tensor's descriptor set. Put "
            "MX scales on both tensors or on neither, or disable PrefetchAcrossPersistent."
            % (tdmGrouping(ks).name,
               " + ".join("{%s}" % ",".join(g) for g in shared)))


def tdmKDimField(ks, tc, allowIterate=False):
    """(group1 dword whose high half holds `tc`'s K dim, dim units per k-tile), or None.

    Unroll-major data tensors keep K in dim0; MX scales keep it in dim1, counted
    in MatrixInstK groups. None where one per-k-tile step does not describe every
    wave: K along a data tensor's dim1, the sparse side, or iterate mode unless
    allowIterate. Iterate mode walks whole dim1 rows within one load and leaves
    K in dim0, so tail folding allows it; RAP does not.
    """
    pt = ks["ProblemType"]
    du = ks["DepthU"]
    if tc in TDM_SCALE_TENSORS:
        return 2, du // ks["MatrixInstK"]
    if pt["TLU%s" % tc] or pt.get("Sparse") or (not allowIterate and ks.get("_TDMIterateMode%s" % tc, False)):
        return None
    dtype = pt["DataType%s" % tc]
    if dtype.isFloat4():
        return 1, du // 2
    if dtype.is6bitFloat():
        return 1, du // 4 * 3
    return 1, du


def tdmTailFoldKDimField(ks, tc):
    """Tail folding's (group1 dword, K dim units per k-tile) of `tc`, or None.

    tdmKDimField with iterate mode allowed, plus data tensors that keep K in dim1
    (not K-contiguous: NN / NT / TT), whose K dim counts rows, DepthU per k-tile.
    Iterate mode walks dim1 within one load, so a dim1 K is not tracked there.
    """
    field = tdmKDimField(ks, tc, allowIterate=True)
    pt = ks["ProblemType"]
    if field is None and tc in TDM_DATA_TENSORS and pt["TLU%s" % tc] and not pt.get("Sparse") \
            and not ks.get("_TDMIterateMode%s" % tc, False):
        return 2, ks["DepthU"]
    return field


def tdmTailFoldKDimInRows(ks, tc):
    """True when tail folding shrinks `tc`'s K dim in dim1 rows (an MX scale, or a data tensor with
    K in dim1): a step of (GSUC ? 1 : GSU) k-tiles not derived from the address increment, clamped
    at zero (a wave of a K-split tile starts into its k-tile and can run out of K first)."""
    return tc in TDM_SCALE_TENSORS or (tc in TDM_DATA_TENSORS and bool(ks["ProblemType"]["TLU%s" % tc]))


def tdmKDimStepIsAddrInc(ks, tc):
    """True when `tc`'s K dim counts bytes, so its step is its own per-k-tile address increment."""
    return tc not in TDM_SCALE_TENSORS and ks["ProblemType"]["DataType%s" % tc].numBytes() <= 1


def tdmKDimTrackable(ks, allowIterate=False):
    """True when one subtract per descriptor set can shrink every member's K dim.

    Members must keep K in the same field. Their steps must match, or each must
    equal its own address increment, which the set already selects per wave.
    """
    for group in liveGroups(ks):
        fields = [tdmKDimField(ks, tc, allowIterate) for tc in group]
        if None in fields or len({dword for dword, _ in fields}) != 1:
            return False
        if len({step for _, step in fields}) != 1 \
           and not all(tdmKDimStepIsAddrInc(ks, tc) for tc in group):
            return False
    return True


def tdmGroupPartner(ks, tc, fallback):
    """Return the other member of a two-member set whose members are both live, or `fallback`."""
    for group in tdmGrouping(ks).groups:
        if tc in group and len(group) == 2:
            if not all(tdmMemberIsLive(ks, member) for member in group):
                return fallback
            return group[0] if group[1] == tc else group[1]
    return fallback


class TdmArrangementNotEmittable(ValueError):
    """The writer cannot encode a grouping's wave partition."""


def _waveShares(numWaves, numMembers, layout):
    """(waves, numComp) for each member of a group of `numMembers`."""
    if numMembers <= 1:
        return ((tuple(range(numWaves)), numWaves),)
    if layout == "parity":
        # numComp is numWaves // numMembers, not the share length: at NumWaves=1
        # the odd member of a two-member group gets 0 components.
        numComp = numWaves // numMembers
        return tuple(
            (tuple(w for w in range(numWaves) if w % numMembers == i), numComp)
            for i in range(numMembers))
    if numMembers == 3:
        # The owner takes quarters 1-2 and each scale one more; on two waves both scales
        # land on wave 1, which issues MXSB after MXSA through one set (tdmStashedMembers).
        bounds = ((0, numWaves // 2), (numWaves // 2, numWaves * 3 // 4),
                  (numWaves * 3 // 4, numWaves))
        runs = tuple(tuple(range(lo, max(hi, lo + 1))) for lo, hi in bounds)
        return tuple((run, len(run)) for run in runs)
    # "block": contiguous shares, remainder handed to the leading members.
    base, extra = divmod(numWaves, numMembers)
    widths = tuple(base + (1 if i < extra else 0) for i in range(numMembers))
    starts = itertools.accumulate(widths, initial=0)
    return tuple((tuple(range(start, start + width)), width)
                 for start, width in zip(starts, widths))


def _setWaveShares(group, layout, numWaves, isLive):
    """(waves, numComp) for each member of one descriptor set, in member order.

    The set's waves split over its live members alone, by `layout` and in member
    order, so no wave of a set with a live member idles. A dead member gets no
    wave; with every member live this is the row's full split.
    """
    live = tuple(tc for tc in group if isLive(tc))
    shares = dict(zip(live, _waveShares(numWaves, len(live), layout)))
    return tuple(shares.get(tc, ((), 0)) for tc in group)


def tdmWaveShares(grouping, numWaves, isLive):
    """{member: (numComp, waves)} over every set of `grouping`.

    Reads nothing but its arguments: `isLive(tc)` says which members the
    problem carries.
    """
    shares = {}
    for group in grouping.groups:
        for tc, (waves, numComp) in zip(
                group, _setWaveShares(group, grouping.layout, numWaves, isLive)):
            # A later tuple repeating a member is a region step; the first names its seat.
            shares.setdefault(tc, (numComp, waves))
    return shares


def tdmWavePartition(ks, tc):
    """Return (`numComp`, wave indices) for tensor `tc`: (0, ()) when no wave issues it."""
    numWaves = ks.get("NumWaves", 1)
    shares = tdmWaveShares(tdmGrouping(ks), numWaves, functools.partial(tdmMemberIsLive, ks))
    if tc in shares:
        return shares[tc]
    # A tensor no row names: the default two-way parity. Metadata rides the
    # even arm, the one issueLoad admits it on.
    numComp = numWaves // 2
    isAArm = tc.endswith("A") or tc == "Metadata"
    return numComp, tuple(w for w in range(numWaves) if (w % 2 == 0) == isAArm)


def tdmStashedMembers(ks):
    """Live members that share a wave with an earlier member of their set, in set order.

    The set stays with the first member on that wave (tdmWaveResident). A stashed member keeps
    only a Group0-shaped stash: its enable word, LDS address and global address, programmed
    on every wave and disabled outside its share. It issues after the resident with the stash
    as its Group0 and the set's Group1 (and Group2), whose member fields are rewritten before
    the load and restored after it (KernelWriterAssembly._tdmStashedIssue). Only TDMFuse 2/3
    with both scales on two waves has one: MXSA and MXSB share wave 1.
    """
    if not tdmWaveSeparated(ks):
        return ()
    own = []
    for group in liveGroups(ks):
        taken = set()
        for tc in group:
            waves = set(tdmWavePartition(ks, tc)[1])
            if waves & taken:
                own.append(tc)
            taken |= waves
    return tuple(own)


def tdmWaveResident(ks, tc):
    """The member of `tc`'s set whose descriptor the set holds on `tc`'s waves.

    That is the first live member, in set order, whose waves include them; a stashed member
    issues after it on those waves. Any other member is its own resident.
    """
    waves = set(tdmWavePartition(ks, tc)[1])
    for member in tdmSetGroup(ks, tc) or ():
        if tdmMemberIsLive(ks, member) and waves <= set(tdmWavePartition(ks, member)[1]):
            return member
    return tc


def tdmScaleKGroups(ks, tc):
    """MatrixInstK-wide K-groups in scale `tc`'s DepthU tile, as the writer counts them; None for data."""
    if tc not in ("MXSA", "MXSB"):
        return None
    mxBlock = (ks.get("ProblemType") or {}).get("MXBlock%s" % tc[-1])
    instK, depthU = ks.get("MatrixInstK"), ks.get("DepthU")
    if not (mxBlock and instK and depthU):
        return None
    return (depthU // mxBlock) // (instK // mxBlock)


def tdmWaveComponents(ks, tc):
    """Return (`numComp`, WaveIdx right shift, wave offset) for tensor `tc`.

    A wave's component is (WaveIdx - offset) >> shift; a None shift means one
    component, so WaveIdx is unused. The offset is nonzero only for a run of
    waves that starts above wave 0, which no shift alone reaches. A scale on more
    waves than it has K-groups (tdmScaleKGroups) gives each K-group 1 << shift waves.
    On an evenly spaced run of waves (a power-of-two stride, e.g. the even waves 0,2,4,6)
    the shift also drops the stride bits, so the first wave of each K-group's run is
    component (WaveIdx - offset) >> shift.
    """
    numComp, waves = tdmWavePartition(ks, tc)
    kGroups = tdmScaleKGroups(ks, tc)
    if kGroups and numComp > kGroups and numComp % kGroups == 0:
        stride = waves[1] - waves[0]
        repeat = numComp // kGroups
        # A strided run carries MXSA/MXSB on every other wave under TDMFuse 0 and 1 (the two
        # groupings checked on hardware); TDMFuse 2/3 keep the row split, which
        # _validateMXScaleKGroupSplit rejects. It needs at least two K-groups: with one there is
        # no K-group axis for the row split to misplace.
        if (stride > 0 and stride & (stride - 1) == 0
                and (stride == 1 or (kGroups >= 2 and ks.get("TDMFuse", 0) in (0, 1)))
                and waves == tuple(range(waves[0], waves[0] + stride * numComp, stride))
                and repeat & (repeat - 1) == 0):
            # The writer's row split of a scale tile (numMxKGroups < numComp) is wrong wherever the
            # K tail or a partial tile cuts a piece, and its LDS layout is per-component rather than
            # the K-group-major layout the reader assumes. The extra waves repeat a K-group instead.
            return kGroups, (repeat.bit_length() - 1) + (stride.bit_length() - 1), waves[0]
    if numComp == 1:
        return numComp, None, 0
    if waves == tuple(range(numComp)):
        return numComp, 0, 0
    if numComp < 2:
        # numComp == 0: no wave carries this member, so the id is never read.
        return numComp, 1, 0
    if tuple(w >> 1 for w in waves) == tuple(range(numComp)):
        return numComp, 1, 0
    if waves == tuple(range(waves[0], waves[0] + numComp)):
        return numComp, 0, waves[0]
    raise TdmArrangementNotEmittable(
        "tensor %s rides waves %s over %d components, and no offset and right-shift of "
        "WaveIdx maps that onto components 0..%d: shifting by one gives %s"
        % (tc, waves, numComp, numComp - 1, tuple(w >> 1 for w in waves)))


def tdmGroupWaveRanges(ks, group):
    """`[(member index, first wave, wave count)]` for one set, or None where parity selects.

    None is the even/odd split of a two-member parity set, the one every shipped fused kernel
    emits; a contiguous range is what lets a set divide its waves unevenly.
    """
    if len(group) == 2 and tdmGrouping(ks).layout == "parity":
        return None
    ranges = []
    for index, tc in enumerate(group):
        waves = tdmWavePartition(ks, tc)[1]
        if waves != tuple(range(waves[0], waves[0] + len(waves))):
            raise TdmArrangementNotEmittable(
                "the range selector takes contiguous shares; %s rides waves %s" % (tc, waves))
        ranges.append((index, waves[0], len(waves)))
    return ranges


def tdmParityOrder(ks, group):
    """`(even member, odd member)` of a two-member parity set, from the wave partition."""
    if len(group) != 2:
        raise TdmArrangementNotEmittable(
            "a parity order needs exactly two members; %s has %d" % (group, len(group)))
    return tuple(group) if 0 in tdmWavePartition(ks, group[0])[1] else (group[1], group[0])


def tdmRidesEveryWave(ks, tc):
    """True when wave-separated TDM spreads tensor `tc` over every wave."""
    if not tdmWaveSeparated(ks):
        return False
    _, waves = tdmWavePartition(ks, tc)
    return waves == tuple(range(ks.get("NumWaves", 1)))


def tdmPairOnEveryWave(ks, tcA, tcB):
    """True when both tensors of a writer pair ride every wave, so neither needs a wave guard.

    A data tensor rides every wave when it is its set's only live member, and
    TDMFuse 1-3 without MX scales give both A and B such a set; the scale pair
    and every other row keep their guarded paths.
    """
    return tdmRidesEveryWave(ks, tcA) and tdmRidesEveryWave(ks, tcB)


def tdmHalfPlrMaskedIncs(ks, silenced=False):
    """Tensors whose own GlobalReadIncs HalfPLR's last-iteration mask zeroes.

    Parity and shared sets advance through a shadow increment, which the mask zeroes instead. A
    tensor that advances by its own increment loses it, while removeStagger still needs it to
    rebase that tensor's descriptor for the K tail: on more waves both members of an every-wave
    pair, the data tensor beside a shared scale set and a stashed scale there, and a lone scale
    on a parity row. One wave masks its increments in a temporary and keeps GlobalReadIncs, except
    on the subtile path, which zeroes every live tensor's own. Empty for HalfPLR 0.

    `silenced` asks for the loop model's mask instead, which zeroes the advance of every
    silenced prefetch whatever `_HalfPLR` says, and has no temporary on one wave either.
    """
    if silenced:
        if ks.get("NumWaves", 1) <= 1:
            return ("A", "B") + tdmLiveScales(ks)
    elif not ks.get("_HalfPLR"):
        return ()
    elif ks.get("NumWaves", 1) <= 1:
        return ("A", "B") + tdmLiveScales(ks) if ks.get("UseSubtileImpl") else ()
    if tdmSharedScaleSetActive(ks):
        return ("B" if tdmSharedScaleSetOwner(ks) == "A" else "A",) + tdmStashedMembers(ks)
    if tdmPairOnEveryWave(ks, "A", "B"):
        return ("A", "B")
    live = tdmLiveScales(ks)
    return tuple(live) if len(live) == 1 else ()


def tdmWaveGuard(ks, tc):
    """How a writer admits exactly the waves that carry `tc`.

    ("all",) every wave; ("none",) no wave; ("wave", w) wave w alone; ("below", n)
    waves 0..n-1; ("from", w) waves w..NumWaves-1; ("parity", r) the waves whose
    index is r modulo 2.
    """
    numWaves = ks.get("NumWaves", 1)
    _, waves = tdmWavePartition(ks, tc)
    if not waves:
        return ("none",)
    if waves == tuple(range(numWaves)):
        return ("all",)
    if len(waves) == 1:
        return ("wave", waves[0])
    if waves == tuple(range(len(waves))):
        return ("below", len(waves))
    if waves == tuple(range(waves[0], numWaves)):
        return ("from", waves[0])
    if waves == tuple(range(waves[0] % 2, numWaves, 2)):
        return ("parity", waves[0] % 2)
    raise TdmArrangementNotEmittable(
        "tensor %s rides waves %s of %d, which is neither one wave, a run touching the first "
        "or last wave, nor a parity class" % (tc, waves, numWaves))


def tdmWaveRangeText(ks, tc):
    """`tc`'s wave share as comment text: "wave 2", "waves 0-1", "waves 0,2"."""
    _, waves = tdmWavePartition(ks, tc)
    if len(waves) == 1:
        return "wave %d" % waves[0]
    if waves != tuple(range(waves[0], waves[-1] + 1)):
        return "waves %s" % ",".join(str(w) for w in waves)
    return "waves %d-%d" % (waves[0], waves[-1])
