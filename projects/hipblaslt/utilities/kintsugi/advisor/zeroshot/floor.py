# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The floor of a zero-shot library, the least its kernels assert of a size.

A kernel TensileLite derives carries size predicates. A leading free size is at least the
kernel's global read width, and with buffer loads or stores the operands lie within its 32-bit
offsets. Each predicate only grows with the read widths, the loop depth and the macro tile.
The floor is a short list of floor kernels holding the least values of the kernels the
generator derived in the requests recorded here, so each of those kernels asserts at least as
much as one of them. A size every floor kernel refuses is refused by each of them. The
hipBLASLt API accepts the request and no kernel derived serves it. ``shapes.domain`` leaves
such sizes out and records the floor with the generator's words.

The generator is asked, never copied. What a floor may claim is held to this standard.

E1. Every exclusion rests on requests made of the generator. Each answer is kept with what
    was asked, and the record (``evidence``) is written from them after the last request,
    whatever the order they were made in.
E2. The requests are all made of the oracle of the problem type the library is published
    with. They are

    (a) every seed the search starts from, as the search asks it (``Synthesis.requests``);
    (b) for each operand and family, every registry read width below the least the family
        derives (``_reads``);
    (c) for each family, every pair of tile and group products up to its reference's that is
        not above a pair already derived (``_stairs``), with the instruction laid either way
        on the macro tile where its two sides differ and the search lays it both ways
        (``_Probe.turned``);
    (d) for each family, the powers of two and then every registry depth below the least
        depth it derives (``_depth``), laid the same ways;
    (e) each buffer off beside every value the generator ties to it (``_buffers``);
    (f) every instruction shape of the generator's tables for the types, on its probe
        kernels (``_family``, ``Synthesis.floor_families``).

    A request is the parameters of a genome after the library's pins. What a pass names
    beyond a genome (a read, a buffer off, the split of 1 beside flat stores) is set after
    them. A kernel derived so may not carry a pin. It counts all the same, which can only
    lower the floor. (b) to (e) ask by what was derived so far, so they are run again until
    a round makes no request that was not made before. Should that take more than ``ROUNDS``
    rounds, nothing is claimed of reads, tiles and depth.
E3. An enumeration that runs out of its request budget claims nothing of its field (a 1 x 1
    tile, a read of one element), and a floor asked before the seeds are known claims
    nothing of reads, tiles and depth.
E4. One collection. The kernels these requests derive count with every kernel the search's
    oracle and the floor's had derived before, for whoever asked. Counting a kernel of the
    search's type can only lower the floor. The earlier kernels join once the floor's own
    requests have settled (``_join``), the passes run again where one joins, and the floor
    kernels are built once, from all of them, after the last request. No floor is returned
    that is above one of them. The certificate holds every kernel the two oracles derive
    afterwards, and every kernel the library publishes, against the floor
    (``Synthesis.floor_breaches``). One that asserts less than every floor kernel fails it,
    and the job reports what the floor leaves out as unverified. The domain is not widened
    after its sizes were drawn. A derivation is no kernel when it is below the floor and the
    assembler refuses it. Neither is one derived before the floor's requests, of a family
    they claim nothing of, that the assembler refuses.
E5. A library published as another problem type than the floor was asked of fails the same
    way, because nothing was asked of that type.

The floor is the least of the kernels derived in these requests, not of every kernel
TensileLite could derive. A kernel it derives only for a combination of genes outside E2 (a
tile at a depth that is neither on the seed lattice nor below it, a read on a kernel no
family was tried on and no seed is placed on, a seed kernel that derives only for reads the
search does not ask) is not excluded by evidence. E4 fails the certificate when a search
derives it.

A vector library has the one family of its seeds. Where TensileLite derives a
matrix-instruction shape for its type, the vector kernels do not bound those kernels, and no
floor is claimed. In a matrix-instruction library whose type also has vector kernels, those
the oracle derived are kernels of the type and count, as a family of their own, so the floor
is at or below them. That family is not enumerated, so no tile, depth or read of a vector
kernel is asked beyond the ones derived.
"""

from __future__ import annotations

import collections
import dataclasses

from .. import models
from . import genes as gene_module
from . import oracle as oracle_module
from . import shapes as shape_module

READS = tuple(shape_module.READS.values())
TILES = ("MacroTile0", "MacroTile1")
EXTENT = ("DepthU", *TILES)
BUFFERS = ("BufferLoad", "BufferStore")
# The element multiples decide the pointer shift of the load offsets, and the largest one
# derived gives the least shift.
MULTIPLES = ("AssertFree0ElementMultiple", "AssertFree1ElementMultiple")
# The gene that makes a macro tile side with the group side, wave tile or thread tile.
TILE_GENE = {"mi": "wt", "mac": "tt"}
SWAP = "swap"  # the gene that lays the two sides of a matrix instruction the other way
TILE_SIDE = 4  # the tile and group products of a side are asked at least up to here
TILE_REQUESTS = 8192  # requests spent on the tiles of a family before it claims nothing
READ_REQUESTS = 8192  # requests spent on the reads of an operand before it claims nothing
ROUNDS = 8  # times the passes are run until one round asks nothing new, else nothing is claimed
DEPTH_BATCH = 16  # registry depths asked at once, while all of them are refused
LATTICE_BATCH = 8  # kernels of the tile lattice asked at once for a power-of-two depth
# What the generator ties to the buffers. That is the prefetching read path to loads, and the
# split and persistent execution to stores.
LOAD_PREFETCH = (0, 1, 2)
STORE_SPLITS = ({}, {"GlobalSplitU": 1})
PERSISTENT = 3
# The parameters of a request that say how a buffer was turned off.
BUFFER_KEYS = (*BUFFERS, "PrefetchGlobalRead", "GlobalSplitU", "StreamK")
KEPT_ON = "asked for it off, TensileLite derives the kernel with it on"
# What a kernel with each buffer checks of a size, in words, and the predicate.
OFFSETS = {
    "BufferLoad": ("the load of A or B", "BufferLoadOffsetLimitCheck"),
    "BufferStore": ("the store of D", "BufferStoreOffsetLimitCheck"),
}
# The family of the vector kernels TensileLite derived for a matrix-instruction library.
VECTOR = ("vector",)
SEEDS = ("seed",)  # the pass that asks the seeds
ASSEMBLER = "the assembler: "  # before the refusal of a kernel the generator derived
UNBUILT = "the assembler does not have the instruction"  # in place of a family's reference
UNCLAIMED = (
    "the seeds of the search were not given: nothing is claimed of the reads, the tiles and "
    "the depth"
)
UNSETTLED = (
    f"the requests did not settle in {ROUNDS} rounds: nothing is claimed of the reads, the "
    "tiles and the depth"
)
SOURCE = (
    "TensileLite's generator, asked through the library's oracle after its pins; a read, a "
    "buffer off and the split beside flat stores are set last (advisor/zeroshot/floor.py)"
)
RULE = (
    "a size is outside only when every one of these kernels refuses it "
    "(models.runtime_predicates): each predicate only grows with these fields, and every "
    "kernel TensileLite derived for the library in the requests recorded asserts at least "
    "as much as one of them; a kernel derived later that asserts less fails the certificate"
)


def _why(certificates):
    """``{reason: count}`` of the first reason of each refused certificate. The reason is the
    generator's own or, for a kernel it derived and the assembler refused when the earlier
    kernels joined, the assembler's, marked as such (``ASSEMBLER``)."""
    counts = {}
    for certificate in certificates:
        if not certificate.legal:
            text = str((certificate.reasons or ["refused without a reason"])[0])[:300]
            counts[text] = counts.get(text, 0) + 1
    return counts


def _merge(counts, more):
    for text, count in more.items():
        counts[text] = counts.get(text, 0) + count


def _top(counts, limit=3):
    """The most frequent reasons first; ties in text order, whatever the hash seed."""
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit])


def _factors(product):
    return [(size, product // size) for size in range(1, product + 1) if product % size == 0]


def _once(genomes):
    return [genome for index, genome in enumerate(genomes) if genome not in genomes[:index]]


_Use = collections.namedtuple("_Use", "family genome extra")
# A kernel an oracle derived before the floor was asked. It has its instruction shape (none
# for a vector kernel), its certificate, the assembler of its oracle (the floor's own without
# one) and whether that oracle is the one the floor is asked of.
Known = collections.namedtuple("Known", "shape certificate assembles mine", defaults=(None, True))


class _Probe:
    """Requests of one library's generator, and the one collection of the kernels derived
    for it. Every request goes to one oracle, that of the problem type the library is
    published with, and is made once. A pass that asks it again is given the answer kept.

    The answer to each request is kept (``answers``), and each pass keeps how it asked the
    requests it made, as the genome and what it set on it (``passes``). The record of a floor
    is written from them after the last request, whatever the order the passes ran in. The
    collection (``kernels``) is every legal answer, and what the oracles had derived before
    (``_join``). The passes look at it only to choose what to ask next; the floor is read
    from it once, at the end.
    """

    def __init__(self, search, oracle=None, seeds=()):
        self.search = search
        self.oracle = oracle or search.oracle
        self.instruction = search.instruction if search.mode == "mi" else None
        self.space = gene_module.Space(
            search.mode, search.arch, wavefront=32 if search.oracle.facts["wave32"] else 64
        )
        self.tile = TILE_GENE[search.mode]
        self.prefetches = sorted({genome["pgr"] for genome in seeds if "pgr" in genome})
        self.answers = {}  # request -> certificate
        self.passes = {}  # pass -> {request: _Use}, in the order it first asked them
        # request -> [family, state, whether every request for it named a read, whether the
        # floor's oracle derived it]; a kernel the oracles derived before is kept under its
        # place among those (``_join``), named by no request of this floor (None).
        self.kernels = {}
        self.dropped = set()  # the requests whose kernel is none because the assembler refused it
        self.rejected = {}  # id of a certificate the assembler refused -> its refusal
        self.cut = {}  # pass -> where it ran out of requests, so its field claims nothing

    @property
    def requests(self):
        return len(self.answers)

    @property
    def states(self):
        return [(family, state) for family, state, *_ in self.kernels.values()]

    def family(self, genome):
        """The kernel family of a genome, its instruction shape, and ``()`` for the search's
        own shape (the family of the seeds) and for a vector kernel."""
        shape = tuple(genome.get("mi") or ())
        return () if shape == tuple(self.instruction or ()) else shape

    def base(self, genome):
        """``genome`` as the generator reads it by default, which is a narrow-read genome of a
        matrix-instruction library without its read gene. A vector genome names its reads,
        and keeps them."""
        if self.instruction and genome.get("grvw"):
            return {key: value for key, value in genome.items() if key != "grvw"}
        return genome

    def _made(self, tag, genomes, params, extras, limit=None):
        """The certificates of ``params``, asked for pass ``tag`` (``genomes`` with ``extras``
        set on them); None, with nothing asked, when the pass would then have asked more
        than ``limit`` requests."""
        keys = [oracle_module.genome_key(item) for item in params]
        asked = self.passes.setdefault(tag, {})
        if limit is not None and len({*asked, *keys}) > limit:
            return None
        fresh = {key: item for key, item in zip(keys, params) if key not in self.answers}
        for key, answer in zip(fresh, self.oracle.derive_many(list(fresh.values()))):
            if id(answer) in self.rejected:
                # The oracle kept this answer, and the assembler refused it (``_join``). It
                # stays no kernel, in the assembler's words, not the generator's.
                why = ASSEMBLER + self.rejected[id(answer)]
                answer = oracle_module.Certificate(answer.genome, False, [why])
            self.answers[key] = answer
        for key, genome, extra in zip(keys, genomes, extras):
            use = asked.setdefault(key, _Use(self.family(genome), genome, extra))
            named = any(name in (extra or {}) for name in READS)
            named = named or bool(self.instruction and genome.get("grvw"))
            if self.answers[key].legal and key not in self.dropped:
                state = self.answers[key].state
                kernel = self.kernels.setdefault(key, [use.family, state, named, True])
                kernel[2] = kernel[2] and named  # derived by a request that named no read
        return [self.answers[key] for key in keys]

    def ask(self, tag, genomes, extra=None, limit=None):
        """Certificates of ``genomes`` with ``extra`` set as asked, after the pins. A genome
        that names an instruction shape is asked as a kernel of that shape; one given as
        ``(genome, reads)`` is asked with those reads, which ``extra`` overrides."""
        pairs = [genome if isinstance(genome, tuple) else (genome, None) for genome in genomes]
        params, extras = [], []
        for genome, reads in pairs:
            item = self.search.params([genome], genome.get("mi") or self.instruction)[0]
            extras.append({**(reads or {}), **(extra or {})} or None)
            params.append(dict(item, **extras[-1]) if extras[-1] else item)
        return self._made(tag, [genome for genome, _ in pairs], params, extras, limit)

    def ask_seeds(self, genomes):
        """``(genome, certificate)`` of seed genomes, asked as the search asks them
        (``Synthesis.requests``)."""
        if not genomes:
            return []
        asked, params = self.search.requests(genomes)
        return list(zip(asked, self._made(SEEDS, asked, params, [None] * len(asked))))

    def asked(self, tag):
        """``(use, certificate)`` of the requests of a pass, in the order it asked them."""
        return [(use, self.answers[key]) for key, use in self.passes.get(tag, {}).items()]

    def drop(self, family):
        """Take what derived of a shape out of the collection, because the assembler was asked
        of each of these kernels and refused it."""
        self.dropped |= {key for key, kernel in self.kernels.items() if kernel[0] == family}
        self.kernels = {key: k for key, k in self.kernels.items() if key not in self.dropped}

    def least(self, name, family=None, named=None, mine=False):
        """The least value of a field among the kernels, of one family if given. With ``named``
        False it is among those a request derived that named no read at all, of either
        operand. With ``mine`` it is among those the floor's own oracle derived."""
        values = [
            state[name]
            for owner, state, how, own in self.kernels.values()
            if type(state.get(name)) is int
            and (family is None or family == owner)
            and (named is None or named is how)
            and (own or not mine)
        ]
        return min(values, default=None)

    def products(self, genome):
        return [genome[f"{self.tile}{side}"] * genome[f"wg{side}"] for side in (0, 1)]

    def turned(self, family, genome):
        """``genome`` as it is and, after it, with every other value of the swap gene the
        search tries. ``SourceSwap`` lays the two sides of a matrix instruction the other way
        on the macro tile, so a kernel with it has macro tiles that none without it has where
        the two sides differ. The values are those of the search's gene space, which holds
        what the target takes. ``genome`` alone for an instruction with equal sides, a vector
        family, and a search that has no gene space or does not search the gene."""
        shape, space = family.get("instruction") or (), getattr(self.search, "space", None)
        if len(shape) < 2 or shape[0] == shape[1] or space is None:
            return [genome]
        if SWAP not in space.genes or SWAP in space.inactive:
            return [genome]
        held = genome.get(SWAP, space.genes[SWAP].default)
        return [genome, *(dict(genome, **{SWAP: v}) for v in space.domains[SWAP] if v != held)]

    def admits(self, genome):
        """Whether the tile and group genes of ``genome`` are in the gene space."""
        genes = self.space.genes
        return all(
            self.space.admits(genes[f"{self.tile}{side}"], genome[f"{self.tile}{side}"])
            for side in (0, 1)
        ) and self.space.admits(genes["wg"], (genome["wg0"], genome["wg1"]))

    def depths(self, genome):
        """The depths a smaller tile of ``genome`` is asked at, as ``(near, far)``. Near are its
        own and twice it. Far are the depths a search starts from (the seed lattice) and every
        registry depth below them, because a tile may be one only some depths take."""
        domain = self.space.domains["du"]
        low, high = gene_module.SEED_OCTAVES[self.space.mode]["du"]
        near = [depth for depth in (genome["du"], 2 * genome["du"]) if depth in domain]
        far = [d for d in domain if d < low or (d <= high and d & (d - 1) == 0)]
        return near, [depth for depth in far if depth not in near]

    def tiles(self, genome, products):
        """The requests of ``genome`` whose tile and group genes multiply to ``products`` on
        the two sides, at each depth of ``depths``, the near ones and then the far ones."""
        shaped = []
        for tile0, group0 in _factors(products[0]):
            for tile1, group1 in _factors(products[1]):
                request = dict(genome, wg0=group0, wg1=group1)
                request[f"{self.tile}0"], request[f"{self.tile}1"] = tile0, tile1
                if self.admits(request):
                    shaped.append(request)
        return [
            [dict(request, du=depth) for request in shaped for depth in depths]
            for depths in self.depths(genome)
        ]

    def groups(self):
        """The smallest groups the gene space admits. That is one wave a side where it takes
        that, else the least thread grids of the registry (no vector kernel has a group of
        one)."""
        if self.space.admits(self.space.genes["wg"], (1, 1)):
            return [(1, 1)]
        grids = sorted(self.space.grids)
        return [
            g for g in grids if not any(o != g and o[0] <= g[0] and o[1] <= g[1] for o in grids)
        ]

    def lattice(self, genome):
        """``genome`` on the seed lattice of its tile genes, with the smallest groups and with
        its own, at every prefetch the seeds given carry and at its own. That is where a
        search starts, small tiles first."""
        low, high = gene_module.SEED_OCTAVES[self.space.mode][self.tile]
        sides = [side for side in range(low, high + 1) if side & (side - 1) == 0]
        prefetches = _once([*self.prefetches, genome["pgr"]])
        out = []
        for prefetch in prefetches:
            for group0, group1 in _once([*self.groups(), (genome["wg0"], genome["wg1"])]):
                for tile0 in sides:
                    for tile1 in sides:
                        request = dict(genome, wg0=group0, wg1=group1, pgr=prefetch)
                        request[f"{self.tile}0"], request[f"{self.tile}1"] = tile0, tile1
                        if self.admits(request):
                            out.append(request)
        return out


# --- the passes, which only ask and may be run again ------------------------------------------


def _family(probe, owner, kernels, assembles, final):
    """``(reference, legal, refused)`` of the kernels a family is tried on, in order. They are
    the first that derives and that the assembler takes (``assembles(certificate)`` is None),
    the genomes that derive, and ``{reason: count}`` of the others. The generator is asked of
    all, unless the first one's refusal is final (``final(reason, by_assembler)``), which is
    its own, by its instruction tables, or the assembler's, of the instruction itself. The
    assembler is asked of those that derive, in their order, until it takes one, and
    ``refused`` holds its words for the ones before that. ``reference`` is ``UNBUILT`` after
    its final refusal."""
    reference, legal, refused = None, [], {}
    for first, batch in ((True, kernels[:1]), (False, kernels[1:])):
        found = probe.ask(("family", owner), batch) if batch else ()
        for genome, certificate in zip(batch, found):
            if certificate.legal:
                legal.append(genome)
                why = assembles(certificate) if assembles and reference is None else None
                if why is None:
                    reference = reference or genome
                    continue
            else:
                why = str((certificate.reasons or ["refused without a reason"])[0])
            refused[why[:300]] = refused.get(why[:300], 0) + 1
            # ``final`` is told who refused, because the same words mean something else from
            # the other.
            if first and final and final(why, certificate.legal):
                return UNBUILT if certificate.legal else None, legal, refused
    return reference, legal, refused


def _variants(probe, owner):
    """The reads a family's tiles and depths are also asked with. That is each least read of
    the family that is narrower than its kernels read unasked, alone, and both together."""
    narrow = {}
    for name in READS:
        least = probe.least(name, owner)
        if type(least) is int and least != probe.least(name, owner, named=False):
            narrow[name] = least
    return [{name: width} for name, width in narrow.items()] + [narrow] * (len(narrow) == 2)


def _stairs(probe, family):
    """The smallest macro tiles of a family. They are the pairs of side products (tile gene
    times group gene) the generator derives a kernel for with no smaller pair derived, found
    by asking every pair from the smallest up to the reference kernel's (``TILE_SIDE`` a side
    at least), on the reference as the generator reads it by default and then laid each
    other way the search lays it (``_Probe.turned``), each way with steps of its own.

    Each pair is asked at the near depths (``_Probe.depths``), then, while none derives, at
    the far ones; at each as it is, then, while none derives, with each of ``_variants``.
    Returns the steps, per pair its products, a genome and the derived tile. Returns None when
    the requests ran out first (``TILE_REQUESTS``), and the family then claims nothing of its
    tile.
    """
    tag = ("tile", family["owner"])
    if tag in probe.cut:
        return None
    genome, variants = probe.base(family["reference"]), _variants(probe, family["owner"])
    sides = [max(product, TILE_SIDE) for product in probe.products(genome)]
    steps = []
    for laid in probe.turned(family, genome):
        below = sides[1] + 1  # a pair is a step only with a smaller second side
        for first in range(1, sides[0] + 1):
            for second in range(1, below):
                asks = [
                    (requests, extra)
                    for requests in probe.tiles(laid, (first, second))
                    for extra in (None, *variants)
                    if requests
                ]
                for requests, extra in asks:
                    found = probe.ask(tag, requests, extra, limit=TILE_REQUESTS)
                    if found is None:
                        probe.cut[tag] = [first, second]
                        return None
                    legal = [(g, c.state) for g, c in zip(requests, found) if c.legal]
                    if legal:
                        step = {"products": [first, second], "genome": legal[0][0]}
                        step.update({name: legal[0][1][name] for name in TILES})
                        if extra:
                            step["with"] = extra
                        steps.append(step)
                        below = second
                        break
                if below == second:
                    break
            if below == 1:
                break
    return steps


def _depth(probe, family):
    """The shallower loops of a family, in two passes below the least depth it derives.

    A depth may be one only some tiles take, so the powers of two are asked first on the
    whole seed lattice of the tile genes (``_Probe.lattice`` of the reference as the
    generator reads it, laid each way of ``_Probe.turned``), a few kernels at once, until
    one derives. Then every registry depth below is asked, ascending, on the family's
    smallest tile kernels as they derived, that reference and the lattice kernel found, and
    on the first of them with each of ``_variants``, a few depths at once, until one derives.
    """
    tag, owner = ("depth", family["owner"]), family["owner"]
    base, variants = probe.base(family["reference"]), _variants(probe, family["owner"])
    references = _once([*_smallest(family), (base, None)])
    lattice = [kernel for laid in probe.turned(family, base) for kernel in probe.lattice(laid)]
    for depth in (d for d in probe.space.domains["du"] if d & (d - 1) == 0):
        if depth >= probe.least("DepthU", owner):
            break
        for start in range(0, len(lattice), LATTICE_BATCH):
            batch = [dict(genome, du=depth) for genome in lattice[start : start + LATTICE_BATCH]]
            legal = [g for g, c in zip(batch, probe.ask(tag, batch)) if c.legal]
            if legal:
                references = _once([*references, (legal[0], None)])
                break
    depths = [d for d in probe.space.domains["du"] if d < probe.least("DepthU", owner)]
    start, count = 0, 1
    while start < len(depths):
        batch = depths[start : start + count]
        at = lambda kernels: [  # noqa: E731
            (dict(genome, du=depth), reads) for depth in batch for genome, reads in kernels
        ]
        found = probe.ask(tag, at(references))
        for extra in variants:
            found += probe.ask(tag, at(references[:1]), extra)
        if any(certificate.legal for certificate in found):
            break
        start, count = start + count, min(DEPTH_BATCH, 2 * count)


def _smallest(family):
    """The smallest tile kernels of a family, each as it was asked. That is ``(genome, the
    reads its request named)`` of the first kernel derived of each of its smallest tile pairs."""
    return [(step["genome"], step.get("with")) for step in family.get("steps") or ()]


def _targets(family, placed=()):
    """The kernels of a family that its reads and the buffers are asked on, as ``(genome,
    reads its request named)``. They are every kernel it was tried on that derives, its
    reference, its smallest tile kernels, and ``placed``."""
    tried = [(genome, None) for genome in (*family["legal"], family["reference"], *placed)]
    return _once([*tried, *_smallest(family)])


def _reads(probe, families, name, other, placed):
    """The narrower reads of one operand, family by family. Each registry width below the
    least the family derives is asked, ascending, on the family's kernels (``_targets``;
    ``placed`` holds, per family, the kernels its narrow-read seeds are placed on). A width is
    asked alone and, where no kernel derives it so, beside every registry width of the other
    operand, which a narrower read may need. Should the requests run out (``READ_REQUESTS``),
    the operand claims nothing."""
    tag = ("read", name)
    registry = gene_module.registry(name, probe.search.arch)
    widths = sorted(value for value in registry if type(value) is int and value > 0)
    for family in families if tag not in probe.cut else ():
        kernels = _targets(family, placed.get(family["owner"], ()))
        for width in widths:
            least = probe.least(name, family["owner"])
            if least is not None and width >= least:
                break
            for extras in ([{name: width}], [{name: width, other: beside} for beside in widths]):
                found = []
                for extra in extras:
                    answers = probe.ask(tag, kernels, extra, limit=READ_REQUESTS)
                    if answers is None:
                        probe.cut[tag] = width
                        return
                    found += answers
                if any(c.legal and c.state.get(name) == width for c in found):
                    break


def _buffers(probe, families):
    """Each buffer off beside every value of what the generator ties to it, on every kernel
    of every family (``_targets``). That is six requests a kernel, all of them made. Whether a
    kernel without a buffer exists is read from everything derived, at the end."""
    for family in families:
        kernels = _targets(family)
        for prefetch in LOAD_PREFETCH:
            genomes = [(dict(genome, pgr=prefetch), reads) for genome, reads in kernels]
            probe.ask(("buffer", "BufferLoad"), genomes, {"BufferLoad": False})
        for split in STORE_SPLITS:
            probe.ask(("buffer", "BufferStore"), kernels, {"BufferStore": False, **split})
        persistent = [(dict(genome, sk=PERSISTENT), reads) for genome, reads in kernels]
        probe.ask(("buffer", "BufferStore"), persistent, {"BufferStore": False})


# --- the floor of the collection --------------------------------------------------------------


def _minimal(kernels):
    """``kernels`` without repeats and without any that asserts at least as much as another,
    since it refuses whatever that one refuses."""
    extents = [[kernel[name] for name in EXTENT] for kernel in kernels]
    out = []
    for kernel, extent in zip(kernels, extents):
        covered = any(
            other != extent and all(a <= b for a, b in zip(other, extent)) for other in extents
        )
        if not covered and kernel not in out:
            out.append(kernel)
    return out


def _kernels(probe, reads, families=None):
    """The floor kernels of the whole collection, the least of everything derived, whoever
    asked for it and in whichever pass. ``reads`` is the least read of each operand whose
    read bounds a size. ``families`` is ``{family: whether every smaller tile of it was
    asked}``. A family whose smaller tiles were not all asked claims nothing of its tile,
    the kernels of a family that is not among them claim nothing of their depth either,
    and without ``families`` nothing is claimed of reads, tiles and depth at all."""
    derived = [state for _, state in probe.states]
    shared = dict(reads)
    for name in BUFFERS:
        shared[name] = not any(state.get(name) is False for state in derived)
    for name in MULTIPLES:
        values = [state[name] for state in derived if type(state.get(name)) is int]
        shared[name] = 1 if families is None else max(values, default=1)
    kernels = []
    for owner in dict.fromkeys(family for family, _ in probe.states):
        states = [state for family, state in probe.states if family == owner]
        depth, tiles = 1, [[1, 1]]
        if owner in (families or {}):
            depth = probe.least("DepthU", owner)
        if (families or {}).get(owner):  # every tile the generator derived for the family
            tiles = dict.fromkeys(tuple(state[name] for name in TILES) for state in states)
        for tile in tiles:
            kernel = dict(shared, DepthU=depth, **dict(zip(TILES, tile)))
            kernels.append({name: kernel[name] for name in (*reads, *EXTENT, *BUFFERS, *MULTIPLES)})
    return kernels


def _join(probe, known, unbuilt, assembles, kernels, claimed=None):
    """Count what the oracles derived before this floor was asked, for whoever asked it
    (``known``, a ``Known`` each or its fields), once the floor's own requests have
    settled. ``kernels`` holds the floor kernels of those requests, the one floor every
    kernel here is held against, whatever the order they come in. ``claimed`` holds the
    families those kernels claim a tile or a depth of, where they claim any.

    A kernel is judged by itself. It counts unless it brings that floor down and the
    assembler refuses it. One below the floor brings it down. So does one of a family that
    is not among ``claimed``, wherever it lies, because nothing is then claimed of any tile
    or depth (``_kernels``). Only where the assembler does not have the instruction of a
    shape at all (``unbuilt``) is every kernel of the shape none. A vector kernel of a
    matrix-instruction library is a kernel of its type like the others, of a family of its
    own (``VECTOR``), of which nothing further is asked. A matrix-instruction kernel of a
    vector library is asked of the assembler wherever it lies, and one it takes is a kernel
    the vector kernels do not bound.

    Returns the outcome of each kernel, ``(kernel, family, below, refusal)``, for the record
    to be written from once the last request is made. A certificate refused here stays
    refused, and a later request the oracle answers with it is told so (``_Probe._made``).
    """
    floor, outcomes = {"kernels": kernels}, []
    for item in counted(unbuilt, known):
        kernel = Known(*item)
        certificate, judge = kernel.certificate, kernel.assembles or assembles
        vector = not kernel.shape and probe.instruction is not None
        family = VECTOR if vector else probe.family({"mi": kernel.shape})
        below = bool(breaches(floor, [certificate.state]))
        foreign = bool(kernel.shape) and probe.instruction is None
        unclaimed = claimed is not None and family not in claimed
        why = judge(certificate) if (below or foreign or unclaimed) and judge else None
        if why is None:
            probe.kernels["known", len(outcomes)] = [family, certificate.state, None, kernel.mine]
        else:
            probe.rejected[id(certificate)] = why
        outcomes.append((kernel, family, below, why))
    return outcomes


def _join_record(outcomes):
    """The record of the kernels the oracles had derived before. It says how many count, how
    many of those are vector kernels of a matrix-instruction library and how many were below
    the floor of the floor's own requests, and lists each kernel left out, by its floor fields,
    with the first 300 characters of the assembler's refusal that leaves it out."""
    counted_ = [(family, below) for _, family, below, why in outcomes if why is None]
    entry = {"kernels": len(counted_)}
    entry["vector"] = sum(1 for family, _ in counted_ if family == VECTOR)
    entry["below"] = sum(1 for _, below in counted_ if below)
    fields = (*READS, *EXTENT, *BUFFERS, *MULTIPLES)
    left = [
        {"kernel": {n: k.certificate.state.get(n) for n in fields}, "refusal": why[:300]}
        for k, _, _, why in outcomes
        if why is not None
    ]
    if left:
        entry["left_out"] = left
        entry["not_assembled"] = {}
        for item in left:
            _merge(entry["not_assembled"], {item["refusal"]: 1})
    return entry


# --- the record, written from what was asked after the last request ----------------------------


def _steps(probe, name, owners=None):
    """What the read requests of an operand said (those of ``owners``' kernels), width by
    width. Each entry has how many asked for it, and the request that derived it or the
    generator's refusals."""
    steps = {}
    for use, certificate in probe.asked(("read", name)):
        if owners is None or use.family in owners:
            width = use.extra[name]
            step = steps.setdefault(width, {"asked": width, "requests": 0, "refused": {}})
            step["requests"] += 1
            if certificate.legal and certificate.state.get(name) == width:
                step.setdefault("derived_with", use.extra)
            _merge(step["refused"], _why([certificate]))
    for step in steps.values():
        if "derived_with" in step:
            del step["refused"]
        else:
            step["refused"] = _top(step["refused"])
    return [steps[width] for width in sorted(steps)]


def _read_record(probe, name, owners):
    """The record of one operand's read. ``default`` is the least read among the kernels a
    request derived that named no read at all, of either operand; a vector genome's own
    width is no such naming. ``narrower`` is what the families whose least read is the least
    of all (of ``owners``) were told of the widths below it, and of that least where a read
    request derived it. The refusals that explain a size left out are theirs. Every family's
    own record has all it was told."""
    least, default = probe.least(name), probe.least(name, named=False)
    entry = {"default": default, "requests": len(probe.passes.get(("read", name), ()))}
    seeds = [
        c.state.get(name) for use, c in probe.asked(SEEDS) if c.legal and use.genome.get("grvw")
    ]
    seeds = min((width for width in seeds if type(width) is int), default=None)
    if probe.instruction and seeds is not None and seeds != default:
        entry["narrow_seeds"] = seeds
    if ("read", name) in probe.cut:
        entry["cut_short_at"] = probe.cut["read", name]
    least_of = [owner for owner in owners if probe.least(name, owner) == least]
    entry["narrower"] = [
        step
        for step in _steps(probe, name, least_of)
        if least is None
        or step["asked"] < least
        or "derived_with" in step
        and step["asked"] == least
    ]
    entry["derived"] = least
    return entry


def _buffer_record(probe, name):
    """The record of one buffer. ``without`` says whether the oracle the floor is asked of
    derived a kernel that carries the buffer false, in any request. The floor's own flag is
    off also for such a kernel of another oracle (``_join``), which this does not count."""
    answers = [certificate for _, certificate in probe.asked(("buffer", name))]
    legal = [certificate for certificate in answers if certificate.legal]
    off = [certificate for certificate in legal if certificate.state.get(name) is False]
    entry = {"asked_of": probe.oracle.problem_name, "requests": len(answers)}
    entry["kept_on"] = len(legal) - len(off)
    if off:  # how the first request that derived a kernel without the buffer asked for it
        asked = off[0].genome
        entry["derived_off_with"] = {key: asked[key] for key in BUFFER_KEYS if key in asked}
    entry["refused"] = _top(_why(answers))
    kernels = probe.kernels.values()
    entry["without"] = any(state.get(name) is False for _, state, _, mine in kernels if mine)
    return entry


def _family_record(probe, family, enumerated=True):
    """The record of one family, with where it starts, what it was tried on, and what its tile
    and depth passes were told. ``tried.refused`` holds the generator's refusals of its
    kernels, and the assembler's of those that derived before the one it took."""
    owner = family["owner"]
    entry = {"instruction": family["instruction"], "reference": family["reference"]}
    entry["tried"] = {"kernels": len(family["kernels"]), "derived": len(family["legal"])}
    if family["refused"]:
        entry["tried"]["refused"] = _top(family["refused"])
    if family.get("unsearched"):
        # Why the search has no kernel of the family. Where that is its probe kernel, the
        # family may rest on another kernel of the shape.
        entry["unsearched"] = family["unsearched"]
        if family.get("unsearched_probe") and family["reference"] != family["kernels"][0]:
            entry["unsearched"] += "; another kernel of it derives"
    if not enumerated:
        return entry
    tiles = [certificate for _, certificate in probe.asked(("tile", owner))]
    depths = [certificate for _, certificate in probe.asked(("depth", owner))]
    entry["tiles"] = {
        "requests": len(tiles),
        "depths": sum(probe.depths(probe.base(family["reference"])), []),
        "steps": family["steps"],
        "refused": _top(_why(tiles)),
    }
    if ("tile", owner) in probe.cut:
        entry["tiles"]["cut_short_at"] = probe.cut["tile", owner]
    # The least depth of the family's kernels that another pass asked for, and what the
    # depth pass derived below it.
    elsewhere = set()
    for tag, asked in probe.passes.items():
        if tag != ("depth", owner):
            elsewhere |= {key for key, use in asked.items() if use.family == owner}
    elsewhere = [
        probe.answers[key].state["DepthU"] for key in elsewhere if probe.answers[key].legal
    ]
    found = [certificate.state["DepthU"] for certificate in depths if certificate.legal]
    entry["DepthU"] = {"default": min(elsewhere, default=None), "requests": len(depths)}
    if found and (not elsewhere or min(found) < min(elsewhere)):
        entry["DepthU"]["derived_at"] = min(found)
    entry["DepthU"]["refused"] = _top(_why(depths))
    entry["DepthU"]["derived"] = probe.least("DepthU", owner)
    entry["narrower"] = {name: _steps(probe, name, [owner]) for name in READS}
    return entry


def _floor(probe, kernels, problem_type, types, evidence, discarded):
    # The type every request was asked of, by name and by its resolved fields. A floor says
    # which one, so the published type can be told from it (``Synthesis.floor_published``).
    evidence.update(
        requests=probe.requests,
        asked_of=probe.oracle.problem_name,
        asked_type=probe.search.resolved_type(probe.oracle),
    )
    if discarded:  # the instruction shapes that are no family, in the generator's words
        evidence["discarded"] = discarded
    floor = {
        "kernels": _minimal(kernels),
        "problem_type": problem_type,
        "types": types,
        "rule": RULE,
        "source": SOURCE,
        "evidence": evidence,
    }
    # The floor is the least of its collection. Should a kernel of it be below, the floor
    # was built wrongly, and what it leaves out may have a kernel, so no floor is returned.
    below = breaches(floor, [state for _, state in probe.states])
    if below:
        raise RuntimeError(f"the kernel floor is above a kernel it was built from: {below}")
    floor["no_kernel"] = no_kernel(floor)
    return floor


def derive(
    search, families, oracle=None, seeds=None, assembles=None, final=None, notes=None, known=()
):
    """The floor of ``search`` (a ``Synthesis`` whose mode is chosen), JSON-ready, or None
    when nothing is claimed. That is when no kernel of the search's own family derives, or
    the library is a vector one whose type has a matrix-instruction kernel. ``notes`` is told
    why.

    ``families`` are the kernel families to ask about, the search's own first. Each names its
    ``instruction`` shape (none for vector kernels), the ``kernels`` to try in order, why
    the search has no kernel of it (``unsearched``; ``unsearched_probe`` where that is said
    of its first kernel) and whether it is ``foreign`` to the kernels the library is built
    from. A family exists when one of its kernels derives and ``assembles(certificate)`` is
    None. The first such kernel is its reference, where its tiles and depths start, and
    every kernel of it that derives is asked for its reads and the buffers. The search's own
    family may also start from the first seed of its instruction that derives.
    ``final(reason, by_assembler)`` says whether a refusal of a shape's first kernel is one
    after which no other kernel of the shape is asked.

    ``oracle`` is the oracle of the problem type the library is planned to be published with.
    Every request here is asked of it, whatever the search's own type, because the floor is
    one of the published library. ``seeds`` are the genomes the search starts from. They are
    asked as the search asks them and count like every kernel derived here, so no seed kernel
    is below the floor; the oracle keeps each answer, so the search pays nothing for them a
    second time, unless the library is published as another type than it is searched as.
    Without them (None) a floor would rest on a few kernels the search may undercut at its
    first step, so nothing is then claimed of the reads, the tiles and the depth, and only
    the buffers are asked.

    ``known`` is ``(instruction shape, certificate)`` of the kernels the oracle derived
    before, for whoever asked (``Synthesis.derived_kernels``). They count like those
    derived here (``_join``). The floor is computed once, from all of it, after the last
    request, and is checked against all of it before it is returned.
    """
    seeds = seeds or None  # no seed is as none given, so nothing is claimed of what they bound
    probe = _Probe(search, oracle, seeds or ())
    vector = probe.instruction is None
    found = []
    for family in families:
        shape = family.get("instruction") or probe.instruction
        owner = probe.family({"mi": shape})
        reference, legal, refused = _family(probe, owner, family["kernels"], assembles, final)
        if reference in (None, UNBUILT) and found:
            probe.drop(owner)  # the assembler was asked of each that derived, and took none
        found.append(dict(family, instruction=shape, owner=owner, legal=legal, refused=refused))
        found[-1]["reference"] = reference
    wide = [genome for genome in seeds or () if vector or not genome.get("grvw")]
    narrow = [genome for genome in seeds or () if not vector and genome.get("grvw")]
    asked = dict(zip(map(id, (*wide, *narrow)), (*probe.ask_seeds(wide), *probe.ask_seeds(narrow))))
    if found[0]["reference"] is None:
        # For the search's own family, the first seed of its instruction that derives stands
        # for it, in the order of the seeds, a narrow-read one as the search asks it.
        fits = (
            genome
            for genome, certificate in (asked[id(seed)] for seed in seeds or ())
            if probe.family(genome) == ()
            and certificate.legal
            and not (assembles and assembles(certificate))
        )
        found[0]["reference"] = next(fits, None)
    families, discarded, foreign, unbuilt = [], {}, [], []
    for family in found:
        if family["reference"] in (None, UNBUILT):
            discarded[str(family["instruction"])] = family["refused"]
            unbuilt += [str(family["instruction"])] * (family["reference"] == UNBUILT)
        elif family.get("foreign"):
            foreign.append(family["instruction"])
        else:
            families.append(family)

    def unclaimed_for(shapes):
        """No floor. A note says why, which is no certificate reason, for nothing failed."""
        why = "no kernel of the search's own family derives for the published problem type"
        if shapes:
            why = (
                "TensileLite derives matrix-instruction kernels the search cannot use "
                f"({', '.join(map(str, shapes))}), and the vector kernels do not bound them"
            )
        if notes is not None:
            notes.append(f"no floor of the size domain is claimed: {why}")

    if foreign or found[0]["reference"] in (None, UNBUILT):
        return unclaimed_for(foreign)
    transposes = ("TransposeA", "TransposeB")
    problem_type = {name: bool(search.logic_type.get(name)) for name in transposes}
    types = dataclasses.asdict(search.types)
    unit = dict.fromkeys(shape_module.AXES, 1)
    # A read is asserted where it bounds a size, and the one implementation says where.
    bounding = [
        name
        for name in READS
        if models.runtime_predicates({name: 2}, unit, problem_type, models.Types(**types))
    ]
    owners = [family["owner"] for family in families]

    def held(owner=None):
        """The reads the kernels of one family hold at least (of all families without one),
        where a read bounds a size. That is the least derived, or one element where the
        narrower widths of an operand were not all asked. That happens when its requests ran
        out, or the least of all is that of kernels no read was asked of (a family that is not
        enumerated), so that no refusal stands behind the sizes it would leave out. Of all
        families the bound is taken twice, from every kernel and from those of the floor's own
        oracle, and is the smaller, because a kernel of another oracle may bring it down and
        never up."""
        reads = {}
        for name in bounding:
            widths = []
            for mine in (False,) if owner is not None else (False, True):
                width = probe.least(name, owner, mine=mine)
                asked = owner is not None or any(
                    probe.least(name, o, mine=mine) == width for o in owners
                )
                widths.append(1 if ("read", name) in probe.cut or not asked else width)
            if all(type(width) is int for width in widths):
                reads[name] = min(widths)
        return reads

    def claims():
        """``{family: whether every smaller tile of it was asked}``; the vector kernels of a
        matrix-instruction library with every tile they have, at their least depth."""
        return {**{f["owner"]: bool(f.get("steps")) for f in families}, VECTOR: True}

    unclaimed = lambda: _kernels(probe, dict.fromkeys(bounding, 1))  # noqa: E731
    if seeds is None:
        _buffers(probe, families)
        kernels = unclaimed
        joined = _join(probe, known, unbuilt, assembles, _minimal(kernels()))
        evidence = {"families": [_family_record(probe, f, False) for f in families]}
        evidence["unclaimed"] = UNCLAIMED
    else:
        # The kernels the narrow-read seeds are placed on, by family. The reads of an operand
        # that bounds a size are asked on those too.
        placed = {}
        for genome, _ in probe.ask_seeds(narrow):
            placed.setdefault(probe.family(genome), []).append(probe.base(genome))
        placed = {owner: _once(genomes) for owner, genomes in placed.items()}
        kernels = lambda: _kernels(probe, held(), claims())  # noqa: E731
        joined, settled = None, False
        # Each pass asks by what the collection holds, so the passes are run again until a
        # round makes no request that was not made before. Every list is then whole.
        for rounds in range(1, ROUNDS + 1):
            before = probe.requests
            for family in families:
                family["steps"] = _stairs(probe, family)
                _depth(probe, family)
            for name, other in zip(READS, reversed(READS)):
                _reads(probe, families, name, other, placed if name in bounding else {})
            _buffers(probe, families)
            if probe.requests != before:
                continue
            if joined is None:
                # The floor's own requests have settled. What the oracles derived before
                # joins here, each kernel held against that one floor. Where any joins, the
                # passes run again, for it may be one they ask by.
                joined = _join(probe, known, unbuilt, assembles, _minimal(kernels()), claims())
                if any(why is None for *_, why in joined):
                    continue
            settled = True
            break
        if not settled:  # nothing is claimed of reads, tiles and depth
            kernels = unclaimed
        if joined is None:
            joined = _join(probe, known, unbuilt, assembles, _minimal(kernels()))
        evidence = {name: _read_record(probe, name, owners) for name in READS}
        evidence["families"] = [_family_record(probe, family) for family in families]
        for family, record in zip(families, evidence["families"]):
            record["reads"] = held(family["owner"])  # the least reads of the family's own
        legal = lambda found: sum(1 for _, certificate in found if certificate.legal)  # noqa: E731
        evidence["seeds"] = {
            "asked": len(seeds),
            "derived": legal(probe.ask_seeds(wide)) + legal(probe.ask_seeds(narrow)),
            "narrow": {"asked": len(narrow), "derived": legal(probe.ask_seeds(narrow))},
        }
        evidence["rounds"] = rounds
        if not settled:
            evidence["unclaimed"] = UNSETTLED
    for name in BUFFERS:
        evidence[name] = _buffer_record(probe, name)
    # A matrix-instruction kernel the assembler takes, in the collection of a vector
    # library. The vector kernels do not bound it, and no floor is claimed.
    shapes = [kernel.shape for kernel, _, _, why in joined if why is None and kernel.shape]
    if vector and shapes:
        return unclaimed_for(_once([list(shape) for shape in shapes]))
    evidence["references"] = _once([k for f in families for k, _ in _targets(f)])
    evidence["derived_before"] = _join_record(joined)
    if unbuilt:  # the shapes whose instruction the assembler does not have
        evidence["unbuilt"] = unbuilt
    return _floor(probe, kernels(), problem_type, types, evidence, discarded)


def counted(unbuilt, known):
    """``known`` (each an instruction shape, then its kernel) without the kernels of a shape
    whose instruction the assembler does not have (``unbuilt``, as a floor's evidence keeps
    it). Every kernel of such a shape carries the instruction, and is none. A kernel of any
    other shape is judged by itself."""
    return [item for item in known if str(list(item[0])) not in unbuilt]


def least(floor):
    """The least value of each field over the floor kernels, which every kernel of the library
    asserts at least, field by field (a necessary condition; the kernels decide a size)."""
    kernels = floor["kernels"]
    out = dict(kernels[0])
    for name in EXTENT:
        out[name] = min(kernel[name] for kernel in kernels)
    return out


def _words(entry):
    """The generator's most frequent refusal, which is why no kernel asserts less."""
    refused = entry.get("refused") or {}
    return next(iter(refused), KEPT_ON if entry.get("kept_on") else "")


def no_kernel(floor):
    """The sizes a floor leaves out, in plain language, each with the predicate that refuses
    them, the generator's words for why no kernel asserts less, and what the API does."""
    kernels, evidence, out = floor["kernels"], floor["evidence"], []
    least_sizes = shape_module.least_sizes(floor)
    corner = dict(dict.fromkeys(shape_module.AXES, 1), **least_sizes)
    for axis, value in least_sizes.items():
        if value > 1:
            steps = evidence[shape_module.READS[axis]]["narrower"]
            refused = [step for step in steps if step.get("refused")]
            out.append(
                {
                    "sizes": f"{axis.upper()} < {value}",
                    "rule": shape_module.no_kernel_reason({**corner, axis: value - 1}, floor),
                    "why": _words(refused[-1]) if refused else "",
                    "api": "accepted",
                }
            )
    loops = "; ".join(
        f"DepthU {kernel['DepthU']} with macro tile {kernel['MacroTile0']} x {kernel['MacroTile1']}"
        for kernel in kernels
    )
    # One condition, as the domain applies it. Each floor kernel may fail another check.
    checks = [(name, OFFSETS[name]) for name in BUFFERS if kernels[0][name]]
    if checks:
        out.append(
            {
                "sizes": "every floor kernel fails a 32-bit buffer offset check ("
                + " or ".join(what for _, (what, _) in checks)
                + f"); the floor kernels: {loops}",
                "rule": " or ".join(rule for _, (_, rule) in checks),
                "why": "; ".join(_words(evidence[name]) for name, _ in checks),
                "api": "accepted",
            }
        )
    return out


def breaches(floor, states):
    """What derived kernels (``states``) assert below ``floor``. Each must assert at least as
    much, field by field, as some floor kernel. A floor the generator undercuts is no lower
    bound, and the sizes it left out may have had a kernel."""
    kernels, found = floor["kernels"], {}
    first = kernels[0]  # the reads, the buffers and the multiples are those of every kernel
    for state in states:
        for name in READS:
            lowest, value = first.get(name), state.get(name)
            if type(lowest) is int and type(value) is int and value < lowest:
                found[name] = min(value, found.get(name, value))
        for name in BUFFERS:
            if first[name] and state.get(name) is False:
                found[name] = False
        for read, name in zip(READS, MULTIPLES) if first["BufferLoad"] else ():
            # The pointer shift of a buffer load (``models.offset_limit``) is the read width
            # of an operand read more of at once than its element multiple, else none. A
            # kernel that shifts less than the floor counts on is below it.
            values = [first.get(read), first.get(name), state.get(read), state.get(name)]
            if all(type(value) is int for value in values):
                counted_on = first[read] if first[name] < first[read] else 0
                shifted = state[read] if state[name] < state[read] else 0
                if shifted < counted_on and state[name] > first[name]:
                    found[name] = max(state[name], found.get(name, state[name]))
        extent = [state.get(name) for name in EXTENT]
        if all(type(value) is int for value in extent) and not any(
            all(kernel[name] <= value for name, value in zip(EXTENT, extent)) for kernel in kernels
        ):
            found["tile"] = min(extent, found.get("tile", extent))
    out = [
        f"a derived kernel has {name} {value}, "
        f"{'above' if name in MULTIPLES else 'below'} the floor's {first[name]}"
        for name, value in sorted(found.items())
        if name != "tile"
    ]
    if "tile" in found:
        depth, tile0, tile1 = found["tile"]
        out.append(
            f"a derived kernel has DepthU {depth} with macro tile {tile0} x {tile1}: no floor "
            "kernel asserts as little"
        )
    return out
