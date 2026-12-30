# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A stub generator and assembler for the feature probe of a gene space, and a serial probe
that asks one request at a time.

The verdict on a genome is a rule on its genes, written so that a probe meets every outcome it
records. A spawned helper imports this module by name, so the stub lives here.
"""

import hashlib
import json
import time

from kintsugi.advisor.zeroshot import oracle as oracle_module

from . import helper_cases

SHAPES = ([16, 16, 16, 1], [16, 16, 32, 1], [32, 32, 8, 1])
NOT_ASSEMBLED = "invalid operand for instruction"


class Quiet(int):
    """An integer whose ``repr`` is the same for every value, and whose ``str`` is its
    number. A key made of their ``repr`` cannot tell two such values of a domain apart."""

    def __repr__(self):
        return "n"

    def __str__(self):
        return int.__repr__(self)


class Mute(Quiet):
    """An integer that has no ``repr`` at all; its ``str`` is its number."""

    def __repr__(self):
        raise RuntimeError("this value has no repr")


def nameless():
    """An error whose type cannot be asked for its name."""

    class Unnamed(type):
        @property
        def __name__(cls):
            raise RuntimeError("this error's type has no name")

    class Nameless(Exception, metaclass=Unnamed):
        pass

    return Nameless("the stub assembler failed, and its error has no name")


def tile(genome):
    """The two tile genes of a genome of either kernel family."""
    return [genome.get(f"wt{side}", genome.get(f"tt{side}")) for side in (0, 1)]


def verdict(genome):
    """``(reasons, state)`` of a compact genome, that is, why the stub generator refuses it, or
    else the state it derives.

    - ``dtl`` is refused, in words that differ between genomes;
    - ``ldstr`` is refused without a persistent kernel (``sk``), so taken only beside one;
    - ``lsu`` is refused above 4; 4 derives and never assembles (``refusal``);
    - ``tlds`` 1 is what the default resolves to; 2 derives on a large first tile only;
    - ``dtvb`` is derived without the value unless ``dtva`` is set too;
    - ``subtile`` is derived without the value unless the kernel is persistent, and then
      assembled on some instruction shapes only;
    - ``swap`` derives, and assembles for some kernels only;
    - ``dual`` is derived without the value on an odd first tile.
    """
    first, second = tile(genome)
    stream = genome.get("sk", 0)
    if genome.get("dtl"):
        isa = "this ISA" if (first + genome["wg0"]) % 3 else "any ISA"
        return [f"DirectToLds {genome['dtl']} is not supported on {isa}"], None
    if genome.get("ldstr") and not stream:
        return ["LDSTrInst needs a persistent kernel"], None
    if genome.get("lsu", 1) > 4:
        return ["LoopIters need to greater than 0"], None
    if genome.get("tlds", -1) == 2 and first < 8:
        return [f"TransposeLDS 2 needs a first tile of 8, not {first}"], None
    assignment = {4: "DynamicWorkQueue", 5: "Hybrid"}.get(stream, "StaticGrid")
    state = {
        "Tile": [first, second, genome["wg0"], genome["wg1"], genome["du"]],
        "MatrixInstruction": list(genome.get("mi") or SHAPES[0]),
        "LocalSplitU": genome.get("lsu", 1),
        "TileProcessingStrategy": "StreamK" if stream else "None",
        "WorkAssignment": assignment,
        "DirectToLds": 0,
        "DirectToVgprA": bool(genome.get("dtva")),
        "DirectToVgprB": bool(genome.get("dtvb") and genome.get("dtva")),
        "SourceSwap": bool(genome.get("swap")),
        "UseSubtileImpl": bool(genome.get("subtile") and stream),
        "TransposeLDS": genome["tlds"] if genome.get("tlds", -1) != -1 else 1,
        "LDSTrInst": bool(genome.get("ldstr")),
        "UseDualFMAC": bool(genome.get("dual") and first % 2 == 0),
    }
    return [], state


def refusal(state):
    """Why the stub assembler refuses the kernel of a derived ``state``, else None."""
    if state["LocalSplitU"] == 4:
        return f"{NOT_ASSEMBLED}: a split of 4"
    if state["SourceSwap"] and state["Tile"][2] > state["Tile"][3]:
        return f"{NOT_ASSEMBLED}: swapped sources of a tall group"
    if state["UseSubtileImpl"] and state["MatrixInstruction"][2] == 16:
        return f"{NOT_ASSEMBLED}: a subtile of a 16-deep instruction"
    return None


class ProbeOracle(helper_cases.StubOracle):
    """An oracle of the stub generator above, with its assembler. A derivation sleeps a
    moment that depends on the genome, so that work spread over processes finishes out of
    order. ``assembled`` lists what this process assembled, and ``beside`` what it assembled
    while a helper of its pool still had work.

    A genome that carries ``trap`` fails, in whichever process meets it:

    - with ``[how, gene, value]``, when its kernel with that value of the gene is assembled,
      in the way ``how`` names (listed below);
    - with ``"derive"``, when it is derived with ``ldstr`` beside ``sk`` (with
      ``"derive-exit"`` the generator exits there);
    - with ``"helper"``, when a helper derives it at all.

    The ways ``how`` names are ``"assemble"`` (the tool fails without a diagnostic),
    ``"files"`` (its source cannot be written), ``"exit"`` (the generator exits while the
    kernel is written again), ``"crowded"`` (the tool fails in a helper only, as when too many
    run at once), ``"flaky"`` (it fails in a helper and, in the owner, ``owner_failures`` more
    times), ``"mute"`` (a helper only fails, with an error that cannot be printed),
    ``"nameless"`` (the same with an error whose type cannot be asked for its name),
    ``"twice"`` (the tool fails in a helper, and in the owner from its second attempt on),
    ``"beside"`` (it fails in the owner only, and only while a helper still has work) and
    ``"reread"`` (it fails in a helper only, and the generator fails when the owner derives
    the genome a second time, for the Solution of a certificate a helper derived)."""

    owner_failures = 0  # how often a ``"flaky"`` kernel still fails in the owner's process

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        self.assembled, self.beside = [], []

    def _derive(self, genome):
        self.derived += 1
        text = json.dumps(genome, sort_keys=True)
        time.sleep(0.0005 * (len(text) % 4))
        trap = genome.get("trap")
        if type(trap) is list and trap[0] == "reread" and not helper_cases.in_helper():
            if oracle_module.genome_key(genome) in self.cache:
                raise RuntimeError("the stub generator failed on a genome it derived before")
        if genome.get("trap") in ("derive", "derive-exit") and genome.get("ldstr"):
            if genome.get("sk"):
                failure = SystemExit if genome["trap"] == "derive-exit" else RuntimeError
                raise failure("the stub generator failed on a trapped genome")
        if genome.get("trap") == "helper" and helper_cases.in_helper():
            raise RuntimeError("the stub generator failed in a helper")
        reasons, state = verdict(genome)
        if reasons:
            return oracle_module.Certificate(genome, False, reasons)
        self.codegens += 1
        digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        return oracle_module.Certificate(genome, True, [], state, object(), digest)

    def assembles(self, certificate):
        if certificate.solution is None:  # as the real assembler refuses one a helper derived
            raise ValueError("this certificate has no Solution to assemble")
        key = oracle_module.genome_key(certificate.genome)
        self.assembled.append(key)
        working = any(helper.load for helper in getattr(self._helpers, "_helpers", ()))
        if working:
            self.beside.append(key)
        trap = certificate.genome.get("trap")
        if type(trap) is list and certificate.genome.get(trap[1]) == trap[2]:
            if trap[0] == "exit":
                raise SystemExit("the stub generator exited on a trapped kernel")
            if trap[0] == "files":
                raise OSError(28, "No space left on device for a trapped kernel")
            if trap[0] == "mute" and helper_cases.in_helper():
                raise KeyError(Mute(4))
            if trap[0] == "nameless" and helper_cases.in_helper():
                raise nameless()
            failing = trap[0] == "assemble" or helper_cases.in_helper()
            if trap[0] == "beside":
                failing = working
            if trap[0] == "twice" and self.assembled.count(key) > 1:
                failing = True
            if trap[0] == "flaky" and not failing and type(self).owner_failures > 0:
                type(self).owner_failures -= 1
                failing = True
            if failing:
                raise oracle_module.ToolError("the assembler failed without a diagnostic: trapped")
        return refusal(certificate.state)


def oracle():
    return ProbeOracle("stub", {"Type": "stub"}, toolchain=("the owner's assembler", {"isa": 1}))


def serial_probe(self, references, derive, assembles=None, wider=()):
    """A serial ``Space.probe`` that asks one request at a time. It is the reference the
    batched probe is compared with."""
    digests = {}
    self.fragile = set()

    def ask(item, value, companions=(), pool=references):
        if id(pool) not in digests:
            digests[id(pool)] = [c.digest for c in derive(pool)]
        base = digests[id(pool)]
        certificates = derive([self.beside(genome, item, value, companions) for genome in pool])
        carried = [c for c in certificates if c.legal and self.read(item, c.state) == value]
        entry = {"tried": len(certificates), "carried": len(carried)}
        if carried and all(c.legal and c.digest == d for c, d in zip(certificates, base)):
            entry.update(status="same kernel", reason="it is what the default resolves to")
        elif carried:
            refused = [assembles(c) for c in carried[:8]] if assembles else [None]
            failed = sorted(str(why) for why in refused if why is not None)
            if len(failed) < len(refused):
                entry["status"] = "legal"
            else:
                entry["status"] = "not assembled"
            if failed:
                entry.update(reason=failed[0][:200], not_assembled=len(failed))
                self.fragile.add((item.key, value))
        elif any(c.legal for c in certificates):
            entry.update(
                status="dropped", reason="the generator derives the kernel without the value"
            )
        else:
            reasons = sorted(str(c.reasons[0])[:160] for c in certificates if c.reasons)
            # ties go to the first reason in order, whatever the hash seed
            entry.update(
                status="refused",
                reason=max(reasons, key=reasons.count) if reasons else "refused",
            )
        return entry

    probed = [
        key
        for key in sorted(self.genes)
        # the caller probes the instruction shapes (they need the scorer) and records pins
        if self.genes[key].feature and key != "mi" and key not in self.inactive
    ]
    kept = {key: [self.genes[key].default] for key in probed}
    for key in probed:
        self.census[key] = {}
        for value in self.domains[key]:
            if value not in kept[key]:
                entry = self.census[key][str(value)] = ask(self.genes[key], value)
                if entry["status"] == "legal":
                    kept[key].append(value)
    untaken = lambda entry: entry.get("status") in (
        "refused",
        "dropped",
        "not assembled",
    )  # noqa: E731
    wider, fewer = list(wider), list(references[::2])
    for key in probed if wider else ():
        for value in self.domains[key]:
            if untaken(self.census[key].get(str(value), {})):
                again = ask(self.genes[key], value, pool=wider)
                if not untaken(again):
                    self.census[key][str(value)] = again
                if again["status"] == "legal":
                    kept[key].append(value)
    # beside the first value each other gene takes alone, on each other shape, then both
    alone = [(key, kept[key][1]) for key in probed if len(kept[key]) > 1]
    shapes = [("mi", shape) for shape in (self.domains.get("mi") or ())[1:]]
    besides = [(c,) for c in alone] + [(m,) for m in shapes]
    besides += [(m, c) for m in shapes for c in alone]
    for key in probed:
        for value in self.domains[key]:
            entry = self.census[key].get(str(value), {})
            if not untaken(entry):
                continue
            for companions in besides:
                if any(other == key for other, _ in companions):
                    continue
                again = ask(self.genes[key], value, companions, fewer)
                if again["status"] == "legal":
                    again["beside"] = {k: list(v) if k == "mi" else v for k, v in companions}
                    again["alone"] = entry.get("reason", entry["status"])
                    self.census[key][str(value)] = again
                    self.companions[(key, value)] = companions
                    kept[key].append(value)
                    break
                if again["status"] == "not assembled" and "not_assembled_beside" not in entry:
                    # TensileLite generated a kernel the assembler refuses
                    entry["not_assembled_beside"] = {
                        **{k: list(v) if k == "mi" else v for k, v in companions},
                        "reason": again["reason"],
                    }
    for key in probed:
        item = self.genes[key]
        self.domains[key] = tuple(kept[key])
        if len(kept[key]) < 2:
            self.inactive[key] = "the target takes no other value"
        elif item.prefer is not None and item.prefer in kept[key]:
            self.seed_values[key] = item.prefer
    return self.census
