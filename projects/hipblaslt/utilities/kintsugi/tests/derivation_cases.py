# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Candidates of one library and their certificates, derived in a chosen order or process.

For the check that a certificate depends on its candidate alone, not on what the same process
derived before and not on which process derived it. Every function here is importable by a
spawned process.
"""

import multiprocessing
import random

from kintsugi.advisor.zeroshot import coverage
from kintsugi.advisor.zeroshot import oracle as oracle_module
from kintsugi.advisor.zeroshot import synth


def problem(label, layout, epilogue=True):
    """The problem type a library of ``label`` is searched under."""
    return oracle_module.problem_type(label, layout, epilogue)


def instruction(arch, label, layout):
    """The first matrix instruction TensileLite derives a probe kernel for, or None (MAC)."""
    oracle = oracle_module.Oracle(arch, problem(label, layout))
    for shape in coverage.mi_shapes(coverage.fields(label)):
        if oracle.derive(synth.mi_probe(shape)).legal:
            return shape
    return None


def candidates(shape, count, seed=20261225):
    """``count`` distinct tuning-parameter sets from seed genomes and their mutations, so that
    legal kernels, early refusals and kernel-writer refusals are all present."""
    mode = "mac" if shape is None else "mi"
    rng = random.Random(seed)
    seeds = synth.seed_genomes(mode)
    genomes = seeds[:: max(1, len(seeds) // (count // 2))][: count // 2]
    found = {oracle_module.genome_key(genome): genome for genome in genomes}
    while len(found) < count:
        child = synth.mutate(rng.choice(genomes), mode, rng)
        child = synth.mutate(child, mode, rng)
        found.setdefault(oracle_module.genome_key(child), child)
    genomes = list(found.values())
    return [synth.mac_params(g) if shape is None else synth.mi_params(g, shape) for g in genomes]


def fingerprint(certificate):
    """What a certificate says, without the in-memory solution."""
    return {
        "legal": certificate.legal,
        "reasons": list(certificate.reasons),
        "digest": certificate.digest,
        "state": certificate.state,
    }


def derive(arch, ptype, params, sessions="one", oracle=oracle_module.Oracle):
    """Fingerprints of ``params`` from an ``oracle`` made in this process, in the order given.

    With ``sessions`` set to ``one`` the list is derived as one batch, with ``each`` one
    candidate per generator session.
    """
    oracle = oracle(arch, ptype)
    if sessions == "one":
        certificates = oracle.derive_many(params)
    else:
        certificates = [oracle.derive(item) for item in params]
    return [fingerprint(certificate) for certificate in certificates]


def _derive_batch(job):
    arch, ptype, params, oracle = job
    return derive(arch, ptype, params, oracle=oracle)


def derive_in_processes(arch, ptype, batches, processes, oracle=oracle_module.Oracle):
    """Fingerprints of each batch of ``batches`` from a spawned process that derives nothing
    else. Every batch gets a process of its own, ``processes`` at a time."""
    context = multiprocessing.get_context("spawn")
    jobs = [(arch, ptype, batch, oracle) for batch in batches]
    with context.Pool(processes=processes, maxtasksperchild=1) as pool:
        found = pool.map(_derive_batch, jobs, chunksize=1)
        # Every worker has answered. Let them exit on their own before the pool is terminated.
        pool.close()
        pool.join()
    return found
