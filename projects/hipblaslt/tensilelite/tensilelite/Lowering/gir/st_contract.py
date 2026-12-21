# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build StinkyTofu's `GirFrameContract` from plain frame facts, and hand it to the module.

Each author of a contract (the loop-model program, the recorder's `LegacyFrame`) holds its facts in
its own shape. This is the one place those facts become the `rocisa.GirFrameContract` calls, so
the order of the calls and the sorting of generations are fixed once.
"""


def install_contract(stModule, generations=(), incomings=(), requires=(), edges=()):
    """Hand `stModule` one contract built from these facts.

    `generations`: `(id, ring, entry)`, sorted by id here. `incomings`: `(dst, src, gen, value,
    relative)`. `requires`: `(dst, src, gen, values)`. `edges`: `(src, dst, back)`. Calls go in
    that order: generations, incomings, requires, edges.
    """
    from rocisa import GirFrameContract
    contract = GirFrameContract()
    for generationId, ring, entry in sorted(generations, key=lambda generation: generation[0]):
        contract.addGeneration(id=generationId, ring=ring, entry=entry)
    for destination, source, gen, value, relative in incomings:
        contract.addIncoming(dst=destination, src=source, gen=gen, value=value, relative=relative)
    for destination, source, gen, values in requires:
        contract.addRequires(dst=destination, src=source, gen=gen, values=list(values))
    for source, destination, back in edges:
        contract.addEdge(src=source, dst=destination, back=back)
    stModule.setGirFrameContract(contract)
