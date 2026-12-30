# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What helper-process tests run in their helpers, a stub generator and small functions.

A spawned helper imports this module by name, so everything a test installs lives here.
"""

import contextlib
import hashlib
import json
import multiprocessing
import os
import time

from kintsugi.advisor.zeroshot import oracle as oracle_module

ISA_DATA = {"table": "the owner's"}


def in_helper():
    return multiprocessing.parent_process() is not None


class StubOracle(oracle_module.Oracle):
    """An oracle whose generator is arithmetic on ``genome["x"]``, with no TensileLite.

    Multiples of 3 are refused before code generation and multiples of 5 by it; the others are
    legal, and two of them whose ``x`` agree modulo 7 derive the same state (a digest tie).
    ``sleep`` delays the answer, ``die`` kills a helper and ``boom`` raises in one.
    """

    loaded = None  # the ISA data a helper process was given

    def _generator(self):
        return contextlib.nullcontext()

    def _setup(self):
        self.assembler, self.capabilities = self._toolchain or ("probed", {"isa": "probed"})
        self._isa_data = ISA_DATA

    @staticmethod
    def _load_isa(data):
        StubOracle.loaded = data

    def _derive(self, genome):
        self.derived += 1
        time.sleep(genome.get("sleep", 0))
        if in_helper():
            if self.assembler != "the owner's assembler" or StubOracle.loaded != ISA_DATA:
                raise RuntimeError("the helper was not set up from its owner's data")
            if genome.get("die"):
                os._exit(3)
            if genome.get("boom"):
                raise RuntimeError("boom")
        x = genome["x"]
        if x % 3 == 0:
            return oracle_module.Certificate(genome, False, [f"x={x}: a multiple of 3"])
        self.codegens += 1
        if x % 5 == 0:
            return oracle_module.Certificate(genome, False, [f"codegen: x={x} overflows"])
        state = {"Residue": x % 7, "Tile": [x % 7, 2], "Wide": x % 7 > 3}
        digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        return oracle_module.Certificate(genome, True, [], state, object(), digest)


def stub_oracle():
    return StubOracle("stub", {"Type": "stub"}, toolchain=("the owner's assembler", {"isa": 1}))


def reader():
    """A helper function that opens a file and returns its size."""

    def size(path):
        with open(path, "rb") as handle:
            return len(handle.read())

    return size


def broken():
    raise ValueError("no set-up for you")


def echo(scale):
    """A helper function of a fixed set-up value. It returns ``(scale * value, os.getpid())``."""
    return lambda value: (scale * value, os.getpid())


class _Unloadable:
    def __reduce__(self):
        return (_refuse_to_load, ())


def _refuse_to_load():
    raise RuntimeError("this result does not load")


def unloadable():
    """A helper function whose result leaves the helper and fails when its owner loads it."""
    return lambda _value: _Unloadable()


def staying(marker):
    """A helper function that writes its pid to ``marker``, then stays in the call and ignores
    a termination request."""

    def stay(_value):
        import signal

        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with open(marker, "w") as handle:
            handle.write(str(os.getpid()))
        time.sleep(60)  # far longer than the pool waits; bounded, should it never be killed

    return stay


def stopped():
    """Whether the job of this library worker process was cancelled."""
    from kintsugi.advisor.zeroshot import driver

    return driver._stopped()
