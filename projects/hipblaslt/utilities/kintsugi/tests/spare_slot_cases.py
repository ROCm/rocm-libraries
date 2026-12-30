# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the spare-slot tests run in spawned processes. These are slot sources a test steers,
helper functions that leave a trace of what computed, a process that holds a slot on request
and a helper pool's owner that a test ends mid-map.

A spawned process imports this module by name, so everything a test installs or hands to a
helper lives here.
"""

import json
import os
import time

from kintsugi.advisor.zeroshot import budget as budget_module
from kintsugi.advisor.zeroshot import helpers, synth

from . import budget_wiring_cases as wiring
from . import parallel_harness as harness

PATIENCE = 60.0  # seconds a process waits for a file before it goes on without it
# JSON ``[log, rounds, hold]``. When set, every library computes traced calls.
TRACE = "SPARE_SLOT_TRACE"


class Scripted:
    """A slot source that answers each ``take`` from ``script``, a string of ``Y`` and ``N``
    read round and round; while the file ``first`` exists it has a slot for every helper.
    Every helper has a copy of its own."""

    def __init__(self, script, first=None):
        self.script, self.first, self.asked = script, first, 0

    def take(self):
        if self.first and os.path.exists(self.first):
            return True
        answer = self.script[self.asked % len(self.script)] == "Y"
        self.asked += 1
        return answer

    def give(self):
        pass


class Switch:
    """A slot source with a slot for every helper while the file ``path`` exists."""

    def __init__(self, path):
        self.path = path

    def take(self):
        return os.path.exists(self.path)

    def give(self):
        pass


def trace(log, *words):
    """Add a line to ``log`` in one write, so the lines of several processes keep the order
    they were written in."""
    with open(log, "ab", buffering=0) as file:
        file.write((" ".join(str(word) for word in words) + "\n").encode())


def traced(log):
    """The lines of ``log``, each as its words."""
    if not os.path.exists(log):
        return []
    with open(log) as file:
        return [line.split() for line in file]


def scaled(scale, log=None, hold=0.0):
    """A helper function that returns ``(scale * value, pid)``. With ``log`` it writes when it
    begins (``B pid value``) and ends (``E pid value``), ``hold`` seconds apart. Setting it up
    writes ``S pid``."""
    if log:
        trace(log, "S", os.getpid())

    def function(value):
        if log:
            trace(log, "B", os.getpid(), value)
            time.sleep(hold)
            trace(log, "E", os.getpid(), value)
        return scale * value, os.getpid()

    return function


def most_at_once(lines):
    """The most calls ``scaled`` had begun and not ended, by the order of its lines."""
    running = most = 0
    for kind, *_ in lines:
        running += {"B": 1, "E": -1}.get(kind, 0)
        most = max(most, running)
    return most


def waits(started, go, watch=None):
    """A helper function that notes its process in the file ``started``, returns once the
    file ``go`` exists and gives its pid. With ``watch`` the helper it is set up in looks for
    its owner every ``watch`` seconds from then on, and the function begins when that has
    taken effect. Such a helper outlives an owner that is killed, for a while."""
    before = helpers.POLL_SECONDS
    if watch:
        helpers.POLL_SECONDS = watch

    def function(_value):
        if watch:
            time.sleep(2 * before)  # past the watch the helper was started with
        with open(started, "w") as file:
            file.write(str(os.getpid()))
        deadline = time.monotonic() + PATIENCE
        while not os.path.exists(go) and time.monotonic() < deadline:
            time.sleep(0.01)
        return os.getpid()

    return function


def took():
    """In a worker process of a budget's gate, whether a helper of its call could take a
    spare slot at this point, None if the worker has no slots to hand its helpers."""
    spare = budget_module.spare_slots()
    return None if spare is None else spare.take()


def holder(spare, channel):
    """In a process of its own, take or give a slot of ``spare`` as ``channel`` says, and
    answer what ``take`` gave; end when it says so or closes."""
    while True:
        try:
            word = channel.recv()
        except EOFError:
            return
        if word == "take":
            channel.send(spare.take())
        elif word == "give":
            spare.give()
            channel.send(None)
        else:
            return


def owner(spare, started):
    """In a process of its own, which the test ends, the owner of a pool whose one helper
    takes a slot of ``spare`` and computes a call that never ends (``waits``), while the
    owner computes another."""
    pool = helpers.HelperPool(1, allowed=lambda: 1, slots=spare)
    pool.install("up", scaled, 1)
    pool.map("up", range(4))  # only the helper computes these, so it is up after this
    pool.install("wait", waits, started, started + ".never", 10.0)
    pool.map("wait", [0, 1], local=lambda _value: time.sleep(2 * PATIENCE))


def _synthesize(*arguments):
    """The stub library of ``budget_wiring_cases``, which first has its helpers and its own
    process compute traced calls side by side (``TRACE``). What computes at once is in the
    log, a line when a call begins and one when it ends."""
    pool, found = arguments[14], json.loads(os.environ.get(TRACE) or "null")
    if found and pool is not None:
        log, rounds, hold = found
        mine = scaled(1, log, hold)
        pool.install("traced", scaled, 1, log, hold)
        for _ in range(rounds):
            pool.map("traced", range(2 * pool.grow() + 2), local=mine)
    return wiring._synthesize(*arguments)


def worker(arch, label, layout, out_dir, deny, options):
    """``driver._worker`` with the stub above for what ``synth.synthesize`` runs."""
    synth._synthesize = _synthesize
    return harness.REAL_WORKER(arch, label, layout, out_dir, deny, options)
