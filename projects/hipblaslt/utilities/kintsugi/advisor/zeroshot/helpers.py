# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Helper processes of one zero-shot library, which compute beside the library's own process.

The library's process (the *owner*) installs a function by name and maps it over arguments;
results come back by the position of their argument. The function must depend on its argument
alone, and the owner keeps every counter, tie-break and random draw.

A helper is a spawned process under ``guard.LibraryFree`` with the owner's rules and an audit
file of its own. The owner must ``close`` the pool (or use it as a context manager) and check
its report, which says which helpers ran, their exit codes, their audits and any failure.

A pool can start its helpers for work and have each compute on a CPU slot it takes itself
(``HelperPool``'s ``allowed`` and ``slots``). A helper without a slot computes nothing. It
hands the call back and the owner computes it. Which process computes an argument never
shows in a result.
"""

from __future__ import annotations

import collections
import contextlib
import json
import multiprocessing
import os
import pickle
import signal
import socket
import threading
import time
from multiprocessing import connection as mp_connection
from pathlib import Path

from ..jobs import Cancelled
from . import budget as budget_module
from . import guard as guard_module
from . import names

POLL_SECONDS = 0.5  # how often a waiting owner looks at its cancellation flag
STOP_SECONDS = 60.0  # a helper finishes the calls it holds, then stops; killed after this long
# A call larger than this, or than the pipe to its helper is certain to hold (``_room``), goes
# only to an idle helper. Sent ahead to a busy one it could fill the pipe while that helper
# waits to send a result as large, and neither would move again.
AHEAD_BYTES = 32 * 1024
# How long an owner without a function of its own waits before it offers its calls again to
# helpers that had no CPU slot for them.
OFFER_SECONDS = 0.05
_PROTOCOL = pickle.HIGHEST_PROTOCOL
_NONE = object()  # marks a result of a map that is not computed yet


class HelperError(RuntimeError):
    """A helper died or failed, so the work it was given has no result."""


def _said(error, named=True):
    """``Type: text`` of an error a call, a set-up or a result raised (its text alone without
    ``named``), for a report or a note; always a plain string, printed as an f-string prints
    it. Printing an error can raise in its turn (a ``KeyError`` of a value without a
    ``repr``). Whatever that raises, the report says that the text cannot be printed, and
    the error stays the error."""
    try:
        said = f"{type(error).__name__}: {error}" if named else f"{error}"
        return "".join((said,))  # a copy where the text is of another class than ``str``
    except BaseException:  # noqa: BLE001 - whatever printing it raises
        pass
    try:
        return "".join(
            (f"{type(error).__name__}: " if named else "", "(its text cannot be printed)")
        )
    except BaseException:  # noqa: BLE001 - a type that cannot be named either
        return "an error that cannot be printed"


def _end_with_owner():
    """Watch this helper's owner. When that process is gone, the helper ends within
    ``POLL_SECONDS``, whatever it is computing. It was started as the owner's child and is
    another process's once the owner has died. One that is an orphan already ends here."""
    owner = multiprocessing.parent_process()
    if owner is None or not hasattr(os, "getppid"):
        return

    def watch():
        while os.getppid() == owner.pid:
            time.sleep(POLL_SECONDS)
        os._exit(1)

    if os.getppid() != owner.pid:
        os._exit(1)
    threading.Thread(target=watch, name="kintsugi-owner", daemon=True).start()


def _serve(channel, rules, audit_path, slots=None):
    """A helper's life. It installs functions, answers calls in the order received, and stops
    when told or when the owner's end of ``channel`` closes.

    With ``slots`` (a pool that starts its helpers for work) the helper computes on a CPU
    slot it takes itself. It says that it is up and waits. It keeps an install as it came,
    until a call needs it. Before each call it holds a slot (``slots.take()``, asked again
    each time) or answers at once that it has none, and computes nothing. It gives the slot
    back when it has answered and no message waits for it. Without a slot it reads its
    messages and no more.
    """
    _end_with_owner()
    budget_module.limit_threads()  # a helper is one CPU; set before any math library is loaded
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the owner decides when a helper stops
    guard = None
    if rules is not None:
        guard = guard_module.LibraryFree.recorded(*rules)
        guard.log_path = Path(audit_path)
    functions = {}
    kept, built = {}, {}  # installs no call has needed yet; name -> the install it was built from
    with guard or contextlib.nullcontext():
        up = True
        if slots is not None:
            try:
                channel.send(("ready",))
            except (OSError, ValueError):  # the owner is not told, and sees this helper end
                up = False
        while up:
            try:
                if slots is not None and not channel.poll():
                    slots.give()  # nothing to compute, so its slot goes back before it waits
                message = channel.recv()
            except (EOFError, OSError):
                break
            if message[0] == "stop":
                break
            if message[0] == "install":
                if slots is None:
                    functions[message[1]] = _installed(*message[2:])
                else:  # setting it up is CPU work, left for the slot of the first call needing it
                    kept[message[1]] = message[2:]
                continue
            ticket, name, argument = message[1:4]
            if slots is not None and not slots.take():
                reply = pickle.dumps((ticket, None, None))  # no slot, so nothing is computed
            else:
                try:
                    if slots is not None:
                        if name in kept:
                            payload, count = kept.pop(name)
                            built.pop(name, None)  # no call of it is computed until it is set up
                            functions[name] = _set_up(payload)
                            built[name] = count
                        if built.get(name) != message[4]:  # never another install's function
                            raise RuntimeError(
                                f"the helper has install {built.get(name)} of {name!r}, "
                                f"the call is of install {message[4]}"
                            )
                    reply = pickle.dumps((ticket, True, functions[name](argument)), _PROTOCOL)
                except (Exception, SystemExit) as error:  # noqa: BLE001 - the request fails
                    reply = pickle.dumps((ticket, False, _said(error)[:2000]))
            try:
                channel.send_bytes(reply)
            except (OSError, ValueError):
                break
    if slots is not None:
        slots.give()
    audit = None
    if guard is not None:
        audit = {
            "file": str(audit_path),
            "violations": len(guard.violations),
            "distinct_paths": len(guard.accessed),
            "clean": not guard.violations,
            "sha256": guard.log_sha256,  # of the audit file, for the freeze
        }
    with contextlib.suppress(OSError, ValueError):
        channel.send(("audit", audit))


def _installed(factory, arguments):
    """The function ``factory(*arguments)`` returns; if it raises, one that reports why."""
    try:
        return factory(*arguments)
    except (Exception, SystemExit) as error:  # noqa: BLE001 - reported on first use
        return _Failed(_said(error)[:2000])


def _set_up(payload):
    """The function of an install a helper kept as it came (the pickle of its factory and
    arguments); one that reports why if it cannot be read or set up."""
    try:
        factory, arguments = pickle.loads(payload)
    except (Exception, SystemExit) as error:  # noqa: BLE001 - reported on first use
        return _Failed(_said(error)[:2000])
    return _installed(factory, arguments)


class _Unlimited:
    """The CPU slots of helpers nothing counts. One is always to be had."""

    def take(self):
        return True

    def give(self):
        pass


class _Failed:
    """An installed function whose set-up failed. Every call reports why."""

    def __init__(self, why):
        self.why = why

    def __call__(self, _argument):
        raise RuntimeError(f"set-up failed: {self.why}")


class _CallFailed(Exception):
    """A helper answered that its function raised for the argument at ``position``."""

    def __init__(self, helper, position, why):
        super().__init__(why)
        self.helper, self.position, self.why = helper, position, why


def _room(channel):
    """The bytes the pipe ``channel`` is certain to hold beside nothing else, taken as a quarter
    of its send buffer, or 0 where that cannot be asked."""
    try:
        with socket.socket(fileno=os.dup(channel.fileno())) as end:
            return end.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF) // 4
    except (OSError, ValueError):
        return 0


class _Helper:
    def __init__(self, index, process, channel, audit_path, ready):
        self.index, self.process, self.channel = index, process, channel
        self.room = _room(channel)  # the largest call sent to it while it is busy
        self.pid = process.pid  # kept, because the process object is let go once it is joined
        self.audit_path = audit_path
        self.load = 0  # calls sent and not yet answered
        self.ready = ready  # False until one started for work has said that it is up
        self.given = {}  # name -> the install it was sent last, where installs follow calls
        self.refused = False  # it had no CPU slot for a call and is offered none until map says so
        self.slotted = False  # it computed the last call it answered, so it had a slot
        self.audit = None
        self.exit = None


class HelperPool:
    """``count`` helper processes of one library.

    ``guard`` is the owner's ``guard.LibraryFree``. Each helper runs under the same rules and
    writes ``<owner audit>.helper-<n>.json``. Without one the helpers are not guarded.
    ``cancelled`` is a callable that turns true when the job is cancelled; ``map`` then raises
    ``jobs.Cancelled``. Helpers start with the first ``install``. In a process with an active
    guard the pool must be given that guard, or it raises ValueError before any helper starts.
    Leaving the pool as a context manager closes it.

    ``allowed`` makes the pool one that starts its helpers for work. It is a callable that says
    how many helper processes may run (a CPU budget's ``lent``). ``map`` starts more, ``count``
    at most, when fewer run than may, it has work the running ones do not take, and each of
    them has computed on a CPU slot. It starts one at first, then as many again as run. None
    stops before ``close``. A helper is sent an install with the first call that needs it.
    Having no helper is the pool's normal state, so its ``map`` needs ``local``.

    ``slots``, for such a pool, is what each helper takes a CPU slot with before it computes
    (a CPU budget's ``spare_slots``; ``take()`` says whether it holds one, ``give()`` returns
    it), handed to the helper as it starts. A helper that can take none computes nothing.
    It hands the call back, and ``local`` computes it. Without ``slots`` nothing counts the
    helpers' CPUs.
    """

    def __init__(self, count, *, guard=None, cancelled=None, allowed=None, slots=None):
        if type(count) is not int or count < 1:
            raise ValueError("a helper pool needs at least one helper")
        if slots is not None and allowed is None:
            raise ValueError("only helpers that are started for work take CPU slots")
        self.count = count
        self._allowed = allowed
        self._slots = _Unlimited() if allowed is not None and slots is None else slots
        self._rules = self._audit = None
        if guard is not None:
            self._rules = (list(guard.denied), list(guard.allowed))
            self._audit = guard.log_path
            if self._audit is None:
                raise ValueError("helpers of a guarded library need the owner's audit path")
        self._cancelled = cancelled
        self._helpers = []  # those that started
        self._wanted = 0  # helpers the pool last set out to have running
        self._attempted = 0  # helpers a start was attempted for
        self._incomplete = False  # a helper did not start, or was not given what is installed
        self._installed = {}  # name -> its latest install, for the helpers that start later
        self._installs = {}  # name -> how often it was installed, where installs follow calls
        self._ticket = 0
        self._stopped = None  # why the pool takes no more work
        self._failed = None  # the helper failure that stopped it, if one did
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False

    # --- owner side ------------------------------------------------------------------------

    def install(self, name, factory, *arguments):
        """Have every helper call ``factory(*arguments)`` once and keep the function it returns
        under ``name``. ``factory`` is a module-level function; a failure in it is reported by
        the first ``map`` of ``name``. A helper that starts later is given the latest
        ``install`` of each name. A pool that starts its helpers for work keeps the install
        and sends it to a helper with the next call of ``name`` it gives that helper."""
        self._usable()
        if self._allowed is not None:
            # The factory and its arguments stay a pickle until a helper has a slot for them.
            count = self._installs[name] = self._installs.get(name, 0) + 1
            payload = pickle.dumps((factory, arguments))
            self._installed[name] = pickle.dumps(("install", name, payload, count))
            return
        message = pickle.dumps(("install", name, factory, arguments))
        running = list(self._helpers)  # one started below has it from ``_start``
        self._installed[name] = message
        self.grow()
        try:
            for helper in running:
                self._send(helper, message)
        except HelperError as error:  # some helpers have it and some do not, so no more work
            self._incomplete = True
            self._failed = self._stopped = str(error)
            raise

    def available(self):
        """How many helpers may run. That is all of a pool of a fixed size and, of one that
        starts its helpers for work, those running and those it may start."""
        if self._allowed is None:
            return self.count
        return max(len(self._helpers), min(self.count, self._allowed()))

    def grow(self):
        """How many helpers the next ``map`` has (``available``), for work to be divided among
        them (blocks cut, a batch sent). A pool of a fixed size starts those that are not
        running, and raises HelperError if one does not start; the pool then takes no more work.
        A pool that starts its helpers for work starts none here."""
        self._usable()
        if self._allowed is not None:
            return self.available()
        self._wanted = self.count
        if self._wanted > len(self._helpers):
            self._start()
        return len(self._helpers)

    def map(self, name, arguments, local=None):
        """The results of ``name`` for each of ``arguments``, in their order.

        ``local`` computes one argument in this process, as the helpers' function does; with it
        the owner works beside its helpers instead of waiting for them, and computes everything
        when none is running. HelperError if a helper died or its function raised, or if there
        is neither a helper nor ``local``; no result of a failed ``map`` is used.

        With a ``local``, a call that raises fails the ``map`` as it fails one process that
        computes the arguments in order. The owner computes what has no result yet, in order
        up to the argument that raised, and the first error it meets is the one raised. Only
        if it meets none is a helper's report the helper's own failure (``HelperError``).

        ``local.replay``, a function ``local`` may carry, takes the place of that. It is the
        caller's whole request as this process alone computes it, counters included, and is
        called when a call has raised. What it raises is what the ``map`` raises, so a failed
        request leaves what it leaves without helpers. A helper that died is its own failure,
        and nothing is computed again for it.

        In a pool that starts its helpers for work, a helper that has no CPU slot for a call
        hands it back. The owner computes it or gives it to another helper, and offers that
        helper calls again once it has finished a call of its own. Without ``local`` it does
        so after ``OFFER_SECONDS`` with no call out, so such a ``map`` waits for slots.
        """
        self._usable()
        replay = getattr(local, "replay", None)
        if name not in self._installed:
            raise ValueError(f"no helper function {name!r} is installed")
        lazy = self._allowed is not None
        may = self.available() if lazy else len(self._helpers)
        if not may and local is None:
            raise HelperError(f"no helper is running to compute {name!r}, and no local function")
        arguments = list(arguments)
        results = [_NONE] * len(arguments)
        todo = collections.deque(range(len(arguments)))
        flying = {}  # ticket -> (helper, position)
        ahead = True
        for helper in self._helpers:
            helper.refused = False
        try:
            while todo or flying:
                if self._cancelled is not None and self._cancelled():
                    raise Cancelled("the job was cancelled")
                # Two calls ahead while there is plenty, so a helper never waits for the owner
                # to finish its own; one at the end, so the last calls spread over everyone
                # that is up.
                workers = sum(helper.ready for helper in self._helpers) + (local is not None)
                depth = 2 if ahead and len(todo) >= 2 * workers else 1
                for helper in self._helpers:
                    while (
                        helper.ready
                        and not helper.refused
                        and len(todo) > (local is not None)
                        and helper.load < depth
                    ):
                        call = ("call", self._ticket + 1, name, arguments[todo[0]])
                        if lazy:  # names this install, so a helper computes it with no other
                            call += (self._installs[name],)
                        data = pickle.dumps(call, _PROTOCOL)
                        if helper.load and len(data) > min(AHEAD_BYTES, helper.room):
                            ahead = False
                            break
                        if lazy:
                            self._bring(helper, name)
                        self._send(helper, data)
                        self._ticket += 1
                        flying[self._ticket] = (helper, todo.popleft())
                        helper.load += 1
                if (
                    lazy
                    and len(todo) > (local is not None)
                    and len(self._helpers) < may
                    and all(helper.load and helper.slotted for helper in self._helpers)
                ):
                    # Work is left, more may run, and every helper holds a call and had a
                    # slot for its last. Start as many again, at most one for each call left.
                    # Each is given calls once it has said that it is up.
                    running = len(self._helpers)
                    more = min(max(1, running), len(todo) - (local is not None))
                    self._wanted = min(may, running + more)
                    self._start()
                if todo and local is not None:
                    position = todo.pop()
                    try:
                        results[position] = local(arguments[position])
                    except Cancelled:
                        raise
                    except (Exception, SystemExit) as error:  # what a helper reports too
                        self._stopped = _said(error)
                        # Raises an earlier error, or the request's own failure as one process
                        # has it.
                        self._again(replay, local, arguments, results, position)
                        raise
                    for helper in self._helpers:  # the owner has finished a call
                        helper.refused = False
                    self._collect(flying, results, todo, 0)
                elif flying or not all(helper.ready for helper in self._helpers):
                    self._collect(flying, results, todo, POLL_SECONDS)
                else:  # no helper had a slot for what is left, and only helpers compute it
                    time.sleep(OFFER_SECONDS)
                    for helper in self._helpers:
                        helper.refused = False
        except _CallFailed as failure:
            reported = f"{self._name(failure.helper)} failed: {failure.why}"
            self._failed = self._stopped = reported
            if local is not None:
                # The owner's own error, if it has one, because a library's record must not
                # depend on which process was given which argument. Else the failure is the
                # helper's.
                self._again(replay, local, arguments, results, failure.position + 1)
            raise HelperError(reported) from None
        except HelperError as error:
            self._failed = self._stopped = str(error)
            raise
        except BaseException as error:
            self._stopped = _said(error)
            raise
        return results

    @staticmethod
    def _again(replay, local, arguments, results, end):
        """After a call that raised, run ``replay()`` if the caller has one, else compute in the
        owner, in order, the arguments before ``end`` that have no result. The first error
        is the one a single process would have raised."""
        if replay is not None:
            replay()
            return
        for position in range(end):
            if results[position] is _NONE:
                local(arguments[position])

    def close(self):
        """Stop every helper, wait for it and return ``report()``. Safe to call twice."""
        if not self._closed:
            self._closed = True
            self._stopped = self._stopped or "closed"
            for helper in self._helpers:
                with contextlib.suppress(OSError, ValueError):
                    helper.channel.send(("stop",))
            deadline = time.monotonic() + STOP_SECONDS
            for helper in self._helpers:
                self._finish(helper, deadline)
        return self.report()

    def report(self):
        """``{"expected", "helpers", "failed", "clean"}`` after ``close``.

        ``expected`` is the number of helpers that had to start. That is all of a pool of a
        fixed size once something is installed or a start was tried (0 before), and of a pool that
        starts its helpers for work those it set out to start (what it may run and never
        tried to is not among them). ``helpers`` lists each one that started with its pid,
        exit code and audit summary. ``failed`` is the ``HelperError`` that stopped the pool,
        if one did.
        ``clean`` needs every expected helper to have started, been given what was installed,
        exited with 0 and, under a guard, left an audit file without violations; a helper
        whose function raised can still be clean."""
        rows = [
            {"helper": h.index, "pid": h.pid, "exit": h.exit, "audit": h.audit}
            for h in self._helpers
        ]
        if self._allowed is not None:
            expected = self._attempted
        else:
            expected = self.count if self._installed or self._attempted else 0
        clean = (
            not self._incomplete
            and len(rows) == expected
            and all(
                row["exit"] == 0 and (self._rules is None or _clean(row["audit"])) for row in rows
            )
        )
        return {"expected": expected, "helpers": rows, "failed": self._failed, "clean": clean}

    # --- internals -------------------------------------------------------------------------

    def _usable(self):
        if self._stopped is not None:
            raise HelperError(f"the helper pool takes no more work ({self._stopped})")

    def _start(self):
        """Start helpers until ``_wanted`` are running. Each is given what is installed, or
        where helpers are started for work says that it is up and is given an install with
        the call that needs it (``_bring``)."""
        active = guard_module.active()
        if active is not None and (
            self._rules != (list(active.denied), list(active.allowed))
            or self._audit != active.log_path
        ):
            raise ValueError(
                "this process runs under a file-read guard: its helpers need the same "
                "guard (HelperPool(count, guard=...)) so that their file access is audited"
            )
        context = multiprocessing.get_context("spawn")
        first = len(self._helpers)
        for index in range(first + 1, self._wanted + 1):
            self._attempted = index
            audit = None
            if self._audit is not None:
                audit = audit_path(self._audit, index)
            ours = theirs = None
            try:
                ours, theirs = context.Pipe()
                process = context.Process(
                    target=_serve, args=(theirs, self._rules, audit, self._slots), daemon=True
                )
                process.start()
            except Exception as error:  # noqa: BLE001 - no helper: the library fails, audited
                if ours is not None:
                    ours.close()
                self._incomplete = True
                self._failed = self._stopped = f"helper {index} did not start: {error}"
                raise HelperError(self._failed) from None
            finally:
                if theirs is not None:
                    theirs.close()  # the helper holds the only other end, so its death is EOF
            self._helpers.append(_Helper(index, process, ours, audit, self._allowed is None))
        if self._allowed is not None:
            return
        try:
            for helper in self._helpers[first:]:  # all started, so they set up side by side
                for message in self._installed.values():
                    self._send(helper, message)
        except HelperError as error:  # one that is gone before it was set up did not start
            self._incomplete = True
            self._failed = self._stopped = str(error)
            raise

    def _send(self, helper, data):
        try:
            helper.channel.send_bytes(data)
        except (OSError, ValueError) as error:
            raise HelperError(f"{self._name(helper)} is gone: {error}") from None

    def _bring(self, helper, name):
        """Send ``helper`` the latest install of ``name`` unless it was sent that one."""
        if helper.given.get(name) == self._installs[name]:
            return
        try:
            self._send(helper, self._installed[name])
        except HelperError:
            self._incomplete = True
            raise
        helper.given[name] = self._installs[name]

    def _collect(self, flying, results, todo, timeout):
        """Place the results that have arrived, waiting up to ``timeout`` for the first. A
        call its helper had no CPU slot for goes back to ``todo``, and that helper is offered
        none until ``map`` says so. A helper that says it is up can be given calls."""
        busy = {helper.channel: helper for helper, _ in flying.values()}
        busy.update((helper.channel, helper) for helper in self._helpers if not helper.ready)
        if not busy:
            return
        for channel in mp_connection.wait(list(busy), timeout):
            helper = busy[channel]
            while helper.load or not helper.ready:
                try:
                    if not channel.poll():
                        break
                    message = channel.recv()
                    if helper.ready:
                        ticket, ok, value = message
                except (EOFError, OSError):
                    if not helper.ready:  # gone before it was up, so it did not start
                        self._incomplete = True
                        raise HelperError(f"{self._name(helper)} died while starting") from None
                    raise HelperError(f"{self._name(helper)} died while computing") from None
                except Exception as error:  # noqa: BLE001 - a result this process cannot load
                    raise HelperError(
                        f"{self._name(helper)} sent a result that cannot be read: "
                        + _said(error, named=False)
                    ) from None
                if not helper.ready:
                    if message != ("ready",):
                        raise HelperError(f"{self._name(helper)} did not say that it is up")
                    helper.ready = True
                    continue
                sent = flying.pop(ticket, None)
                if sent is None or sent[0] is not helper:
                    raise HelperError(f"{self._name(helper)} answered a call it was not sent")
                if ok is None:  # it had no CPU slot, so the call was not computed
                    helper.load -= 1
                    todo.appendleft(sent[1])
                    helper.refused, helper.slotted = True, False
                    continue
                if not ok:
                    raise _CallFailed(helper, sent[1], value)
                helper.load -= 1
                results[sent[1]] = value
                helper.slotted = True

    def _finish(self, helper, deadline):
        """Read the helper's audit summary, then wait for its exit; kill it at the deadline."""
        channel, process = helper.channel, helper.process
        try:
            while channel.poll(max(0.0, deadline - time.monotonic())):
                message = channel.recv()
                if message[0] == "audit":
                    helper.audit = message[1]
                    break
        except Exception:  # noqa: BLE001 - gone or unreadable: no audit, and it is stopped below
            pass
        process.join(max(0.0, deadline - time.monotonic()))
        if process.is_alive():
            process.terminate()
            process.join(5.0)
        if process.is_alive():
            process.kill()
            process.join()
        helper.exit = process.exitcode
        channel.close()
        budget_module.let_go(process)  # its exit is recorded, so the handle is not kept
        helper.process = None

    def _name(self, helper):
        return f"helper {helper.index} (pid {helper.pid})"


def _clean(audit):
    return (
        isinstance(audit, dict)
        and audit.get("clean") is True
        and not audit.get("violations")
        and Path(str(audit.get("file"))).is_file()
    )


def audit_path(owner, index):
    """The audit file of helper ``index`` of the process whose audit file is ``owner``."""
    owner = Path(owner)
    return owner.with_name(f"{owner.stem}.helper-{index}.json")


def fold(audit, report):
    """Add a closed pool's ``report`` to its owner's ``file_read_audit``. The library's audit
    is clean only if the owner's and every expected helper's are. ``helpers_failed`` keeps a
    helper failure apart from the guard's evidence."""
    audit["helpers_expected"] = report["expected"]
    audit["helpers"] = report["helpers"]
    audit["helpers_failed"] = report["failed"]
    audit["violations"] += sum(
        (row["audit"] or {}).get("violations", 0) for row in report["helpers"]
    )
    audit["clean"] = bool(audit["clean"] and report["clean"])
    return audit


def unaccounted(audit, owner=None, text=None):
    """Why the helpers a ``file_read_audit`` lists are not all accounted for on disk, or None
    (also for a library that had no helpers).

    Each of the ``helpers_expected`` helpers must be listed once with exit code 0, and its audit
    file beside the owner's (``owner``, default ``audit["file"]``) must be the audit of that
    process and hold no violation. ``text`` gives an audit file's text in place of
    ``Path.read_text``, for a loop that reads ahead of the row it judges; anything it raises
    that is no error of a read is raised here.
    """
    if "helpers" not in audit and "helpers_expected" not in audit:
        return None
    rows, expected = audit.get("helpers"), audit.get("helpers_expected")
    if type(expected) is not int or not isinstance(rows, list) or len(rows) != expected:
        return "the helpers listed are not the helpers expected"
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("helper") != index:
            return f"helper {index} is not listed"
        if row.get("exit") != 0:
            return f"helper {index} exited with {row.get('exit')}"
        path = audit_path(owner or str(audit.get("file")), index)
        recorded = (row.get("audit") or {}).get("file")
        if not recorded or Path(str(recorded)).name != path.name:
            return f"helper {index} recorded no audit {path.name}"
        try:
            found = text(path) if text is not None else path.read_text()
            document = names.current("audit", json.loads(found))
        except (OSError, ValueError):
            return f"helper {index} has no readable audit {path.name}"
        if (
            not isinstance(document, dict)
            or document.get("clean") is not True
            or document.get("violations")
        ):
            return f"the audit of helper {index} is not clean"
        if type(row.get("pid")) is not int or document.get("pid") != row["pid"]:
            return f"the audit of helper {index} is of another process"
    return None
