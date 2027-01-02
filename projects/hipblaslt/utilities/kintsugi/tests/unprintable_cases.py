# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the tests of a failed call's error text run in their helpers, errors that have no text.

A spawned helper imports this module by name, so everything a test installs lives here.
"""


class Mute:
    """A value without a ``repr``. An error made of it, such as ``KeyError(Mute())``, cannot be
    printed."""

    def __repr__(self):
        raise RuntimeError("this value has no repr")


class Stop(BaseException):
    """Not an ``Exception`` but what ends a call from outside, as an interrupt does."""


class Halt:
    """A value whose ``repr`` ends with what is not an ``Exception``."""

    def __repr__(self):
        raise Stop("no repr, and not an Exception")


class Own(Exception):
    """An error that formats itself, so an f-string prints ``in its own words``, not its text."""

    def __format__(self, _spec):
        return "in its own words"


def echo():
    """A helper function that returns its argument. It raises an error without text for 13,
    one whose printing ends with what is not an ``Exception`` for 17, and one that formats
    itself for 19."""

    def call(value):
        if value == 13:
            raise KeyError(Mute())
        if value == 17:
            raise KeyError(Halt())
        if value == 19:
            raise Own("its text")
        return value

    return call


def refused():
    """A set-up that fails with an error without text."""
    raise KeyError(Mute())


def _refuse_to_load():
    raise KeyError(Mute())


class _Unloadable:
    def __reduce__(self):
        return (_refuse_to_load, ())


def unloadable():
    """A helper function whose result leaves the helper and fails, without text, when its owner
    loads it."""
    return lambda _value: _Unloadable()
