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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

"""Characterization tests for KernelWriter.py line 9867.

Branch ID: 3f01b4a2dfe0491afbd472d98feb9213944f7ddb
Predicate:  self.enableAsserts   (KernelWriter.py:9867 in Assert.multiple_b32)

self.enableAsserts is a boolean instance attribute set in Assert.__init__ (line 9793)
from the enableAsserts parameter, which originates from:

  GlobalParameters.EnableAsserts (YAML) -> makeDebugConfig() -> DebugConfig.enableAsserts
  -> KernelWriter.debugConfig.enableAsserts -> KernelWriter.db['EnableAsserts']
  -> Assert(enableAsserts=...) -> self.enableAsserts

Default is False (key absent from YAML GlobalParameters).

FALSE branch (predicate False): Assert.multiple_b32 returns an empty Module (no ASM emitted).
TRUE branch  (predicate True):  Assert.multiple_b32 enters the if-block at L9867 and
                                 proceeds to emit ASM instructions inside the block.

CPU-only.  No GPU hardware required.
"""

import traceback

import pytest
from rocisa.code import Module

from tensilelite.Common.Types import makeDebugConfig, DebugConfig
from tensilelite.KernelWriter import Assert

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helper: pure predicate mirror
# ---------------------------------------------------------------------------

def _predicate_enable_asserts(enable_asserts: bool) -> bool:
    """Mirror of the predicate at KernelWriter.py:9867.

    The predicate is simply ``if self.enableAsserts:``, where self is an
    Assert instance and self.enableAsserts is the bool stored at construction.
    """
    return bool(enable_asserts)


class TestPredicateEnableAsserts:
    """Pure predicate tests pinning the boolean semantics of self.enableAsserts."""

    def test_true_yields_true(self):
        """Predicate is True when enableAsserts=True — TRUE branch of L9867."""
        assert _predicate_enable_asserts(True) is True

    def test_false_yields_false(self):
        """Predicate is False when enableAsserts=False — FALSE branch of L9867."""
        assert _predicate_enable_asserts(False) is False

    def test_assert_instance_stores_false(self):
        """Assert(enableAsserts=False).enableAsserts is False."""
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=False)
        assert a.enableAsserts is False

    def test_assert_instance_stores_true(self):
        """Assert(enableAsserts=True).enableAsserts is True."""
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=True)
        assert a.enableAsserts is True


# ---------------------------------------------------------------------------
# makeDebugConfig derivation: GlobalParameters.EnableAsserts -> enableAsserts
# ---------------------------------------------------------------------------

class TestMakeDebugConfigDerivation:
    """Pins the derivation chain from YAML GlobalParameters to enableAsserts."""

    def test_key_absent_defaults_false(self):
        """makeDebugConfig({}) -> enableAsserts=False (default, key absent)."""
        dc = makeDebugConfig({})
        assert dc.enableAsserts is False

    def test_key_false_yields_false(self):
        """makeDebugConfig({'EnableAsserts': False}) -> enableAsserts=False."""
        dc = makeDebugConfig({"EnableAsserts": False})
        assert dc.enableAsserts is False

    def test_key_true_yields_true(self):
        """makeDebugConfig({'EnableAsserts': True}) -> enableAsserts=True."""
        dc = makeDebugConfig({"EnableAsserts": True})
        assert dc.enableAsserts is True

    def test_result_is_debug_config(self):
        """makeDebugConfig returns a DebugConfig instance."""
        dc = makeDebugConfig({})
        assert isinstance(dc, DebugConfig)


# ---------------------------------------------------------------------------
# False branch: enableAsserts=False -> multiple_b32 emits no ASM
# ---------------------------------------------------------------------------

class TestMultipleB32FalseBranch:
    """FALSE branch: enableAsserts=False -> if-block is skipped, empty Module returned."""

    def test_returns_module(self):
        """multiple_b32 with enableAsserts=False returns a Module object."""
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=False)
        result = a.multiple_b32(sval=None, multiple2=8, vtmp=None)
        assert isinstance(result, Module)

    def test_returns_empty_module(self):
        """multiple_b32 with enableAsserts=False returns an empty Module (no ASM emitted).

        The FALSE branch of L9867 skips the if-block entirely; the module
        has no instructions added to it, so its string representation is empty.
        """
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=False)
        result = a.multiple_b32(sval=None, multiple2=8, vtmp=None)
        assert str(result) == ""

    def test_multiple2_values_all_return_empty(self):
        """multiple_b32 returns empty regardless of multiple2 when enableAsserts=False."""
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=False)
        for m2 in [2, 4, 8, 16, 32, 64]:
            result = a.multiple_b32(sval=None, multiple2=m2, vtmp=None)
            assert str(result) == "", f"Expected empty module for multiple2={m2}"

    def test_derived_from_debug_config_false(self):
        """End-to-end: makeDebugConfig key absent -> enableAsserts=False -> empty module."""
        dc = makeDebugConfig({})  # key absent -> False
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=dc.enableAsserts)
        result = a.multiple_b32(sval=None, multiple2=8, vtmp=None)
        assert str(result) == ""

    def test_derived_from_debug_config_explicit_false(self):
        """End-to-end: makeDebugConfig(EnableAsserts=False) -> empty module."""
        dc = makeDebugConfig({"EnableAsserts": False})
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=dc.enableAsserts)
        result = a.multiple_b32(sval=None, multiple2=8, vtmp=None)
        assert str(result) == ""


# ---------------------------------------------------------------------------
# True branch: enableAsserts=True -> multiple_b32 enters the if-block at L9867
# ---------------------------------------------------------------------------

class TestMultipleB32TrueBranch:
    """TRUE branch: enableAsserts=True -> if-block at L9867 is entered.

    The if-block emits the assert-multiple ASM sequence (the s_and wave-mask,
    the s_cmp, the saved/restored exec mask and the bomb). Driven here with the
    same dummy ``None`` operands the FALSE-branch tests use, the real in-block
    codegen raises as soon as it touches ``None`` -- an exception that can only
    happen if the predicate evaluated True and execution entered the block, since
    the FALSE branch returns an empty Module without running any of it.

    W2 note: the first in-block statement used to be
    ``SAndBX = SAndB64 if self.wavefrontSize else SAndB32``, which NameError'd on
    the (then) unimported SAndB64 -- the old proof of branch entry. It now builds
    the width-neutral ``SAndMask``, so the proof is the raise-vs-empty contrast
    (True raises inside multiple_b32; False returns an empty Module) rather than
    that specific NameError.
    """

    def test_true_branch_enters_if_block(self):
        """multiple_b32 with enableAsserts=True enters the if-block at L9867.

        The dummy None operands make the in-block codegen raise; the FALSE
        branch returns an empty Module without raising, so the raise proves the
        branch was taken.
        """
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=True)
        with pytest.raises(Exception):
            a.multiple_b32(sval=None, multiple2=8, vtmp=None)

    def test_true_branch_exception_is_inside_if_block(self):
        """The exception originates inside Assert.multiple_b32's if-block.

        A traceback frame for ``multiple_b32`` in KernelWriter.py proves
        execution entered the block; the FALSE branch returns cleanly with no
        such frame. The frame is matched by function name, not a line number,
        so it does not drift as KernelWriter.py changes.
        """
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=True)
        try:
            a.multiple_b32(sval=None, multiple2=8, vtmp=None)
            pytest.fail("Expected an exception from inside the if-block")
        except Exception as exc:
            tb_frames = traceback.extract_tb(exc.__traceback__)
            in_block = [
                f for f in tb_frames
                if "KernelWriter.py" in f.filename and f.name == "multiple_b32"
            ]
            assert in_block, (
                "Expected a traceback frame inside Assert.multiple_b32; got "
                f"{[(f.filename, f.name) for f in tb_frames]}"
            )

    def test_derived_from_debug_config_true(self):
        """End-to-end: makeDebugConfig(EnableAsserts=True) -> enters if-block at L9867."""
        dc = makeDebugConfig({"EnableAsserts": True})
        a = Assert(laneSGPRCount=2, wavefrontSize=64, enableAsserts=dc.enableAsserts)
        with pytest.raises(Exception):
            a.multiple_b32(sval=None, multiple2=8, vtmp=None)
