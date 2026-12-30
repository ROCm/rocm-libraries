# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A call that fails with an error whose text cannot be printed fails a ``HelperPool.map`` as any
other error does. The note of why the pool stopped, a helper's report of a failed call and of a
failed set-up are made without printing what cannot be printed. The helpers are real spawned
processes."""

import pytest
from kintsugi.advisor.zeroshot import helpers

from . import unprintable_cases as cases


def owner(value):
    """The owner's own call, which does what the helpers' function does."""
    if value == 13:
        raise KeyError(cases.Mute())
    if value == 17:
        raise KeyError(cases.Halt())
    return value


def test_the_error_of_these_tests_has_no_text():
    with pytest.raises(RuntimeError, match="has no repr"):
        str(KeyError(cases.Mute()))
    with pytest.raises(RuntimeError, match="has no repr"):
        str(cases.Stop(cases.Mute()))


def test_the_owners_failed_call_fails_the_map_with_its_own_error():
    """The owner computes the last argument itself. Its error is what the map raises, as one
    process raises it, and the pool then says why it takes no more work."""
    with helpers.HelperPool(2) as pool:
        pool.install("echo", cases.echo)
        with pytest.raises(KeyError) as failure:
            pool.map("echo", [1, 2, 3, 13], local=owner)
        assert type(failure.value.args[0]) is cases.Mute
        with pytest.raises(helpers.HelperError, match="takes no more work .KeyError"):
            pool.map("echo", [1], local=owner)
    report = pool.report()
    assert report["clean"] and report["failed"] is None
    assert [row["exit"] for row in report["helpers"]] == [0, 0]


def test_a_helpers_failed_call_is_reported_and_the_helper_stays_up():
    """A helper's function raises the error. The helper reports the call as failed, with the
    error's type, and runs to its end; the map fails with that report."""
    with helpers.HelperPool(1) as pool:
        pool.install("echo", cases.echo)
        with pytest.raises(helpers.HelperError, match=r"helper 1 .* failed: KeyError"):
            pool.map("echo", [13, 1])
    report = pool.report()
    assert report["clean"] and "failed: KeyError" in report["failed"]
    assert [row["exit"] for row in report["helpers"]] == [0]


def test_the_owner_meets_itself_what_a_helpers_failed_call_was_given():
    """With a local function the owner computes the argument of a helper's failed call. Its
    own error is the one raised, not a failure of the helper."""
    with helpers.HelperPool(1) as pool:
        pool.install("echo", cases.echo)
        with pytest.raises(KeyError) as failure:
            pool.map("echo", [13, 1, 2], local=owner)
        assert type(failure.value.args[0]) is cases.Mute
    report = pool.report()
    assert report["clean"] and [row["exit"] for row in report["helpers"]] == [0]


def test_a_failed_set_up_is_reported_by_the_first_call():
    with helpers.HelperPool(1) as pool:
        pool.install("refused", cases.refused)
        with pytest.raises(helpers.HelperError, match="set-up failed: KeyError"):
            pool.map("refused", [1])
    report = pool.report()
    assert report["clean"] and "set-up failed: KeyError" in report["failed"]
    assert [row["exit"] for row in report["helpers"]] == [0]


def test_a_result_that_fails_to_load_without_text_fails_the_map_as_one_that_cannot_be_read():
    with helpers.HelperPool(1) as pool:
        pool.install("unloadable", cases.unloadable)
        unread = r"helper 1 \(pid \d+\) sent a result that cannot be read: \(its text"
        with pytest.raises(helpers.HelperError, match=unread):
            pool.map("unloadable", [1])
    report = pool.report()
    assert report["clean"] and "cannot be read" in report["failed"]
    assert [row["exit"] for row in report["helpers"]] == [0]


def test_printing_that_ends_with_what_is_not_an_exception_does_not_replace_the_error():
    """Whatever printing the error raises, an ``Exception`` or not, in the owner the map
    raises the error itself, and a helper reports its failed call and stays up."""
    with helpers.HelperPool(1) as pool:
        pool.install("echo", cases.echo)
        with pytest.raises(KeyError) as failure:
            pool.map("echo", [1, 17], local=owner)
        assert type(failure.value.args[0]) is cases.Halt
    assert pool.report()["clean"]
    with helpers.HelperPool(1) as pool:
        pool.install("echo", cases.echo)
        with pytest.raises(helpers.HelperError, match=r"helper 1 .* failed: KeyError"):
            pool.map("echo", [17, 1])
    report = pool.report()
    assert report["clean"] and [row["exit"] for row in report["helpers"]] == [0]


def test_an_error_that_can_be_printed_is_reported_as_it_always_was():
    """An error that formats itself is reported in its own words, as an f-string prints it."""
    with helpers.HelperPool(1) as pool:
        pool.install("echo", cases.echo)
        with pytest.raises(helpers.HelperError, match=r"failed: Own: in its own words$"):
            pool.map("echo", [19, 1])
    assert pool.report()["failed"].endswith("failed: Own: in its own words")


def test_what_ends_the_owners_call_from_outside_passes_through_the_map():
    """It is not an ``Exception``. The map notes why the pool stopped and lets it pass, whatever
    its text."""

    def interrupted(_value):
        raise cases.Stop(cases.Mute())

    with helpers.HelperPool(1) as pool:
        pool.install("echo", cases.echo)
        with pytest.raises(cases.Stop):
            pool.map("echo", [1, 2], local=interrupted)
        with pytest.raises(helpers.HelperError, match="takes no more work .Stop"):
            pool.map("echo", [1], local=owner)
    assert pool.report()["clean"]
