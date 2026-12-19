# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/snapshot.py list_prs: the poll reads only what changed. A PR whose head, last update and auto-merge are
its record's keeps the record, with the short row's merge state, review decision, checks, draft state and labels; a
changed or new PR is read in full by number; every PR is read in full when the last such read is FULL_RELIST_MIN old;
the change fingerprint and the poll share the short rows in a tick. GitHub is a fake that fails the test on a read
that should not happen; no network."""

import datetime as dt
import pathlib
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rkmon_lib import gh, gh_reads, snapshot  # noqa: E402
from rkmon_lib.store import empty_state  # noqa: E402

CFG = {"repo": "o/r", "scope": {"labels": ["scope: a"], "path_labels": []}}
T1, T2 = "2026-11-10T00:00:00Z", "2026-11-11T00:00:00Z"
NO_ORG = "gh api graphql: Resource not accessible by personal access token"


def ago(minutes: float) -> str:
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def rollup(state: str) -> dict:
    counts = [{"state": state, "count": 3}]
    return {
        "state": state,
        "contexts": {
            "totalCount": 3,
            "checkRunCountsByState": counts,
            "statusContextCountsByState": [],
        },
    }


class FakeGitHub:
    """The open PRs (number -> their state), answered as the PR search (_SEARCH), the short rows (_SLIM) and the reads
    by number (_BY_NUMBER) give them."""

    def __init__(self, test):
        self.test = test
        self.prs = {
            n: {
                "head": f"{n:040d}",
                "updated": T1,
                "merge_state": "CLEAN",
                "decision": None,
                "ci": "SUCCESS",
                "auto": None,
                "title": f"PR {n}",
            }
            for n in (7, 8)
        }
        self.full_searches, self.short, self.numbers = [], [], []
        self.full_search_fails = False
        self.no_org = False

    def short_row(self, n: int) -> dict:
        p = self.prs[n]
        return {
            "number": n,
            "isDraft": False,
            "updatedAt": p["updated"],
            "headRefOid": p["head"],
            "mergeable": "MERGEABLE",
            "mergeStateStatus": p["merge_state"],
            "reviewDecision": p["decision"],
            "autoMergeRequest": p["auto"] and {"enabledAt": p["auto"]},
            "labels": {"nodes": [{"name": "scope: a"}]},
            "statusCheckRollup": rollup(p["ci"]),
        }

    def full(self, n: int, requests: bool = True) -> dict:
        p = self.prs[n]
        node = dict(
            self.short_row(n),
            title=p["title"],
            createdAt=T1,
            additions=1,
            deletions=1,
            changedFiles=1,
            author={"login": "dev-a"},
            baseRefName="develop",
            headRefName="b",
            autoMergeRequest=p["auto"]
            and {"enabledAt": p["auto"], "mergeMethod": "SQUASH", "enabledBy": None},
            closingIssuesReferences={"nodes": []},
            commits={
                "nodes": [
                    {
                        "commit": {
                            "oid": p["head"],
                            "committedDate": T1,
                            "statusCheckRollup": rollup(p["ci"]),
                        }
                    }
                ]
            },
            latestOpinionatedReviews={"nodes": []},
        )
        del node["statusCheckRollup"]
        if requests:
            node["reviewRequests"] = {"nodes": []}
        return node

    def graphql(self, query, timeout=120, attempts=3, **v):
        if "pullRequest(number:" in query:
            if self.no_org and "reviewRequests" in query:
                raise gh.GhError(NO_ORG)
            self.test.assertIn("fragment PR on PullRequest {", query)
            ns = [int(x) for x in re.findall(r"pullRequest\(number: (\d+)\)", query)]
            self.numbers.append(ns)
            nodes = {f"p{n}": self.full(n, "reviewRequests" in query) for n in ns}
            return {"repository": nodes}
        self.test.assertIn("search(", query)
        if "...PR" in query:
            if self.full_search_fails:
                self.test.fail("every PR read in full")
            self.full_searches.append(v["q"])
            nodes = [self.full(n) for n in self.prs]
        else:
            self.short.append(v["q"])
            nodes = [self.short_row(n) for n in self.prs]
        page = {"hasNextPage": False, "endCursor": None}
        return {"search": {"issueCount": len(nodes), "pageInfo": page, "nodes": nodes}}


class Base(unittest.TestCase):
    def setUp(self):
        self.gh = FakeGitHub(self)
        p = mock.patch.object(gh, "graphql", self.gh.graphql)
        p.start()
        self.addCleanup(p.stop)
        self.st = empty_state()
        self.first = snapshot.list_prs(
            CFG, self.st
        )  # no full read on record: one search
        self.st["prs"] = {str(r["n"]): dict(r, status="open") for r in self.first}
        self.gh.full_search_fails = True

    def listed(self) -> dict:
        return {r["n"]: r for r in snapshot.list_prs(CFG, self.st)}


class TestListPrs(Base):
    def test_the_first_list_reads_every_pr_in_one_search_and_records_when(self):
        self.assertEqual(len(self.gh.full_searches), 1)
        self.assertEqual([r["n"] for r in self.first], [7, 8])
        self.assertLess(
            snapshot.minutes_since(self.st[snapshot.LISTED_AT]), 1
        )  # the next full read is due an hour on

    def test_nothing_changed_reads_no_pr_in_full(self):
        self.assertEqual(snapshot.list_prs(CFG, self.st), self.first)
        self.assertEqual(self.gh.numbers, [])

    def test_a_changed_head_is_read_by_number_alone(self):
        self.gh.prs[8].update(head="9" * 40, updated=T2, title="PR 8, pushed")
        got = self.listed()
        self.assertEqual(self.gh.numbers, [[8]])
        self.assertEqual((got[8]["head"], got[8]["title"]), ("9" * 40, "PR 8, pushed"))
        self.assertEqual(got[7], self.first[0])

    def test_a_change_of_its_last_update_alone_reads_the_pr_by_number(self):
        """A new comment, label or title moves only `updated`: the record is read again in full."""
        self.gh.prs[7].update(updated=T2, title="PR 7, renamed")
        got = self.listed()
        self.assertEqual(self.gh.numbers, [[7]])
        self.assertEqual(got[7]["title"], "PR 7, renamed")
        self.assertEqual(got[8], self.first[1])

    def test_auto_merge_armed_reads_the_pr_by_number(self):
        self.gh.prs[7]["auto"] = T2
        got = self.listed()
        self.assertEqual(self.gh.numbers, [[7]])
        self.assertEqual(got[7]["auto_merge"]["at"], T2)

    def test_merge_state_decision_and_checks_alone_update_the_record_with_no_read(self):
        self.gh.prs[7].update(merge_state="BLOCKED", decision="APPROVED", ci="FAILURE")
        got = self.listed()
        self.assertEqual(self.gh.numbers, [])
        self.assertEqual(
            (got[7]["merge_state"], got[7]["review_decision"], got[7]["ci_rollup"]),
            ("BLOCKED", "APPROVED", "FAILURE"),
        )
        self.assertEqual(got[7]["ci_counts"], "3 FAILURE=3")
        self.assertEqual(got[7]["title"], "PR 7")  # the rest from the record

    def test_a_closed_record_or_a_new_pr_is_read_by_number(self):
        self.st["prs"]["7"]["status"] = "closed"
        del self.st["prs"]["8"]
        self.listed()
        self.assertEqual(self.gh.numbers, [[7, 8]])

    def test_every_pr_is_read_in_full_when_the_last_full_read_is_an_hour_old(self):
        self.st[snapshot.LISTED_AT] = ago(snapshot.FULL_RELIST_MIN - 1)
        self.listed()
        self.assertEqual(len(self.gh.full_searches), 1)
        self.st[snapshot.LISTED_AT] = ago(snapshot.FULL_RELIST_MIN + 1)
        self.gh.full_search_fails = False
        self.listed()
        self.assertEqual(len(self.gh.full_searches), 2)
        self.assertLess(snapshot.minutes_since(self.st[snapshot.LISTED_AT]), 1)

    def test_a_login_with_no_organization_access_reads_them_without_review_requests(
        self,
    ):
        self.gh.no_org = True
        self.gh.prs[8].update(head="9" * 40, updated=T2)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(
            gh, "rest", return_value=["dev-b"]
        ) as rest:
            got = {
                r["n"]: r
                for r in snapshot.list_prs(dict(CFG, paths={"cache": d}), self.st)
            }
        self.assertEqual(got[8]["review_requests"], ["dev-b"])
        self.assertEqual(
            rest.call_args.args[0], "repos/o/r/pulls/8/requested_reviewers"
        )

    def test_the_fingerprint_and_the_poll_share_the_short_rows(self):
        with gh_reads.scope(gh_reads.Reads()):
            snapshot._prs_by_label(CFG, self.st, None)
            snapshot._prs_by_shared_label(CFG, self.st, None)
            snapshot.list_prs(CFG, self.st)
        self.assertEqual(self.gh.short, [snapshot.label_query(CFG, ["scope: a"])])


if __name__ == "__main__":
    unittest.main()
