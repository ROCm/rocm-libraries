# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GitHub's REST rows for the tests' fakes. A test writes a short row (login, at, url, body, id; a review's state and
commit; a review comment's path and line; the author's type, User when none), and these give it as GitHub answers it,
for the readers that take GitHub's answer whole and filter it in Python (rkmon_lib/gh_reads.py).
"""


def _user(row: dict, login: str | None) -> dict:
    return {"login": row.get("login", login), "type": row.get("type", "User")}


def comment(row: dict, login: str | None = None) -> dict:
    """An issue comment or a review comment; LOGIN: its author when the row names none."""
    out = {
        "id": row.get("id"),
        "user": _user(row, login),
        "created_at": row.get("at"),
        "html_url": row.get("url"),
        "body": row.get("body"),
    }
    for k in ("path", "line"):
        if k in row:
            out[k] = row[k]
    return out


def review(row: dict, login: str | None = None) -> dict:
    """A formal review; LOGIN: its author when the row names none."""
    return {
        "id": row.get("id"),
        "user": _user(row, login),
        "submitted_at": row.get("at"),
        "html_url": row.get("url"),
        "state": row.get("state"),
        "commit_id": row.get("commit"),
        "body": row.get("body"),
    }
