#!/usr/bin/env python3

import base64
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from github_cli_client import GitHubCLIClient


def response(status: int, payload=None, text: str = "") -> MagicMock:
    result = MagicMock()
    result.status_code = status
    result.ok = 200 <= status < 300
    result.text = text or ("json" if payload is not None else "")
    result.json.return_value = payload
    return result


class StrictRequestTest(unittest.TestCase):
    def setUp(self):
        self.client = GitHubCLIClient(token="token")
        self.client.session.request = MagicMock()

    def test_allowed_404_returns_none_without_retry(self):
        self.client.session.request.return_value = response(404, text="missing")
        result = self.client._request_json_strict(
            "GET", "https://example.invalid", error_msg="read", allow_not_found=True
        )
        self.assertIsNone(result)
        self.client.session.request.assert_called_once()

    def test_retryable_error_then_success(self):
        self.client.session.request.side_effect = [
            response(503, text="busy"),
            response(200, {"ok": True}),
        ]
        with patch("github_cli_client.time.sleep") as sleep:
            result = self.client._request_json_strict(
                "GET", "https://example.invalid", error_msg="read"
            )
        self.assertEqual(result, {"ok": True})
        sleep.assert_called_once_with(1)

    def test_nonretryable_error_includes_status_without_token(self):
        self.client.session.request.return_value = response(409, text="stale sha")
        with self.assertRaisesRegex(RuntimeError, "HTTP 409 stale sha"):
            self.client._request_json_strict(
                "PUT", "https://example.invalid", error_msg="write"
            )


class RepositoryStateApiTest(unittest.TestCase):
    def setUp(self):
        self.client = GitHubCLIClient(token="token")
        self.client.session.request = MagicMock()

    def test_branch_name_is_url_encoded(self):
        self.client.session.request.return_value = response(
            200, {"object": {"sha": "a" * 40}}
        )
        self.client.get_repository_ref("ROCm/repo", "state/branch")
        url = self.client.session.request.call_args.args[1]
        self.assertTrue(url.endswith("/git/ref/heads/state%2Fbranch"))

    def test_file_read_decodes_wrapped_base64(self):
        encoded = base64.b64encode(b"state\n").decode("ascii")
        self.client.session.request.return_value = response(
            200,
            {
                "encoding": "base64",
                "content": f"{encoded[:4]}\n{encoded[4:]}",
                "sha": "blob",
            },
        )
        self.assertEqual(
            self.client.get_repository_file("ROCm/repo", "state.json", "state"),
            ("state\n", "blob"),
        )

    def test_file_read_rejects_invalid_base64(self):
        self.client.session.request.return_value = response(
            200, {"encoding": "base64", "content": "%%%", "sha": "blob"}
        )
        with self.assertRaisesRegex(RuntimeError, "not valid UTF-8"):
            self.client.get_repository_file("ROCm/repo", "state.json", "state")

    def test_file_update_uses_optimistic_blob_sha(self):
        self.client.session.request.return_value = response(
            200, {"commit": {"sha": "c" * 40}}
        )
        result = self.client.put_repository_file(
            "ROCm/repo",
            "state.json",
            "state",
            "content",
            "message",
            blob_sha="old-blob",
        )
        payload = self.client.session.request.call_args.kwargs["json"]
        self.assertEqual(payload["sha"], "old-blob")
        self.assertEqual(result, "c" * 40)

    def test_orphan_state_objects_use_one_regular_file(self):
        self.client.session.request.side_effect = [
            response(200, {"sha": "b" * 40}),
            response(200, {"sha": "t" * 40}),
        ]
        blob = self.client.create_git_blob("ROCm/repo", "state\n")
        tree = self.client.create_git_tree("ROCm/repo", "state.json", blob)
        self.assertEqual(tree, "t" * 40)
        tree_payload = self.client.session.request.call_args_list[1].kwargs["json"]
        self.assertEqual(
            tree_payload,
            {
                "tree": [
                    {
                        "path": "state.json",
                        "mode": "100644",
                        "type": "blob",
                        "sha": "b" * 40,
                    }
                ]
            },
        )

    def test_parentless_commit_payload_has_no_parent(self):
        self.client.session.request.return_value = response(200, {"sha": "c" * 40})
        self.client.create_git_commit("ROCm/repo", "state", "t" * 40)
        payload = self.client.session.request.call_args.kwargs["json"]
        self.assertEqual(payload["parents"], [])


if __name__ == "__main__":
    unittest.main()
