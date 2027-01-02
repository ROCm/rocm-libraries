#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Drive a Kintsugi MCP server over stdio through one library build and keep every message.

Usage: mcp_client.py --out DIR (--request TEXT | --request-file FILE) [options] -- SERVER COMMAND...

The client starts SERVER COMMAND (for example ``mcp-server.sh --work-dir DIR/work``) and asks
``kintsugi_capabilities`` what the server can do. It prints the answer in words. These are the
request modes the server offers, with the server's reason for one it does not, and its scoring
backends.
It sends the request, without the white space around it and with no structured override, to
``kintsugi_parse_request`` and ``kintsugi_build_library``, polls ``kintsugi_job`` until the job
ends, then calls each ``--then`` tool for that job. Nothing of Kintsugi is imported. The library
is produced only through the server's tools.

Before it builds, the client checks that the server offers every tool it will call, that each
planned call fits the schema the tool advertises (argument names, required arguments and number
bounds; types are left to the server), that library mode is available, and that the parsed
request is ready and is a library request. Every other check of an answer is the caller's.

When the job ends, the client prints the support table of its record (``support_matrix``, what
was built for each data type and transA/transB), the directory the server wrote the logic files
to, and then the line that says how the job ended.

DIR receives ``mcp-transcript.jsonl`` (every message in both directions with its time),
``capabilities.json``, ``parsed-request.json``, ``build-result.json`` (the last answer about the
job) and one ``<tool>.json`` per ``--then`` tool (``<tool>-2.json`` for a second call of it). One
directory records one session, so DIR must hold none of these files yet.

The exit status is 0 when the job succeeded and every ``--then`` tool answered. With
``--parse-only`` it is 0 when the request is ready to build as a library. It is 1 when the
server asked a question, a check before the build failed, a tool or the job failed, the job
ended in another state or the server stopped. It is 2 for a usage error, which includes a DIR
that holds an earlier session.
"""

import argparse
import json
import math
import re
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import NamedTuple

PROTOCOL_VERSION = "2025-06-18"
CLIENT = {"name": "kintsugi-reference-client", "version": "1"}
CAPABILITIES, PARSE, BUILD, JOB = (
    "kintsugi_capabilities",
    "kintsugi_parse_request",
    "kintsugi_build_library",
    "kintsugi_job",
)
TRANSCRIPT = "mcp-transcript.jsonl"
RECORDS = {
    CAPABILITIES: "capabilities.json",
    PARSE: "parsed-request.json",
    BUILD: "build-result.json",
}
BUILD_WAIT = 30  # seconds the build call waits, so that the job's ID is known early
WIDTH = 116  # columns of a printed capability line; a longer one continues indented
EXIT_WAIT = 120  # seconds the server gets to stop once its input is closed


class ClientError(Exception):
    """The session cannot go on after a JSON-RPC error, a malformed answer, or without a server."""


class Later(NamedTuple):
    """The tool, the arguments and the answer file of one ``--then`` call."""

    tool: str
    arguments: dict
    record: str


class Answer(NamedTuple):
    """What a tool returned.

    ``document`` is its JSON document, ``failed`` the tool's own error flag (``isError``) and
    ``verdict`` the leading text block of a finished zero-shot job (``CHECKS PASSED``,
    ``CHECKS FAILED: reasons`` or ``FAILED: reasons``), else None.
    """

    document: object
    failed: bool
    verdict: str | None

    @property
    def questions(self):
        """What the server asks before it acts (``needs_input``), as a list."""
        document = self.document if isinstance(self.document, dict) else {}
        return _listed(document.get("needs_input"))


class Session:
    """One stdio session with a server process, every message of it kept in ``transcript``."""

    def __init__(self, command, transcript, *, on_progress=None):
        try:
            self._transcript = open(transcript, "x", buffering=1, encoding="utf-8")
        except OSError as error:
            raise ClientError(f"cannot start the transcript: {error}") from None
        self._on_progress = on_progress
        self._arrived = threading.Condition()
        self._responses = []
        self._broken = None  # why no further response can arrive
        self._next = 0
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except OSError as error:
            self._transcript.close()
            raise ClientError(f"cannot start the server: {error}") from None
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        self.close(wait=EXIT_WAIT if kind is None else 5)

    def _log(self, direction, message):
        if not self._transcript.closed:
            record = {"t": time.time(), "dir": direction, "msg": message}
            self._transcript.write(json.dumps(record) + "\n")

    def _read(self):
        broken = "the server closed its output"
        try:
            for line in self.process.stdout:
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise ValueError
                except ValueError:
                    text = line.decode("utf-8", errors="replace")
                    with self._arrived:
                        self._log("server->client", {"unparsed": text})
                    broken = f"the server wrote a line that is not a message: {text[:200]!r}"
                    break
                with self._arrived:
                    self._log("server->client", message)
                    if "method" not in message:  # a response, well formed or not
                        self._responses.append(message)
                        self._arrived.notify_all()
                params = message.get("params")
                if message.get("method") == "notifications/progress" and self._on_progress:
                    self._on_progress(params if isinstance(params, dict) else {})
        except Exception as error:  # a waiting request must not wait for a reader that is gone
            broken = f"the client stopped reading: {type(error).__name__}: {error}"
        finally:
            with self._arrived:
                self._broken = broken
                self._arrived.notify_all()

    def _send(self, message):
        with self._arrived:
            self._log("client->server", message)
        try:
            self.process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except (OSError, ValueError):
            raise ClientError(f"the server stopped before {message['method']}") from None

    def notify(self, method, params=None):
        """Send a notification, which is a message that gets no reply."""
        self._send({"jsonrpc": "2.0", "method": method, **_params(params)})

    def request(self, method, params=None):
        """Send a request and return its result object; any other answer raises ``ClientError``."""
        self._next += 1
        identifier = self._next
        self._send({"jsonrpc": "2.0", "id": identifier, "method": method, **_params(params)})
        with self._arrived:
            while not self._responses:
                if self._broken:
                    raise ClientError(f"no reply to {method}: {self._broken}")
                self._arrived.wait()
            reply = self._responses.pop(0)
        # One request is pending at a time, so the next response answers it. An error can carry
        # a null ID when the server refuses a request it could not read.
        if "error" in reply:
            raise ClientError(f"{method}: {json.dumps(reply['error'])}")
        if reply.get("id") != identifier or not isinstance(reply.get("result"), dict):
            raise ClientError(
                f"{method}: not an answer to request {identifier}: {json.dumps(reply)[:400]}"
            )
        return reply["result"]

    def start(self):
        """Open the session; returns the server's ``initialize`` result."""
        hello = self.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT},
        )
        self.notify("notifications/initialized")
        return hello

    def tools(self):
        """The tools the server offers, by name."""
        try:
            return {tool["name"]: tool for tool in self.request("tools/list")["tools"]}
        except (TypeError, KeyError):
            raise ClientError("tools/list: the reply does not list tools") from None

    def tool(self, name, arguments, *, progress=None):
        """Call a tool. ``progress`` is a token under which the server then reports progress."""
        params = {"name": name, "arguments": arguments}
        if progress is not None:
            params["_meta"] = {"progressToken": progress}
        result = self.request("tools/call", params)
        try:
            texts = [
                block.get("text", "")
                for block in result.get("content") or []
                if block.get("type") == "text"
            ]
        except AttributeError:
            raise ClientError(f"{name}: the result's content is not a list of blocks") from None
        document = result.get("structuredContent")
        if document is None and texts:
            try:
                document = json.loads(texts[-1])
            except ValueError:
                document = texts[-1]
        verdict = texts[0] if len(texts) > 1 else None
        return Answer(document, bool(result.get("isError")), verdict)

    def close(self, wait=EXIT_WAIT):
        """Close the server's input and return its exit status, stopping it after ``wait`` s."""
        if self._transcript.closed:
            return self.process.returncode
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            status = self.process.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                status = self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                status = self.process.wait()
        self._reader.join(timeout=10)  # the last messages reach the transcript first
        with self._arrived:
            self._log("meta", {"server_exit": status})
            self._transcript.close()
        return status


def _params(params):
    return {} if params is None else {"params": params}


def _listed(value):
    return [value] if isinstance(value, str) else list(value or [])


def _seconds(text):
    """A wait in seconds, finite and positive, so that a poll neither fails nor spins."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive, finite number of seconds")
    return value


def _later_tool(text):
    """``TOOL`` or ``TOOL=ARGUMENTS`` as (name, arguments); ``@FILE`` reads the arguments."""
    name, _, value = text.partition("=")
    try:
        if value.startswith("@"):
            value = Path(value[1:]).read_text(encoding="utf-8")
        arguments = json.loads(value) if value else {}
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{name}: {error}") from None
    # The name also names the answer's file, so it holds no path separator.
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not isinstance(arguments, dict):
        raise argparse.ArgumentTypeError(f"{text!r}: expected TOOL or TOOL=<JSON object>")
    if "job_id" in arguments:
        raise argparse.ArgumentTypeError(f"{name}: the client gives the job's ID itself")
    return name, arguments


def options(argv):
    """Parse the command line; everything after the first ``--`` is the server command."""
    parser = argparse.ArgumentParser(
        prog="mcp_client.py",
        usage="%(prog)s --out DIR (--request TEXT | --request-file FILE) [options] "
        "-- SERVER COMMAND...",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        required=True,
        help="directory for the records of this session; it must hold none yet",
    )
    request = parser.add_mutually_exclusive_group(required=True)
    request.add_argument("--request", metavar="TEXT", help="the request, in the person's words")
    request.add_argument(
        "--request-file", metavar="FILE", type=Path, help="a file that holds the request"
    )
    parser.add_argument(
        "--parse-only", action="store_true", help="stop once the request is parsed; build nothing"
    )
    parser.add_argument(
        "--poll",
        metavar="SECONDS",
        type=_seconds,
        default=600.0,
        help="seconds each kintsugi_job call waits for the job, within the limits the server "
        "advertises (default 600)",
    )
    parser.add_argument(
        "--then",
        metavar="TOOL[=ARGUMENTS]",
        type=_later_tool,
        action="append",
        default=[],
        help="a tool to call once the job has ended, in the order given; ARGUMENTS is a JSON "
        "object or @FILE without job_id: the job's ID is added where the tool takes one "
        "(repeatable)",
    )
    own, separator, command = list(argv), "--" in argv, []
    if separator:
        own, command = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    parsed = parser.parse_args(own)
    if not command:
        parser.error("give the server command after --")
    if parsed.parse_only and parsed.then:
        parser.error("--then needs a build: leave out --parse-only")
    if parsed.request_file is not None:
        try:
            parsed.request = parsed.request_file.read_text(encoding="utf-8")
        except OSError as error:
            parser.error(f"--request-file: {error}")
    parsed.request = parsed.request.strip()
    if not parsed.request:
        parser.error("the request is empty")
    parsed.command = command
    calls = {}
    for index, (tool, arguments) in enumerate(parsed.then):
        calls[tool] = calls.get(tool, 0) + 1
        record = f"{tool}.json" if calls[tool] == 1 else f"{tool}-{calls[tool]}.json"
        parsed.then[index] = Later(tool, arguments, record)
    records = [TRANSCRIPT, *RECORDS.values(), *(later.record for later in parsed.then)]
    if len(set(records)) < len(records):
        parser.error("--then: two answers would be saved under one file name")
    earlier = [name for name in records if (parsed.out / name).exists()]
    if earlier:
        parser.error(
            f"--out: {parsed.out} holds an earlier session ({', '.join(earlier)}): "
            "give a directory without one"
        )
    try:
        parsed.out.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(f"--out: {error}")
    return parsed


def _save(directory, name, document):
    try:
        with open(directory / name, "x", encoding="utf-8") as record:
            record.write(json.dumps(document, indent=1) + "\n")
    except OSError as error:
        raise ClientError(f"cannot write {name}: {error}") from None


def _properties(tool):
    """A tool's input schema and the properties it lists."""
    schema = tool.get("inputSchema")
    schema = schema if isinstance(schema, dict) else {}
    properties = schema.get("properties")
    return schema, properties if isinstance(properties, dict) else {}


def _misfit(tool, arguments):
    """Why ``arguments`` cannot fit the schema a tool advertises, or None.

    Argument names, required arguments and the bounds of numbers are checked; types are not.
    """
    schema, properties = _properties(tool)
    unknown = sorted(set(arguments) - set(properties))
    if unknown and schema.get("additionalProperties") is False:
        return f"takes no {', '.join(unknown)}"
    required = schema.get("required")
    absent = sorted(set(required if isinstance(required, list) else []) - set(arguments))
    if absent:
        return f"needs {', '.join(absent)}"
    for name, value in arguments.items():
        limits = properties.get(name)
        if isinstance(limits, dict) and type(value) in (int, float):
            low, high = limits.get("minimum"), limits.get("maximum")
            below = type(low) in (int, float) and value < low
            above = type(high) in (int, float) and value > high
            if below or above:
                return f"takes {name} from {low} to {high}, not {value:g}"
    return None


def _for_job(tool, arguments, job_id):
    """The arguments of a later call, with the job's ID added where the tool takes one."""
    return {**arguments, "job_id": job_id} if "job_id" in _properties(tool)[1] else arguments


def _object(answer, tool):
    """A tool's answer as a JSON object; a failed tool or another kind of answer is an error."""
    if answer.failed or not isinstance(answer.document, dict):
        raise ClientError(f"{tool} failed: {json.dumps(answer.document)[:2000]}")
    return answer.document


def _job(answer, tool, job_id=None):
    """The job record a job tool answered with; ``job_id`` is the job it must describe.

    The tool's error flag is expected on a failed job and on nothing else.
    """
    record = answer.document
    if not isinstance(record, dict) or not isinstance(record.get("job_id"), str):
        raise ClientError(f"{tool} returned no job: {json.dumps(record)[:2000]}")
    if job_id is not None and record["job_id"] != job_id:
        raise ClientError(f"{tool} answered for job {record['job_id']}, not {job_id}")
    if not isinstance(record.get("state"), str) or (answer.failed and record["state"] != "failed"):
        raise ClientError(f"{tool} failed: {json.dumps(record)[:2000]}")
    return record


def _latest(record):
    """The last progress message of a job record, or an empty string."""
    progress = record.get("progress")
    last = progress[-1] if isinstance(progress, list) and progress else None
    return last.get("message", "") if isinstance(last, dict) else ""


def _text(value):
    """A string of the server as one line that is safe to print, or None for anything else.

    Characters that are not printable (a terminal escape, a lone surrogate) and characters the
    output's encoding lacks are written as backslash escapes.
    """
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    text = "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(encoding, "backslashreplace").decode(encoding) or None


def _names(values):
    """The strings of a list, joined by commas; an empty string for anything else."""
    return ", ".join(filter(None, map(_text, values))) if isinstance(values, list) else ""


def _availability(entry):
    """The availability a mode or backend states, True or False. None without a boolean."""
    stated = entry.get("available") if isinstance(entry, dict) else None
    return stated if isinstance(stated, bool) else None


def _reasons(entry):
    """Why the server says a mode or backend is not available, from its entry alone."""
    reasons = []
    needs = _text(entry.get("needs"))
    if needs:
        reasons.append(f"it needs {needs}")
    # The GPU backend states the device nodes the server found, the variables that hide GPUs
    # and the bench.
    if entry.get("device_nodes") == []:
        reasons.append("no GPU device node")
    masks = _names(entry.get("masked_by"))
    if masks:
        reasons.append(f"masked by {masks}")
    if "bench" in entry and entry["bench"] is None:
        source = _text(entry.get("bench_source"))
        reasons.append("no bench program" + (f" ({source})" if source else ""))
    return reasons


def _unavailable(kind, name, entry):
    """The lines for a mode or backend that is not available, one per reason the server gives."""
    said = f"{kind}: {name} is not available"
    return [f"{said}: {reason}" for reason in _reasons(entry)] or [said]


def _offered(kind, entries):
    """One line per stated fact about the server's modes or backends, the available ones first."""
    entries = entries if isinstance(entries, dict) else {}
    lines = []
    for name, entry in sorted(entries.items(), key=lambda item: _availability(item[1]) is not True):
        name, available = _text(name) or "(unnamed)", _availability(entry)
        stated = entry if isinstance(entry, dict) else {}
        # An entry that is a rule, not a backend. ``auto`` says which backend it picks, and when.
        # A server may state the choice as ``resolves_to`` in place of ``uses``.
        rule = _text(stated.get("detail"))
        choice = _text(stated.get("uses")) or _text(stated.get("resolves_to"))
        if available is True:
            archs = _names(stated.get("archs"))
            lines.append(f"{kind}: {name} is available" + (f" for {archs}" if archs else ""))
        elif available is False:
            lines += _unavailable(kind, name, stated)
        elif rule:
            lines.append(f"{kind}: {name} is {rule}")
        elif choice:
            lines.append(f"{kind}: {name} uses {choice}")
        else:
            lines.append(f"{kind}: {name} is listed without an availability")
    return lines


def _described(capabilities):
    """What a server's capabilities say, as lines a person can read.

    Modes are the kinds of request the server takes (``analytical``, ``gpu``, ``library``);
    backends are what scores a kernel, such as Origami's analytical model. A missing or
    malformed field is never read as "no". An entry that states neither an availability nor
    a rule is listed as such, and so is a document that does not say whether the server reads
    existing logic. Any other such field is left out.
    """
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    tree = capabilities.get("logic_tree")
    detail = _text(tree.get("detail")) if isinstance(tree, dict) else None
    # A server may report this as ``library_free`` in place of ``no_existing_logic``.
    unread = capabilities.get("no_existing_logic", capabilities.get("library_free"))
    if unread is True:
        lines = [f"capabilities: {detail or 'this server reads no existing logic'}"]
    elif unread is False:
        lines = ["capabilities: this server reads existing logic"]
    else:
        lines = ["capabilities: the server does not say whether it reads existing logic"]
    lines += _offered("mode", capabilities.get("modes"))
    lines += _offered("backend", capabilities.get("backends"))
    note = _text(capabilities.get("note"))
    if note:
        lines.append(f"note: {note}")
    wrap = textwrap.TextWrapper(
        width=WIDTH, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False
    )
    return [part for line in lines for part in wrap.wrap(line)]


def _ask(what, questions):
    print(f"{what}: the server asks:")
    for question in questions:
        print(f"  - {question}")
    return 1


def _server(info):
    """``name version`` of the server's ``serverInfo``; anything else as the JSON it is."""
    words = [info.get(key) for key in ("name", "version")] if isinstance(info, dict) else []
    if words and all(isinstance(word, str) and word.isprintable() for word in words):
        return " ".join(words)
    return json.dumps(info)


def _support_table(record):
    """The text of the support table a finished build's record carries (``support_matrix``),
    which says what was built for each data type and transpose. Empty for a record without one."""
    result = record.get("result")
    table = result.get("support_matrix") if isinstance(result, dict) else None
    text = table.get("text") if isinstance(table, dict) else None
    return text if isinstance(text, list) and all(isinstance(line, str) for line in text) else []


def _directory(record):
    """Where the server says it wrote the job's logic files (``out_dir``), or None."""
    result = record.get("result")
    found = result.get("out_dir") if isinstance(result, dict) else None
    return found if isinstance(found, str) and found else None


def run(session, request, out, *, parse_only=False, poll=600.0, then=()):
    """Take ``request`` through parsing, the build and the ``then`` calls; the exit status."""
    hello = session.start()
    print("server:", _server(hello.get("serverInfo")))
    offered = session.tools()
    planned = [
        (CAPABILITIES, {}),
        (PARSE, {"description": request}),
        (BUILD, {"description": request, "wait_seconds": BUILD_WAIT}),
        (JOB, {"wait_seconds": poll}),
        *((later.tool, later.arguments) for later in then),
    ]
    # A call the server would refuse is found before the build. A refused poll would end the
    # session, which cancels the job, and no later session can look the job up.
    for tool, arguments in planned:
        if tool not in offered:
            raise ClientError(f"the server offers no tool named {tool}")
        reason = _misfit(offered[tool], _for_job(offered[tool], arguments, ""))
        if reason:
            raise ClientError(f"{tool} {reason}")

    capabilities = session.tool(CAPABILITIES, {})
    _save(out, RECORDS[CAPABILITIES], capabilities.document)
    modes = _object(capabilities, CAPABILITIES).get("modes")
    modes = modes if isinstance(modes, dict) else {}
    print("\n".join(_described(capabilities.document)))
    if _availability(modes.get("library")) is not True:
        print(f"{CAPABILITIES}: library mode is not available: {json.dumps(modes.get('library'))}")
        return 1

    parsed = session.tool(PARSE, {"description": request})
    _save(out, RECORDS[PARSE], parsed.document)
    document = _object(parsed, PARSE)
    ready, mode, following = (document.get(key) for key in ("ready", "mode", "next_tool"))
    if ready is not True:
        print("request: not ready to build")
        asked = parsed.questions or _listed(document.get("questions"))
        return _ask(PARSE, asked or ["the request is not ready"])
    if mode != "library" or following != BUILD:
        print(f"{PARSE}: mode {mode}, next tool {following}: this client builds libraries only")
        return 1
    print(f"request: ready to build (mode {mode}, next tool {following})")
    if parse_only:
        return 0

    job = session.tool(
        BUILD, {"description": request, "wait_seconds": BUILD_WAIT}, progress="build"
    )
    if job.questions:
        _save(out, RECORDS[BUILD], job.document)
        return _ask(BUILD, job.questions)
    job_id = _job(job, BUILD)["job_id"]
    print(f"job {job_id}: {job.document['state']}")
    while job.document["state"] == "running":
        job = session.tool(JOB, {"job_id": job_id, "wait_seconds": poll})
        latest = _latest(_job(job, JOB, job_id))
        print(
            f"{time.strftime('%H:%M:%S')} job {job_id}: {job.document['state']}"
            + (f"; {latest}" if latest else "")
        )
    _save(out, RECORDS[BUILD], job.document)
    state = job.document["state"]
    for line in _support_table(job.document):
        print(line)
    if _directory(job.document):
        print("logic files:", _directory(job.document), "(on the server's host)")
    print("result:", job.verdict or state)

    for later in then:
        tool = offered[later.tool]
        answer = session.tool(later.tool, _for_job(tool, later.arguments, job_id))
        _save(out, later.record, answer.document)
        if answer.failed:
            print(f"{later.tool} failed: {json.dumps(answer.document)[:2000]}")
            return 1
        if answer.questions:
            return _ask(later.tool, answer.questions)
        about = answer.document.get("job_id") if isinstance(answer.document, dict) else None
        if about not in (None, job_id):
            raise ClientError(f"{later.tool} answered for job {about}, not {job_id}")
        print(f"{later.tool}: saved {later.record}")
    return 0 if state == "succeeded" else 1


def main(argv=None):
    parsed = options(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(line_buffering=True)  # a redirected log follows the job

    def progress(params):
        print("progress:", params.get("message"))

    try:
        with Session(parsed.command, parsed.out / TRANSCRIPT, on_progress=progress) as session:
            status = run(
                session,
                parsed.request,
                parsed.out,
                parse_only=parsed.parse_only,
                poll=parsed.poll,
                then=parsed.then,
            )
            code = session.close()
    except ClientError as error:
        print(f"mcp_client.py: {error}", file=sys.stderr)
        return 1
    print("server exit status:", code)
    return status or (1 if code else 0)


if __name__ == "__main__":
    raise SystemExit(main())
