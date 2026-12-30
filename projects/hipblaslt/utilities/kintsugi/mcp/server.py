# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A Model Context Protocol server on stdin and stdout, with the standard library alone.

Messages are JSON-RPC 2.0 objects, one per line (the MCP stdio transport). The server offers
tools and prompts. A tool result carries the JSON document both as text, for any client, and as
``structuredContent``. A failed tool is a result with ``isError``; a malformed request is a
JSON-RPC error.
"""

import argparse
import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from ..advisor.engine import NeedsInput
from ..advisor.jobs import Jobs
from ..schema import SchemaError, decode
from .tools import INSTRUCTIONS, PROMPTS, TOOLS, Handlers, InvalidArguments, listed_tools, prompt

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
BATCH_VERSIONS = ("2025-03-26",)  # JSON-RPC batches exist only in protocol revision 2025-03-26
SERVER = {"name": "hipblaslt-kintsugi", "title": "hipBLASLt Kintsugi", "version": "1.0.0"}

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700,
    -32600,
    -32601,
    -32602,
    -32603,
)
MAX_LINE_BYTES = 1 << 22  # one request; tool arguments are small
MAX_WORKERS = 8  # tool calls served at once
DRAIN_SECONDS = 10.0  # at end of input, the wait for calls in flight and then for cancelled jobs
REQUESTS = {"initialize", "ping", "tools/list", "tools/call", "prompts/list", "prompts/get"}


class ProtocolError(Exception):
    """A request the server answers with a JSON-RPC error of ``code``."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _identifier(message):
    """The request's ID if it is a string or an integer (MCP forbids null, bool and others)."""
    value = message.get("id")
    return value if isinstance(value, str) or type(value) is int else None


def _is_poll(message):
    """Whether a tools/call polls a job without waiting. Such a call is answered by the reader,
    not by a worker, so a job's status stays available while every worker is busy (a long
    call, or callers waiting for one discovery)."""
    params = message.get("params")
    if not isinstance(params, dict) or params.get("name") != "kintsugi_job":
        return False
    arguments = params.get("arguments")
    return not (isinstance(arguments, dict) and arguments.get("wait_seconds"))


def _blocks(message):
    """Whether a message is a tools/call that may take long, meaning any but a no-wait poll."""
    return (
        isinstance(message, dict)
        and message.get("method") == "tools/call"
        and "id" in message
        and not _is_poll(message)
    )


class Server:
    """One client session with its protocol state, tool handlers and jobs."""

    def __init__(
        self,
        work_dir,
        *,
        logic_root=None,
        bench=None,
        default_wait=50.0,
        library_free=False,
        always_on=None,
        cpu_budget=None,
        evaluation_roots=(),
        evaluation_methodology=None,
        evaluation_overrides=None,
    ):
        from ..advisor.zeroshot.always_on import parse
        from ..advisor.zeroshot.budget import Budget

        # ``library_free``: the server reads no existing logic (--no-existing-logic).
        # ``always_on``: the required settings every zero-shot build of the session carries,
        # parsed already or a mapping under the current setting names.
        self.always_on = parse(_settings(always_on))
        if self.always_on and not library_free:
            raise ValueError(
                "required settings apply to zero-shot builds: the server must read no existing "
                "logic (--no-existing-logic)"
            )
        self.work_dir = Path(work_dir)
        self.logic_root = logic_root
        self.library_free = library_free
        self.bench = bench
        self.default_wait = default_wait
        self.jobs = Jobs(self.work_dir)
        self.budget = Budget(cpu_budget)  # the CPU slots every zero-shot build here shares
        self.handlers = Handlers(self)
        self.output = None
        self.write_lock = threading.Lock()
        self.state_lock = threading.Lock()
        # Set at the end of input, after the grace period and before the registered jobs are
        # cancelled. A job registered after it is set never invokes its function.
        self.stopping = threading.Event()
        # Where, besides the work directory, the evaluation tools may read results and datasets.
        self.evaluation_roots = [Path(root) for root in evaluation_roots]
        # The server's own evaluation methodology, or its changes to the default; a call
        # can override further.
        self.evaluation_methodology = _evaluation_methodology(
            evaluation_methodology, evaluation_overrides
        )
        self.issued_plans = {}  # job id -> sha256 of the evaluation plan this session issued
        self.recorded_ingests = {}  # job id -> sha256 of the latest ingest this session stored
        # provenance.base of a session that reads no existing logic, taken before its guard
        self.provenance = None
        self.session_guard = None  # the session's file-read guard, once serving
        self.version = None  # negotiated protocol version, once initialized
        self.initialized = False

    def session_attestation(self):
        """The session's file-read audit for a job record, read when the job ends."""
        from ..advisor.zeroshot import attest

        return attest.session(self.session_guard, self.work_dir / "library-free-audit.json")

    # --- transport -----------------------------------------------------------------------

    def send(self, message):
        try:
            data = json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            data = data.encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError) as error:
            # JSON or UTF-8 cannot carry a value, so report that instead of dropping the reply.
            identifier = message.get("id") if isinstance(message, dict) else None
            if not (isinstance(identifier, str) or type(identifier) is int):
                identifier = None
            data = json.dumps(
                _error(identifier, INTERNAL_ERROR, f"unserializable reply: {type(error).__name__}"),
                ensure_ascii=True,
            ).encode("ascii")
        with self.write_lock:
            self.output.write(data + b"\n")
            self.output.flush()

    def serve(self, input_stream, output_stream):
        """Read requests until end of input; then drain or cancel what is still running."""
        self.output = output_stream
        pool = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="kintsugi-call")
        futures = set()
        try:
            for line in input_stream:
                if not line.strip():
                    continue
                for reply_or_call in self._read(line):
                    if callable(reply_or_call):
                        futures.add(pool.submit(reply_or_call))
                        futures = {future for future in futures if not future.done()}
                    else:
                        self.send(reply_or_call)
        finally:
            wait(futures, timeout=DRAIN_SECONDS)
            # A call that is still at work can register its job later than this. Such a job
            # is not among those cancelled here, and never invokes its function.
            self.stopping.set()
            self.jobs.cancel_all(wait=DRAIN_SECONDS)
            wait(futures, timeout=DRAIN_SECONDS)
            pool.shutdown(wait=False, cancel_futures=True)

    def _read(self, line):
        """Replies to send at once, and calls to run on a worker, for one line of input."""
        if len(line) > MAX_LINE_BYTES:
            return [_error(None, INVALID_REQUEST, "request too large")]
        try:
            message = decode(line if isinstance(line, bytes) else line.encode("utf-8"))
            json.dumps(message, ensure_ascii=False).encode("utf-8")  # rejects lone surrogates
        except (ValueError, SchemaError, UnicodeError, RecursionError):
            return [_error(None, PARSE_ERROR, "Parse error")]
        if isinstance(message, list):
            if self.version in BATCH_VERSIONS and any(_blocks(item) for item in message):
                # A worker sends the one reply of the batch, as inline handling would, so the
                # reader goes on meanwhile.
                return [lambda: [self.send(reply) for reply in self._batch(message)]]
            return self._batch(message)
        if isinstance(message, dict) and message.get("method") == "tools/call" and "id" in message:
            if self._ready(message) is None and not _is_poll(message):
                return [lambda: self._reply(message)]
        reply = self.handle(message)
        return [] if reply is None else [reply]

    def _batch(self, messages):
        """A JSON-RPC batch, only under a protocol revision that allows one."""
        if self.version not in BATCH_VERSIONS:
            return [_error(None, INVALID_REQUEST, "batches are not supported by this protocol")]
        if not messages:
            return [_error(None, INVALID_REQUEST, "empty batch")]
        replies = []
        for item in messages:
            if isinstance(item, dict) and item.get("method") == "initialize":
                replies.append(_error(_identifier(item), INVALID_REQUEST, "initialize in a batch"))
                continue
            reply = self.handle(item)
            if reply is not None:
                replies.append(reply)
        return [replies] if replies else []

    def _reply(self, message):
        reply = self.handle(message)
        if reply is not None:
            self.send(reply)

    # --- dispatch ------------------------------------------------------------------------

    def _ready(self, message):
        """An error reply if a request arrives before initialization, else None."""
        method = message.get("method")
        if method in ("initialize", "ping") or self.version is not None:
            return None
        return _error(_identifier(message), INVALID_REQUEST, "server not initialized")

    def handle(self, message):
        """The response to one message, or None for a notification."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Invalid Request")
        method = message.get("method")
        if not isinstance(method, str):
            if "result" in message or "error" in message:
                return None  # a response to a request this server never sends
            return _error(_identifier(message), INVALID_REQUEST, "Invalid Request")
        if "id" not in message:
            # A notification gets no reply and never runs a request method.
            if method == "notifications/initialized" and self.version is not None:
                self.initialized = True
            return None
        identifier = _identifier(message)
        if identifier is None:
            return _error(None, INVALID_REQUEST, "id must be a string or an integer")
        if method not in REQUESTS:
            return _error(identifier, METHOD_NOT_FOUND, f"Method not found: {method}")
        not_ready = self._ready(message)
        if not_ready is not None:
            return not_ready
        params = message.get("params", {})
        try:
            if params is None:
                params = {}
            if not isinstance(params, dict):
                raise ProtocolError(INVALID_PARAMS, "params must be an object")
            result = self.dispatch(method, params)
        except ProtocolError as error:
            return _error(identifier, error.code, str(error))
        except Exception as error:  # never let one request stop the server
            print(f"kintsugi: {method} failed:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return _error(identifier, INTERNAL_ERROR, f"internal error ({type(error).__name__})")
        return {"jsonrpc": "2.0", "id": identifier, "result": result}

    def dispatch(self, method, params):
        if method == "initialize":
            return self.initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": listed_tools(self.default_wait)}
        if method == "prompts/list":
            return {"prompts": PROMPTS}
        if method == "prompts/get":
            name = params.get("name")
            if not isinstance(name, str):
                raise ProtocolError(INVALID_PARAMS, "prompt name must be a string")
            try:
                return prompt(name, params.get("arguments"), library_free=self.library_free)
            except KeyError:
                raise ProtocolError(INVALID_PARAMS, f"unknown prompt {name!r}")
            except InvalidArguments as error:
                raise ProtocolError(INVALID_PARAMS, str(error))
        if method == "tools/call":
            return self.call_tool(params)
        raise ProtocolError(METHOD_NOT_FOUND, f"Method not found: {method}")

    def initialize(self, params):
        """Negotiate the protocol version. It is the client's if supported, else the newest."""
        requested = params.get("protocolVersion")
        if not isinstance(requested, str):
            raise ProtocolError(INVALID_PARAMS, "protocolVersion must be a string")
        if not isinstance(params.get("capabilities"), dict):
            raise ProtocolError(INVALID_PARAMS, "capabilities must be an object")
        client = params.get("clientInfo")
        if not isinstance(client, dict) or not isinstance(client.get("name"), str):
            raise ProtocolError(INVALID_PARAMS, "clientInfo must name the client")
        if not isinstance(client.get("version"), str):
            raise ProtocolError(INVALID_PARAMS, "clientInfo must give the client's version")
        with self.state_lock:
            if self.version is not None:
                raise ProtocolError(INVALID_REQUEST, "already initialized")
            self.version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {
            "protocolVersion": self.version,
            "capabilities": {
                "tools": {"listChanged": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": SERVER,
            "instructions": INSTRUCTIONS,
        }

    def call_tool(self, params):
        """Run a tool and return its result; a tool failure or failed job sets ``isError``.

        Raises ProtocolError for an unknown tool or arguments that break its schema.
        """
        name = params.get("name")
        if not isinstance(name, str) or name not in {tool["name"] for tool in TOOLS}:
            raise ProtocolError(INVALID_PARAMS, f"Unknown tool: {name!r}")
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ProtocolError(INVALID_PARAMS, "arguments must be an object")
        meta = params.get("_meta", {})
        if not isinstance(meta, dict):
            raise ProtocolError(INVALID_PARAMS, "_meta must be an object")
        token = meta.get("progressToken")
        if token is not None and not (isinstance(token, str) or type(token) is int):
            raise ProtocolError(INVALID_PARAMS, "progressToken must be a string or an integer")
        active = threading.Event()
        active.set()

        def progress(message, count):
            if not active.is_set():
                raise RuntimeError("the request has ended")  # detaches this listener
            self.send(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progressToken": token, "progress": count, "message": message},
                }
            )

        listener = progress if token is not None and self.output is not None else None
        try:
            result = self.handlers.call(name, arguments, listener)
        except InvalidArguments as error:
            raise ProtocolError(INVALID_PARAMS, str(error))
        except NeedsInput as error:
            result = {"needs_input": error.questions}
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            return _tool_result({"error": f"{type(error).__name__}: {error}"}, error=True)
        finally:
            active.clear()
        failed = isinstance(result, dict) and result.get("state") == "failed"
        return _tool_result(result, error=failed)


def _evaluation_methodology(methodology, overrides):
    """The server's layers over the default methodology, checked; ValueError if refused."""
    from ..advisor.zeroshot import methodology as module

    layers = {"methodology": methodology, "overrides": overrides}
    try:
        found = module.resolve(module.select(server=layers))
        module.check(found["document"])
    except module.EvaluationError as error:
        raise ValueError(f"evaluation methodology: {error}") from None
    return layers


def operator_methodology(options, guard=None):
    """The server's evaluation layers, read from the files the operator named in ``options``
    and checked; ValueError if a file is denied to the session (``guard``), is not one JSON
    object, or holds a methodology the server would refuse."""
    from ..advisor.zeroshot import methodology as module

    found = {}
    for name in ("evaluation_methodology", "evaluation_overrides"):
        path, option = getattr(options, name), "--" + name.replace("_", "-")
        found[name] = None
        if path is None:
            continue
        # As written and as resolved through links, before the file is opened.
        why = guard.reason(path) if guard is not None else None
        if why:
            raise ValueError(f"{option}: the file is denied to this session ({why})")
        try:
            found[name] = module.read(path, option)
        except module.EvaluationError as error:
            raise ValueError(str(error)) from None
    return _evaluation_methodology(found["evaluation_methodology"], found["evaluation_overrides"])


def _verdict_line(document):
    """``CHECKS PASSED``, ``CHECKS FAILED: reasons`` or ``FAILED: reasons`` of a finished
    zero-shot job."""
    job = document.get("result") if isinstance(document, dict) else None
    verdict = job.get("verdict") if isinstance(job, dict) else None
    if not isinstance(verdict, dict) or document.get("state") == "running":
        return None
    reasons = "; ".join(verdict.get("reasons") or [])
    return verdict["status"].replace("_", " ").upper() + (f": {reasons}" if reasons else "")


def _tool_result(document, *, error=False):
    """Wrap a document as text and, for an object, as the same ``structuredContent``.

    A finished zero-shot job's verdict comes first, as its own text block."""
    text = json.dumps(document, indent=1, ensure_ascii=False, default=str)
    line = _verdict_line(document)
    content = [{"type": "text", "text": text}]
    if line:
        content.insert(0, {"type": "text", "text": line[:4000]})
    result = {"content": content, "isError": error}
    if isinstance(document, dict):
        result["structuredContent"] = json.loads(text)
    return result


def _error(identifier, code, message):
    return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="hipblaslt-kintsugi mcp",
        description="Serve the Kintsugi tools to an agent over the Model Context Protocol (stdio).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("KINTSUGI_WORK_DIR", "kintsugi-mcp")),
        help="directory for job results and written logic files (default: ./kintsugi-mcp)",
    )
    parser.add_argument(
        "--logic-root",
        help="logic tree to search (default: KINTSUGI_LOGIC_ROOT or the checkout's); tool "
        "calls cannot change it",
    )
    parser.add_argument(
        "--bench",
        help="hipblaslt-bench for GPU mode (default: KINTSUGI_BENCH or PATH); tool calls "
        "cannot change it",
    )
    parser.add_argument(
        "--wait", type=float, default=50.0, help="seconds a tool waits before returning a job"
    )
    parser.add_argument(
        "--no-existing-logic",
        action="store_true",
        default=None,  # when not given, the environment variable decides, below
        help="never read a logic file or a built library that already exists (default: "
        "KINTSUGI_NO_EXISTING_LOGIC): library builds are zero-shot, with kernels written by "
        "TensileLite's generator and ranked by Origami's model where it models them, under a "
        "file-read audit that refuses and records any read of a logic tree or built library; "
        "the tools that need the logic tree are refused",
    )
    parser.add_argument(
        "--required-settings",
        metavar="JSON",
        help="what every library of a zero-shot build must have (needs --no-existing-logic), "
        'such as \'{"kernel_parameters": {"StreamK": 3}, "epilogue": "shipped"}\'',
    )
    parser.add_argument(
        "--cpu-budget",
        type=int,
        metavar="N",
        help="the most CPUs the zero-shot builds of this server use together, one per process: "
        "a library being synthesized or a helper lent to one (default: KINTSUGI_CPU_BUDGET, "
        "else every CPU the process may use, within its Slurm allocation and its memory); "
        "tool calls cannot change it",
    )
    parser.add_argument(
        "--require-masks",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="refuse to start unless HIP_, ROCR_ and CUDA_VISIBLE_DEVICES are all -1 (default: "
        "on with --no-existing-logic)",
    )
    parser.add_argument(
        "--coverage-cache",
        type=Path,
        help="cache the zero-shot problem-type matrix here (keyed by arch, toolchain, generator, "
        "sources and scorer; default: KINTSUGI_COVERAGE_CACHE, else no cache)",
    )
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        action="append",
        default=[
            Path(root)
            for root in os.environ.get("KINTSUGI_EVALUATION_ROOT", "").split(os.pathsep)
            if root
        ],
        help="a directory, besides the work directory, the evaluation tools may read results "
        "and datasets from (repeatable; default: KINTSUGI_EVALUATION_ROOT); tool calls cannot "
        "change it",
    )
    parser.add_argument(
        "--evaluation-methodology",
        type=Path,
        default=os.environ.get("KINTSUGI_EVALUATION_METHODOLOGY") or None,
        metavar="FILE",
        help="a complete evaluation methodology (one JSON object) this server plans with "
        "instead of the built-in default (default: KINTSUGI_EVALUATION_METHODOLOGY); a tool "
        "call can still override or replace it. A server that reads no existing logic reads "
        "it under its deny rules",
    )
    parser.add_argument(
        "--evaluation-overrides",
        type=Path,
        default=os.environ.get("KINTSUGI_EVALUATION_OVERRIDES") or None,
        metavar="FILE",
        help="entries to change in the evaluation methodology (JSON: steps and settings, "
        "merged into it; default: KINTSUGI_EVALUATION_OVERRIDES); a tool call can override "
        "further",
    )
    options = parser.parse_args(argv)
    if options.no_existing_logic is None:
        options.no_existing_logic = _no_existing_logic(os.environ)
    if options.require_masks is None:
        options.require_masks = options.no_existing_logic
    if options.require_masks:
        from ..advisor.zeroshot.provenance import DEVICE_MASKS

        unmasked = [name for name in DEVICE_MASKS if os.environ.get(name) != "-1"]
        if unmasked:
            parser.error(
                f"{', '.join(unmasked)} must be -1 for a server that reads no existing logic "
                "(a zero-shot build is CPU-only); set them, or pass --no-require-masks"
            )
    if options.cpu_budget is not None and options.cpu_budget < 1:
        parser.error("--cpu-budget must be a positive integer")
    from ..advisor.zeroshot import budget

    try:
        budget.settings(options.cpu_budget)
    except ValueError as error:
        parser.error(str(error))
    if options.required_settings:
        from ..advisor.zeroshot.always_on import AlwaysOnError, parse

        if not options.no_existing_logic:
            parser.error("--required-settings applies to zero-shot builds: add --no-existing-logic")
        try:
            options.required_settings = parse(_settings(json.loads(options.required_settings)))
        except (json.JSONDecodeError, AlwaysOnError) as error:
            parser.error(f"--required-settings: {error}")
    return options


def _no_existing_logic(environment):
    """Whether the environment asks for a server that reads no existing logic. It does when
    the variable is set to anything but an empty string or 0."""
    return environment.get("KINTSUGI_NO_EXISTING_LOGIC", "") not in ("", "0")


def _settings(value):
    """Required settings as an operator gives them (``--required-settings``, a server's
    default), for ``always_on.parse``. Raises AlwaysOnError for a mapping with a key that is
    not a setting, in the words ``parse`` has for a mapping it cannot take. ``parse`` also
    accepts the keys of earlier records, and an operator may name only the current ones."""
    from ..advisor.zeroshot.always_on import AlwaysOnError

    if isinstance(value, dict) and set(value) - {"kernel_parameters", "epilogue"}:
        raise AlwaysOnError(
            "required_settings takes {'kernel_parameters': {...}, 'epilogue': [...]}"
        )
    return value


def main(argv=None):
    options = arguments(sys.argv[1:] if argv is None else argv)
    if options.no_existing_logic:
        from ..advisor.zeroshot import budget

        # The workers of a zero-shot server and the tools it starts inherit one thread each.
        budget.limit_threads()
    # The protocol owns file descriptor 1. Point it, and Python's stdout, at stderr so that a
    # diagnostic printed by the generator or a native module cannot corrupt a message.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    from ..advisor.gpu import bench_executable

    # Resolve the operator's paths once, before any job changes directory.
    server = Server(
        options.work_dir.resolve(),
        logic_root=str(Path(options.logic_root).resolve()) if options.logic_root else None,
        bench=bench_executable(options.bench) or options.bench,
        default_wait=options.wait,
        library_free=options.no_existing_logic,
        always_on=options.required_settings,
        cpu_budget=options.cpu_budget,
        evaluation_roots=[root.resolve() for root in options.evaluation_root],
    )

    def methodology(guard=None):
        try:
            return operator_methodology(options, guard)
        except ValueError as error:
            raise SystemExit(f"hipblaslt-kintsugi mcp: {error}") from None

    def set_coverage_cache():
        # Every server answers kintsugi_problem_type_support, whether or not it reads
        # existing logic.
        if options.coverage_cache:
            from ..advisor.zeroshot import coverage

            try:
                directory = options.coverage_cache.resolve()
            except (OSError, RuntimeError):  # a link that leads back to itself
                directory = None  # unusable, so no cache, not even the environment's
            coverage.set_cache_dir(directory)

    if not options.no_existing_logic:
        set_coverage_cache()
        server.evaluation_methodology = methodology()
        server.serve(sys.stdin.buffer, protocol)
        return 0
    # The whole session is guarded. The logic tree (the operator's or the default one) and every
    # built library are refused; the work directory, where the jobs write, stays open.
    from ..advisor.zeroshot import provenance
    from ..advisor.zeroshot.guard import LibraryFree, existing_children

    # What the work directory held before this session (earlier jobs and their libraries) is
    # denied too, so a job reads back only what this session writes.
    earlier = existing_children(server.work_dir)
    denied = [server.logic_root or os.environ.get("KINTSUGI_LOGIC_ROOT"), *earlier]
    server.provenance = provenance.base(library_free=True, deny_roots=denied)  # before the guard
    set_coverage_cache()
    guard = LibraryFree(
        denied_roots=denied,
        allowed_roots=[server.work_dir],
        log_path=server.work_dir / "library-free-audit.json",
    )
    server.session_guard = guard
    with guard:
        # Inside the guard, the operator's files are read under the session's deny rules,
        # and the read is in its audit.
        server.evaluation_methodology = methodology(guard)
        server.serve(sys.stdin.buffer, protocol)
    return 0
