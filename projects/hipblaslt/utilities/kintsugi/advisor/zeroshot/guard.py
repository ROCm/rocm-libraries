# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Keep a zero-shot synthesis away from every existing kernel library, and record that it did.

A zero-shot library is synthesized from TensileLite's generator and Origami's model only. No
shipped logic file, installed ``TensileLibrary*`` file, code object or earlier generated library
may be read, listed, parsed or copied while it runs. ``LibraryFree`` enforces that inside the
process with a Python audit hook (PEP 578). Every ``open``, directory listing, ``os.walk``,
``glob`` and file copy of a denied path raises ``PermissionError`` and is recorded as a
violation, and every path the process opens is recorded in an access log. The hook cannot be
removed once installed, so it is installed once per process and switched on and off by the
guard; while it is off it records nothing.

The in-process guard sees what Python opens. A native library can open files without Python
knowing; an outside trace of the whole process (``strace -f -e trace=%file``) covers that, and
``audit_trace`` checks such a trace against the same rules.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

# Path fragments that identify an existing kernel library, wherever it is.
DENIED_FRAGMENTS = (
    "/Tensile/Logic/",  # the shipped logic tree of any checkout, build or install
    "/kintsugi-mcp-eval/",  # MCP evaluation outputs (libraries and results)
    "/hipblaslt/library/",  # installed hipBLASLt kernel libraries (lib/hipblaslt/library)
)
# File names of installed or built kernel libraries.
DENIED_NAMES = re.compile(
    r"^(TensileLibrary.*|TensileManifest.*|.*\.(co|hsaco)|hipblasltExtOpLibrary.*\.dat)$"
)
_EVENTS = {
    "open": 0,
    "os.listdir": 0,
    "os.scandir": 0,
    "os.walk": 0,
    "glob.glob": 0,
    "shutil.copyfile": 0,
    "shutil.copytree": 0,
    "os.rename": 0,
}

_LOCK = threading.RLock()
_STATE = {"installed": False, "guard": None}


def _path(argument):
    if isinstance(argument, int):
        return None  # a file descriptor, whose path was checked when it was opened
    try:
        path = os.fspath(argument)
    except TypeError:
        return None
    return os.fsdecode(path) if isinstance(path, bytes) else path


def _inside(path, root):
    return path == root or path.startswith(root + os.sep)


class LibraryFree:
    """A context that refuses access to existing kernel libraries and logs every access.

    ``denied_roots`` are directories (the logic tree, earlier output trees) denied with all they
    contain, in addition to ``DENIED_FRAGMENTS`` and ``DENIED_NAMES``. ``allowed_roots`` (the
    job's own directory) are never denied, so a job may read back the files it wrote.
    """

    def __init__(self, denied_roots=(), allowed_roots=(), log_path=None):
        # Lexical paths, because resolving one would stat the denied root itself.
        self.denied = sorted({os.path.abspath(root) for root in denied_roots if root})
        extra = os.environ.get("KINTSUGI_DENY_PATHS", "")
        self.denied += sorted({os.path.abspath(p) for p in extra.split(os.pathsep) if p})
        self.allowed = sorted({os.path.abspath(root) for root in allowed_roots if root})
        self.log_path = Path(log_path) if log_path else None
        self.accessed = {}
        self.violations = []
        self.children = {}  # pid -> what the guard of a child process checked (``absorb``)
        self.started = None
        self.stopped = None
        self.events = 0
        self.log_sha256 = None  # of the audit file, once the guard has stopped and written it

    @classmethod
    def recorded(cls, denied_roots, allowed_roots):
        """The rules of a guard as an audit recorded them, with exactly these roots, whatever
        ``KINTSUGI_DENY_PATHS`` holds. For checking a path after the fact."""
        rules = cls(allowed_roots=allowed_roots)
        rules.denied = sorted({os.path.abspath(root) for root in denied_roots or () if root})
        return rules

    # --- rules ---------------------------------------------------------------------------

    def reason(self, path):
        """Why ``path`` is denied, or None.

        The path is checked as written (made absolute) and as resolved through symbolic links,
        so a link cannot lead into a denied root. Built library file names are denied
        everywhere, allowed roots included. Between a denied and an allowed root the more
        specific (deeper) one decides, so an earlier job inside the work directory stays denied.
        """
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        text = str(path)
        if not text:
            return None
        absolute = os.path.abspath(text)
        candidates = [absolute]
        try:
            resolved = os.path.realpath(absolute)
        except (OSError, ValueError):
            resolved = absolute
        if resolved != absolute:
            candidates.append(resolved)
        for candidate in candidates:
            why = self._reason(candidate)
            if why:
                return why
        return None

    def _reason(self, absolute):
        if DENIED_NAMES.match(os.path.basename(absolute)):
            return "a built kernel library file"
        allowed = max((len(r) for r in self.allowed if _inside(absolute, r)), default=-1)
        denied = [r for r in self.denied if _inside(absolute, r)]
        deepest = max(denied, key=len, default=None)
        if deepest is not None and len(deepest) > allowed:
            return f"inside the denied library root {deepest}"
        if allowed >= 0:
            return None
        for fragment in DENIED_FRAGMENTS:
            if fragment in absolute + "/":
                return f"a kernel library path ({fragment.strip('/')})"
        return None

    # --- hook ----------------------------------------------------------------------------

    def _hook(self, event, args):
        if event not in _EVENTS or not args:
            return
        pairs = ("shutil.copyfile", "shutil.copytree", "os.rename")
        targets = list(args[:2]) if event in pairs else [args[0]]
        for target in targets:
            path = _path(target)
            if path is None:
                continue
            self.events += 1
            key = os.path.abspath(path)
            self.accessed[key] = self.accessed.get(key, 0) + 1
            why = self.reason(key)
            if why:
                self.violations.append({"event": event, "path": key, "reason": why})
                raise PermissionError(f"Kintsugi zero-shot synthesis may not read {key}: {why}")

    def __enter__(self):
        with _LOCK:
            if _STATE["guard"] is not None:
                raise RuntimeError("a file-read guard is already active in this process")
            if not _STATE["installed"]:
                sys.addaudithook(_dispatch)
                _STATE["installed"] = True
            self.started = time.time()
            _STATE["guard"] = self
        return self

    def __exit__(self, *exc):
        with _LOCK:
            _STATE["guard"] = None
            self.stopped = time.time()
        if self.log_path is not None:
            self.log_sha256 = self.write(self.log_path)
        return False

    def absorb(self, pid, events, paths, violations, complete=None):
        """Count in this audit what the guard of child process ``pid``, running under these
        rules, checked. That is its events, the paths it opened and the accesses it refused.
        ``complete`` says whether that is all of it. A child that died or was stopped did not
        report everything it opened; its refusals are counted all the same."""
        with _LOCK:
            child = self.children.setdefault(
                pid,
                {
                    "pid": pid,
                    "events_checked": 0,
                    "distinct_paths": 0,
                    "violations": 0,
                    "complete": False,
                },
            )
            child["events_checked"] += events
            child["distinct_paths"] += len(paths)
            child["violations"] += len(violations)
            if complete is not None:
                child["complete"] = complete
            self.events += events
            for path in paths:
                self.accessed[path] = self.accessed.get(path, 0) + 1
            self.violations.extend(dict(violation, pid=pid) for violation in violations)

    def report(self):
        yaml_files = sorted(path for path in self.accessed if path.endswith((".yaml", ".yml")))
        children = [self.children[pid] for pid in sorted(self.children)]
        return {
            "schema": "kintsugi.file-read-audit/1",
            "mechanism": "PEP 578 audit hook on open, os.listdir, os.scandir, os.walk, "
            "glob.glob, shutil.copyfile, shutil.copytree and os.rename",
            "denied_roots": self.denied,
            "denied_fragments": list(DENIED_FRAGMENTS),
            "denied_names": DENIED_NAMES.pattern,
            "allowed_roots": self.allowed,
            "pid": os.getpid(),
            "started": self.started,
            "stopped": self.stopped,
            "events_checked": self.events,
            "distinct_paths": len(self.accessed),
            "violations": self.violations,
            "yaml_files_opened": yaml_files,
            "clean": not self.violations,
            # Processes whose own guard reported here; their numbers are in the totals above.
            **({"child_processes": children} if children else {}),
        }

    def write(self, path):
        """Write the audit with every path accessed; return the sha256 of the bytes written.

        A guard of a share (``shares.staged``) writes its audit as a new file, never in
        place of anything and never through a link, because the share's directory is its own.
        The audit of a library of a share names the paths of the share's tree as they are in
        the job, as the library's record does, because the audit goes into the job with it."""
        from . import shares

        report = self.report()
        report["paths"] = sorted(self.accessed)
        share = shares.staged(self.allowed, self.denied)
        if share and share[1]:
            report = shares.final(report, share[1], share[0])
            for name in ("allowed_roots", "paths", "yaml_files_opened"):
                report[name] = sorted(set(report[name]))
        data = (json.dumps(report, indent=1, sort_keys=True) + "\n").encode()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if share:
            shares.create(path, data)
        else:
            Path(path).write_bytes(data)
        return hashlib.sha256(data).hexdigest()


def _dispatch(event, args):
    guard = _STATE["guard"]
    if guard is not None:
        guard._hook(event, args)


def active():
    """The guard that is checking this process, or None."""
    return _STATE["guard"]


_READS = {"open", "openat", "openat2", "execve", "execveat"}
_OPENS = {"open", "openat", "openat2", "creat"}
_PATH_CALLS = {
    "open", "openat", "openat2", "creat", "execve", "execveat", "stat", "newfstatat", "lstat",
    "statx", "access", "faccessat", "faccessat2", "readlink", "readlinkat", "chdir", "mkdir",
    "mkdirat", "unlink", "unlinkat", "rename", "renameat", "renameat2",
}  # fmt: skip
# Calls whose first argument is a directory fd the path is relative to.
_AT_CALLS = {
    "openat", "openat2", "execveat", "newfstatat", "statx", "faccessat", "faccessat2",
    "readlinkat", "mkdirat", "unlinkat", "renameat", "renameat2",
}  # fmt: skip
_FORKS = {"clone", "clone3", "fork", "vfork"}
_EXITS = {"exit", "exit_group"}
# "[pid 12] " or "12 " (strace -o with -f), then an optional -t/-tt/-ttt/-r timestamp.
_PREFIX = re.compile(
    r"^\s*(?:\[pid\s+(\d+)\]|(\d+)\s)?\s*(?:\d+:\d+:\d+(?:\.\d+)?\s+|\d+\.\d+\s+)?"
)
_CALL = re.compile(r"(\w+)\((.*)$", re.S)
_RESUMED = re.compile(r"<\.\.\.\s+(\w+)\s+resumed>(.*)$", re.S)
_UNFINISHED = " <unfinished ...>"
# Lines that are not calls. They are exits, signals, strace's own messages and -k stack frames.
_NOTE = re.compile(r"\+\+\+ .* \+\+\+$|--- .* ---$|strace: |> ")
_EXITED = re.compile(r"\+\+\+ (?:exited with|killed by) ")
_STRING = r'"((?:[^"\\]|\\.)*)"'
_FD_PATH = r"(?:<((?:[^>\\]|\\.)*)>)?"  # the fd's path, printed by strace -y
_RESULT = re.compile(r"\s*=\s*(\?|0x[0-9a-fA-F]+|-?\d+)" + _FD_PATH)
# What can hide or move the end of a call's arguments. That is a quoted string, the path
# printed for an fd, a quote that is never closed, or a bracket.
_ARGUMENT = re.compile(r'"(?:[^"\\]|\\.)*"|(?<=[0-9D])<(?:[^>\\]|\\.)*>|["()\[\]{}]')
_PATH = re.compile(r"\s*" + _STRING + r"(\.\.\.)?")
_DIRFD = re.compile(r"\s*(AT_FDCWD|-?\d+)" + _FD_PATH + r"\s*,")
_FD = re.compile(r"\s*(\d+)" + _FD_PATH)
_WRITES = re.compile(r"\bO_(?:WRONLY|RDWR|CREAT)\b")
_ESCAPE = re.compile(r"\\(x[0-9a-fA-F]{2}|[0-7]{1,3}|.)", re.S)
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "'": 39, "\\": 92}


def _unescape(text):
    """A string as strace quotes it (``\\n``, ``\\"``, octal, ``-xx`` hex) decoded; None if an
    escape is not one strace writes."""
    if "\\" not in text:
        return text
    out, position = bytearray(), 0
    for found in _ESCAPE.finditer(text):
        out += text[position : found.start()].encode("utf-8", "surrogateescape")
        code = found.group(1)
        if code in _ESCAPES:
            out.append(_ESCAPES[code])
        elif code[0] == "x" and len(code) == 3:
            out.append(int(code[1:], 16))
        elif code[0] in "01234567" and int(code, 8) < 256:
            out.append(int(code, 8))
        else:
            return None
        position = found.end()
    out += text[position:].encode("utf-8", "surrogateescape")
    return os.fsdecode(bytes(out))


def _fd_path(text):
    """The absolute path strace -y printed for an fd, or None (a socket, a pipe, no -y)."""
    path = _unescape(text) if text else None
    if not path or not path.startswith("/"):
        return None
    return os.path.normpath(path.removesuffix(" (deleted)"))


def _result(text):
    """``(value, fd path)`` of the result that follows the closing parenthesis of a call's
    arguments (value None for ``?``). None if the arguments never close, no result follows
    them, or the fd path strace -y prints after it is cut off. In that case the opened target
    would go unchecked, whatever the rest of the line says."""
    depth = 0
    for part in _ARGUMENT.finditer(text):
        token = part.group()
        if token == '"':
            return None
        if len(token) > 1:
            continue
        if token in "([{":
            depth += 1
        elif depth:
            depth -= 1
        else:
            break
    else:
        return None
    found = _RESULT.match(text, part.end()) if token == ")" else None
    if found is None or (found.group(2) is None and text.startswith("<", found.end())):
        return None
    value = found.group(1)
    if value == "?":
        return None, found.group(2)
    # strace prints some results in hex (addresses) or octal (umask).
    base = 16 if value.startswith("0x") else 8 if value[0] == "0" and value != "0" else 10
    return int(value, base), found.group(2)


def _trace_events(trace_lines):
    """``(lines, events, unparsed, seen, exited)`` of a trace.

    An event is ``(pid, call, text, raw line, result)`` with ``result`` as ``_result`` gives it,
    which is None for a call that is cut off or never resumed. A split ``<unfinished ...>`` call
    is joined and placed where it resumed, so its result is known when it takes effect.
    ``unparsed`` lists the lines that are neither a call nor one of strace's own; ``seen`` and
    ``exited`` are the pids of the line prefixes and of the exits.
    """
    count, events, unparsed, pending = 0, [], [], {}
    seen, exited = set(), set()

    def skipped(raw, why):
        unparsed.append({"line": raw[:400], "why": why})

    def unresumed(pid, call, text, raw):
        seen.add(pid)
        events.append((pid, call, text, raw, None))
        if call in _PATH_CALLS:
            skipped(raw, f"{call} never resumed: its result is unknown")

    for line in trace_lines:
        count += 1
        head = _PREFIX.match(line)
        body = line[head.end() :].rstrip()
        if not body:
            continue
        pid = head.group(1) or head.group(2)
        pid = int(pid) if pid else None
        if _NOTE.match(body):
            if body[0] in "+-":
                seen.add(pid)
            if _EXITED.match(body):
                exited.add(pid)
            continue
        resumed = _RESUMED.match(body)
        if resumed:
            start = pending.get(pid)
            if start is None or start[0] != resumed.group(1):
                skipped(line.strip(), "a resumed call whose start is not in the trace")
                continue
            del pending[pid]
            call, text = start[0], start[1] + resumed.group(2)
            raw = start[2] + " ... " + line.strip()
        else:
            called = _CALL.match(body)
            if not called:
                skipped(line.strip(), "not a syscall line (write the trace with strace -o)")
                continue
            call, text, raw = called.group(1), called.group(2), line.strip()
            if text.endswith(_UNFINISHED):
                if pid in pending:
                    unresumed(pid, *pending[pid])
                pending[pid] = (call, text[: -len(_UNFINISHED)], raw)
                continue
        seen.add(pid)
        if call in _EXITS:
            exited.add(pid)
        result = _result(text)
        if result is None:
            skipped(raw, "a call without a result: the line is cut off or interleaved")
        events.append((pid, call, text, raw, result))
    for pid, (call, text, raw) in pending.items():
        if call in _EXITS:
            exited.add(pid)
        unresumed(pid, call, text, raw)
    return count, events, unparsed, seen, exited


def audit_trace(trace_lines, guard=None, initial_cwd=None, watch=()):
    """Check an ``strace -f -e trace=%file,%process`` log against the guard's rules.

    Returns ``{"lines", "events", "paths", "violations", "metadata", "unresolved", "unparsed",
    "processes", "initial", "watched", "status"}``. A violation is an open or exec of a denied
    path (a directory listing needs an open first), since content could have been read. A
    ``metadata`` entry is a stat, access, readlink or similar of a denied path, which reveals
    that the path exists, not what it holds. ``guard`` supplies extra denied roots; without it
    only the fixed rules apply.

    Relative paths resolve against each process's working directory, which is ``initial_cwd``
    for the traced command, inherited across clone/fork and moved by a successful chdir/fchdir.
    A relative path whose base is unknown (no ``initial_cwd``, an untracked dirfd, an
    unresolvable fchdir, a pid of unknown origin) is listed in ``unresolved``. Directory fds are
    tracked from successful opens; ``strace -y`` fd paths are used when present and are exact
    (dup2 is not traced). The path it prints for an opened fd is the open's real target and is
    checked too, so a link into a denied root is a violation.

    Quoted paths are decoded (octal and ``-xx`` hex escapes). ``unparsed`` lists what could not
    be read. That is text that is no syscall line, a resumed call without its start, a call
    without a result (none, or one whose fd path is cut off before its ``>``), a path call that
    never resumed (its path is still checked), a path strace cut short, a path or fd path with
    an unknown escape, and a path argument that is not a string. ``status`` is ``violations``,
    else ``inconclusive`` when anything is unresolved or unparsed or no call was read at all,
    else ``clean``.

    ``processes`` maps every pid seen to its ``parent`` (None if no fork of the trace created
    it) and whether it ``exited`` (an exit line or its own exit call); an unprefixed process
    that later appears with a pid is listed under that pid. ``initial`` is the pid of the
    process ``initial_cwd`` was given to (None without a pid prefix). ``watched`` maps each
    path of ``watch`` opened for writing or creation to the pids that did so.
    """
    rules = guard or LibraryFree()
    reasons = {}  # a trace repeats its paths, and each check resolves the path's links

    def denied(path):
        if path not in reasons:
            reasons[path] = rules.reason(path)
        return reasons[path]

    count, events, unparsed, seen, exited = _trace_events(trace_lines)

    # Parent of each child pid, so a child seen before its parent's clone returns inherits.
    parents = {}
    for pid, call, text, _, result in events:
        if call in _FORKS and result and result[0] is not None and result[0] > 0:
            parents[result[0]] = (pid, "CLONE_FS" in text, "CLONE_FILES" in text)

    start = os.path.abspath(initial_cwd) if initial_cwd else None
    procs = {None: ({"cwd": start}, {})}  # pid -> (fs state, fd table); None is the initial one
    claimed = []  # the first pid with no known parent is the initial process

    def proc(pid):
        # Up to a process whose state is known; a trace can give an ancestry that loops.
        children = []
        while pid not in procs and pid in parents and parents[pid][0] not in (pid, *children):
            children.append(pid)
            pid = parents[pid][0]
        if pid not in procs:
            if pid not in parents and not claimed:
                claimed.append(pid)
                procs[pid] = procs[None]
            else:
                procs[pid] = ({"cwd": None}, {})  # unknown origin, so unknown cwd
        state = procs[pid]
        for child in reversed(children):
            fs, files = state
            _, share_fs, share_files = parents[child]
            state = procs[child] = (
                fs if share_fs else dict(fs),
                files if share_files else dict(files),
            )
        return state

    watching = {os.path.normpath(os.fspath(path)): set() for path in watch}
    paths, violations, metadata, unresolved = set(), [], [], []
    for pid, call, text, raw, result in events:
        fs, files = proc(pid)
        value, fd_path = result or (None, None)
        if call in _FORKS and value is not None and value > 0:
            proc(value)  # snapshot here, because the parent may chdir later
            continue
        if call == "fchdir":
            if value == 0:
                fd = _FD.match(text)
                fs["cwd"] = (_fd_path(fd.group(2)) or files.get(int(fd.group(1)))) if fd else None
            continue
        if call not in _PATH_CALLS:
            continue
        base, why, position = fs["cwd"], "the process working directory is unknown", 0
        quoted = None
        if call in _AT_CALLS:
            dirfd = _DIRFD.match(text)
            if not dirfd:
                base, why = None, "the dirfd argument could not be parsed"
                quoted = _PATH.search(text)
            else:
                position = dirfd.end()
                annotated = _fd_path(dirfd.group(2))
                if dirfd.group(1) != "AT_FDCWD":
                    base = annotated or files.get(int(dirfd.group(1)))
                    why = f"dirfd {dirfd.group(1)} is not a tracked directory"
                elif annotated:
                    base = fs["cwd"] = annotated  # strace -y prints the working directory
        quoted = quoted or _PATH.match(text, position)
        if not quoted:
            # A failed call reached no file; a call without a result is already listed.
            if result and (value is None or value >= 0):
                unparsed.append({"line": raw[:400], "why": f"{call}: the path is not a string"})
            continue
        if not quoted.group(1):
            continue
        if quoted.group(2):
            unparsed.append({"line": raw[:400], "why": f"{call}: strace cut the path short"})
            continue
        path = _unescape(quoted.group(1))
        if path is None:
            unparsed.append({"line": raw[:400], "why": f"{call}: unknown escape in the path"})
            continue
        opened = call in _OPENS and value is not None and value >= 0
        target = _fd_path(fd_path) if opened else None
        if opened and fd_path and _unescape(fd_path) is None:
            unparsed.append({"line": raw[:400], "why": f"{call}: unknown escape in the fd path"})
        if os.path.isabs(path):
            resolved = os.path.normpath(path)
        elif base is not None:
            resolved = os.path.normpath(os.path.join(base, path))
        elif target:
            resolved = target  # the opened fd's own path, which is exact
        else:
            resolved = None
            entry = {"call": call, "line": raw[:400], "path": path, "pid": pid, "why": why}
            unresolved.append(entry)
            paths.add(path)
        reason = None
        if resolved is not None:
            paths.add(resolved)
            reason = denied(resolved)
            if reason:
                entry = {"call": call, "line": raw[:400], "path": resolved, "reason": reason}
                (violations if call in _READS else metadata).append(entry)
        if call == "chdir" and value == 0:
            fs["cwd"] = resolved
        elif opened:
            if target and target != resolved:
                paths.add(target)
                behind = None if reason else denied(target)
                if behind:
                    entry = {"call": call, "line": raw[:400], "path": target, "reason": behind}
                    violations.append(dict(entry, via=resolved or path))
            files[value] = target or resolved
            if files[value] is None:
                del files[value]
            if watching and (call == "creat" or _WRITES.search(text, quoted.end())):
                for name in {resolved, target} & watching.keys():
                    watching[name].add(pid)

    # An unprefixed process that strace later names with a pid is one process.
    root = claimed[0] if claimed and None in seen else None

    def named(pid):
        return root if pid is None and root is not None else pid

    processes = {}
    for pid in seen | set(parents) | {parent for parent, _, _ in parents.values()}:
        entry = processes.setdefault(named(pid), {"parent": None, "exited": False})
        if pid in parents:
            entry["parent"] = named(parents[pid][0])
        entry["exited"] = entry["exited"] or pid in exited
    done = sum(1 for event in events if event[4] is not None)
    if violations:
        status = "violations"
    else:
        status = "inconclusive" if unresolved or unparsed or not done else "clean"
    return {
        "lines": count,
        "events": done,
        "paths": len(paths),
        "violations": violations,
        "metadata": metadata,
        "unresolved": unresolved,
        "unparsed": unparsed,
        "processes": processes,
        "initial": claimed[0] if claimed else None,
        "watched": {
            path: sorted({named(pid) for pid in pids}, key=lambda pid: (pid is not None, pid or 0))
            for path, pids in watching.items()
            if pids
        },
        "status": status,
    }


def existing_children(directory, keep=()):
    """Entries of ``directory`` that exist at the call (earlier jobs, caches), except ``keep``.

    Called before a guard starts, so that the guard can deny what was there before the session.
    A job may read only what it writes itself.
    """
    directory = Path(directory)
    keep = {os.path.abspath(str(item)) for item in keep}
    if not directory.is_dir():
        return []
    return sorted(
        str(entry.resolve())
        for entry in directory.iterdir()
        if os.path.abspath(str(entry)) not in keep and str(entry.resolve()) not in keep
    )
