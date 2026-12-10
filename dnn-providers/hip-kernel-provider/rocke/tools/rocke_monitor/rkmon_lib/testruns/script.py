# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The one job-script writer, each component kind's activation piece, the time-out watch, and the job's record.

Every backend runs the script this module writes, as `bash job.sh WORK OUTPUT RECORD INPUTS PRIVATE`: WORK and OUTPUT
are the job's new work and output folders, RECORD the monitor's record of the job (beside OUTPUT, never in it), INPUTS
the folder of what the monitor hands the job (HANDED and the preflight's input), PRIVATE a folder of the job's own for
its TMPDIR and its light Python layer. First it starts itself again with ALLOWED_ENV's variables alone (`env -i`), so
nothing it runs sees another variable of the environment it was started in. In order, it then makes a private TMPDIR,
runs the activation pieces, the built-in preflight, on a backend with `allow_writable_parents` the ownership
re-check (each of these two in a process group of its own, stopped past PREFLIGHT_S), then the command from its cwd
under the time-out watch, moves the job's artifacts out of OUTPUT, runs the flaky rerun when the spec asks for one,
and writes the environment record. Whatever a
command, the preflight or the re-check leaves running in its process group is stopped when it ends. A step that stops
the job says why in RECORD, and the script ends with 0: RECORD, not its exit code, is what the monitor reads.

The flaky rerun runs while the work folder is there, unless the command timed out: the failing tests of the job's
output (cases.py `failing`, those that also fail on base left out) are rerun once, each by the job's `rerun_test` with
`{test}` its name, `{module}` its module and `{output}` its own folder, or else by the whole command again into a new
output folder, in WORK as the first run left it, all within one more job limit. Its record is RECORD's RERUN_FOLDER.

- GRACE_S: the wait between SIGQUIT and SIGKILL at a time-out (60). POLL_S: how often the watch looks (seconds).
  TAIL_LINES: the lines of the command's log kept at a time-out (200). PREFLIGHT_S: the time limit of the built-in
  preflight and of the re-check, each (60).
- ALLOWED_ENV: the variables the script keeps from the environment it is started in (the allow-list); a command, the
  preflight and the re-check get these, the activation pieces' variables and the plan's `env`, nothing else.
- CLEAN: the sixth argument the script gives itself when it starts again under the allow-list (`allow-listed`).
- RECORD_FILES: the files of RECORD, each -> what it holds: `phase` (the step the script reached), `activation.log`
  and `activation_failed`, `preflight.json` and `recheck.json` (the preflight's answers) with `preflight.log` and
  `recheck.log`, `cwd_missing`,
  `command.log` (the command's output), `rc` (its exit code), `timed_out` with `timeout_tail.log` and `diagnose.log`,
  `environment.json`, and RERUN_FOLDER (`attempt-2`), the flaky rerun's.
- ARTIFACTS: the folder beside OUTPUT the job's artifacts are moved into after the command (`artifacts`), each at
  its path in OUTPUT, so collecting OUTPUT never takes them.
- RERUN_PLACEHOLDERS: the placeholders only a rerun command has (`{test}`, `{module}`), each -> the script's variable.
- HANDED: the package files every backend hands the job in INPUTS, each name -> its path (`preflight.py`,
  `cases.py`).
- Piece(component, lines, names): one component's activation piece: shell lines, each one simple command, and the
  variables it sets for the command.
- `activation(component, path=None, tree=None) -> Piece`: COMPONENT's piece (envs' kinds): a `host` base adds nothing;
  a `tree` sets its `path_var` to PATH (its installed path when none is given); a `python` layer, PATH its prepared
  environment, makes the job's light layer in PRIVATE (a virtual environment that adds the prepared packages through
  a `.pth` file), installs each `develop` path of TREE with `pip install --no-deps --no-build-isolation -e`, and makes
  it the job's interpreter (`{python}`). ValueError for an `image` base, whose flags are its backend's, or a component
  that needs a path and has none.
- `word(text, shell=None) -> str`: one argument as shell text, the script's own placeholders (SHELL, by default
  plans.SHELL_PLACEHOLDERS) as its variables and everything else quoted, so a command is never read by a shell.
- `write(spec) -> str`: the script of SPEC: `run`, `runner` (its public name, for the record), `argv`, `cwd` and `env`
  (expanded but for the script's own placeholders), `pieces` ([Piece]), `limit_s`, `grace_s` (default GRACE_S),
  `recheck` (bool), `preflight_limit_s` (default PREFLIGHT_S), `artifacts` (paths in OUTPUT, as plans.inside makes
  them), `diagnose` (an argv run at a time-out, or None) and `rerun` (None, or the flaky rerun's {`results`: the job's `results`, `argv`: its `rerun_test` expanded but for
  RERUN_PLACEHOLDERS and the script's own placeholders, or None to rerun the whole command}).
- `read_record(folder) -> dict`: what RECORD says: `phase`, `rc` (int or None), `timed_out`, `last_lines` (the tail at
  a time-out), `last_test` (its last line that is not blank), `activation_failed`, `cwd_missing`, `preflight` and
  `recheck` (their answers, or None), `environment` ({} when none).
"""

from __future__ import annotations

import json
import os
import shlex
from typing import NamedTuple

from . import plans

GRACE_S = 60
PREFLIGHT_S = 60
CLEAN = "allow-listed"
POLL_S = 0.2
TAIL_LINES = 200
ALLOWED_ENV = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TZ",
    "USER",
    "LOGNAME",
    "TERM",
    "TMPDIR",
)
RECORD_FILES = {
    "phase": "the step the script reached",
    "activation.log": "what the activation pieces printed",
    "activation_failed": "the piece that failed",
    "preflight.json": "the built-in preflight's answer",
    "recheck.json": "the ownership re-check's answer",
    "preflight.log": "what the preflight printed",
    "recheck.log": "what the re-check printed",
    "cwd_missing": "the cwd that is not there",
    "command.log": "the command's output",
    "rc": "the command's exit code",
    "timed_out": "the watch stopped the command",
    "timeout_tail.log": "the command's last lines at the time-out",
    "diagnose.log": "the diagnose command's output at the time-out",
    "environment.json": "the environment record",
    "attempt-2": "the flaky rerun: `tests`, the tests it reran, one `<test><tab><module>` a line; per test k its "
    "output folder `<k>/`, `<k>.log` and `<k>.rc`; for a rerun of the whole command `output/`, `command.log` and `rc`",
}
RERUN_FOLDER = "attempt-2"
ARTIFACTS = "artifacts"
RERUN_PLACEHOLDERS = {"test": "TEST", "module": "MODULE"}
HANDED = {
    name: os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    for name in ("preflight.py", "cases.py")
}
LAYER = "testruns_layer.pth"
_PURELIB = "import sysconfig; print(sysconfig.get_path('purelib'))"
_RECORD_ENV = (
    "import json, platform, sys; "
    "json.dump({'os': platform.system().lower(), 'python': platform.python_version(), 'runner': sys.argv[1]}, "
    "open(sys.argv[2], 'w'))"
)


class Piece(NamedTuple):
    component: str
    lines: tuple
    names: tuple


def activation(
    component: dict, path: str | None = None, tree: str | None = None
) -> Piece:
    """COMPONENT's activation piece; see the module's docstring."""
    name, kind = str(component.get("name") or ""), component.get("kind")
    q = shlex.quote
    if kind == "host":
        return Piece(name, (), ())
    if kind == "tree":
        source = component.get("source") or {}
        where = path or (source.get("installed") if isinstance(source, dict) else None)
        var = component.get("path_var")
        if not var:
            return Piece(name, (), ())
        if not where:
            raise ValueError(f"{name}: a tree with path_var needs its path")
        return Piece(name, (f"export {var}={q(str(where))}",), (var,))
    if kind == "python":
        if not path:
            raise ValueError(f"{name}: a Python layer needs its prepared environment")
        base = q(os.path.join(str(path), "bin", "python3"))
        lines = [
            f'{base} -m venv --without-pip "$PRIVATE/venv"',
            f'SITE=$("$PRIVATE/venv/bin/python3" -c {q(_PURELIB)})',
            f'{base} -c {q(_PURELIB)} > "$SITE/{LAYER}"',
            'export VIRTUAL_ENV="$PRIVATE/venv" PATH="$PRIVATE/venv/bin:$PATH"',
            'PYTHON="$PRIVATE/venv/bin/python3"',
        ]
        for dev in component.get("develop") or []:
            if not tree:
                raise ValueError(f"{name}: a develop path needs the tested tree")
            lines.append(
                '"$PYTHON" -m pip install -q --no-deps --no-build-isolation -e '
                + q(os.path.join(str(tree), str(dev)))
            )
        return Piece(name, tuple(lines), ("VIRTUAL_ENV",))
    raise ValueError(f"{name}: no activation piece for a {kind} component here")


def word(text: str, shell: dict | None = None) -> str:
    """One argument as shell text."""
    text = str(text)
    shell = plans.SHELL_PLACEHOLDERS if shell is None else shell
    out, at = [], 0
    for m in plans.PLACEHOLDER.finditer(text):
        var = shell.get(m.group(1))
        if var is None or m.group(2) is not None:
            continue
        if m.start() > at:
            out.append(shlex.quote(text[at : m.start()]))
        out.append(f'"${var}"')
        at = m.end()
    if at < len(text) or not out:
        out.append(shlex.quote(text[at:]))
    return "".join(out)


def write(spec: dict) -> str:
    """The job script of SPEC."""
    q = shlex.quote
    limit = max(1, int(spec["limit_s"]))
    grace = max(0, int(spec.get("grace_s", GRACE_S)))
    preflight_limit = max(1, int(spec.get("preflight_limit_s", PREFLIGHT_S)))
    names = list(ALLOWED_ENV)
    for piece in spec.get("pieces") or []:
        names += [n for n in piece.names if n not in names]
    env_words = " ".join(
        f"{q(k + '=')}{word(v)}" for k, v in sorted((spec.get("env") or {}).items())
    )
    argv = " ".join(word(a) for a in spec["argv"])
    lines = [
        "#!/bin/bash",
        f"# The test runs job script of {spec['run']}.",
        "set -u",
        "# 0. the script starts again with the allow-list's variables alone",
        f'if [ "${{6-}}" != {CLEAN} ]; then',
        "  ENVV=()",
        f"  for v in {' '.join(ALLOWED_ENV)}; do [ -n \"${{!v+x}}\" ] && ENVV+=(\"$v=${{!v}}\"); done",
        f'  exec env -i "${{ENVV[@]}}" "$BASH" "$0" "${{@:1:5}}" {CLEAN}',
        "fi",
        "WORK=$1 OUTPUT=$2 RECORD=$3 INPUTS=$4 PRIVATE=$5",
        'mkdir -p -- "$WORK" "$OUTPUT" "$RECORD" "$PRIVATE/tmp" || exit 3',
        'phase() { printf \'%s\\n\' "$1" > "$RECORD/phase"; }',
        'stop() { printf \'%s\\n\' "$2" > "$RECORD/$1"; exit 0; }',
        "# mkenv: ENVV, what a watched command gets: the allow-list, the pieces' variables and the plan's env.",
        "mkenv() {",
        "  ENVV=()",
        f"  for v in {' '.join(names)}; do [ -n \"${{!v+x}}\" ] && ENVV+=(\"$v=${{!v}}\"); done",
    ]
    if env_words:
        lines.append(f"  ENVV+=({env_words})")
    lines += [
        "}",
        "# watched LOG MARK LIMIT ARGV...: ARGV in a process group of its own, stopped past LIMIT seconds;",
        "# with a MARK, a stop is the job's time-out, its last lines kept.",
        "watched() {",
        "  local log=$1 mark=$2 left=$3",
        "  shift 3",
        '  setsid env -i "${ENVV[@]}" "$@" > "$log" 2>&1 < /dev/null &',
        "  local cpid=$! start=$SECONDS",
        '  while kill -0 "$cpid" 2>/dev/null; do',
        '    if [ $((SECONDS - start)) -ge "$left" ]; then',
        '      if [ -n "$mark" ]; then',
        "        phase watch",
        f'        tail -n {TAIL_LINES} "$log" > "$RECORD/timeout_tail.log"',
    ]
    if spec.get("diagnose"):
        diag = " ".join(word(a) for a in spec["diagnose"])
        lines.append(f'        {diag} > "$RECORD/diagnose.log" 2>&1 < /dev/null')
    lines += [
        "      fi",
        '      kill -QUIT -- "-$cpid" 2>/dev/null',
        "      local g=$SECONDS",
        f'      while kill -0 "$cpid" 2>/dev/null && [ $((SECONDS - g)) -lt {grace} ]; do sleep {POLL_S}; done',
        '      kill -KILL -- "-$cpid" 2>/dev/null',
        '      [ -n "$mark" ] && printf \'timed out\\n\' > "$mark"',
        "      break",
        "    fi",
        f"    sleep {POLL_S}",
        "  done",
        '  wait "$cpid"',
        "  local rc=$?",
        '  kill -KILL -- "-$cpid" 2>/dev/null',
        '  return "$rc"',
        "}",
        "# 1. a private TMPDIR",
        'export TMPDIR="$PRIVATE/tmp"',
        "PYTHON=$(command -v python3 || echo python3)",
        "# 2. the activation pieces",
        "phase activation",
        'exec 3>&1 4>&2 >"$RECORD/activation.log" 2>&1',
    ]
    for piece in spec.get("pieces") or []:
        for line in piece.lines:
            lines.append(f"{line} || stop activation_failed {q(piece.component)}")
    lines += [
        "exec 1>&3 2>&4 3>&- 4>&-",
        "# 3. the preflight",
        "phase preflight",
        "mkenv",
        f'watched "$RECORD/preflight.log" "" {preflight_limit} "$PYTHON" "$INPUTS/preflight.py" check '
        '--input "$INPUTS/check_input.json" --out "$RECORD/preflight.json" --work "$WORK" --output "$OUTPUT" '
        "|| exit 0",
    ]
    if spec.get("recheck"):
        lines += [
            "# 4. the ownership re-check",
            "phase recheck",
            f'watched "$RECORD/recheck.log" "" {preflight_limit} "$PYTHON" "$INPUTS/preflight.py" recheck '
            '--input "$INPUTS/check_input.json" --out "$RECORD/recheck.json" || exit 0',
        ]
    lines += [
        "# 5. the command, from its cwd, under the time-out watch",
        "phase command",
        f"cd -- {word(spec['cwd'])} 2>/dev/null || stop cwd_missing {q(str(spec['cwd']))}",
        "mkenv",
        f'watched "$RECORD/command.log" "$RECORD/timed_out" {limit} {argv}',
        'printf \'%s\\n\' "$?" > "$RECORD/rc"',
    ]
    artifacts = spec.get("artifacts") or []
    if artifacts:
        lines += [
            f"# the artifacts, moved out of OUTPUT into the folder {ARTIFACTS} beside it",
            f'KEPT="$(dirname -- "$OUTPUT")/{ARTIFACTS}"',
        ]
        for path in artifacts:
            parent = os.path.dirname(path)
            lines.append(
                f'if [ -e "$OUTPUT"/{q(path)} ] || [ -L "$OUTPUT"/{q(path)} ]; then '
                f'mkdir -p -- "$KEPT"/{q(parent or ".")} && mv -- "$OUTPUT"/{q(path)} "$KEPT"/{q(path)}; fi'
            )
    rerun = spec.get("rerun")
    if rerun:
        lines += [
            "# 6. the flaky rerun of the failing tests, while the work folder is there",
            'if [ ! -e "$RECORD/timed_out" ]; then',
            "  phase rerun",
            f'  A="$RECORD/{RERUN_FOLDER}"',
            '  mkdir -p -- "$A"',
            f'  "$PYTHON" "$INPUTS/cases.py" failing --output "$OUTPUT" --results {q(str(rerun["results"]))} '
            '--out "$A/tests" > "$A/cases.log" 2>&1',
            f"  DEADLINE=$((SECONDS + {limit}))",
            '  if [ -s "$A/tests" ]; then',
        ]
        if rerun.get("argv"):
            shell = {**plans.SHELL_PLACEHOLDERS, **RERUN_PLACEHOLDERS}
            one = " ".join(word(a, shell) for a in rerun["argv"])
            lines += [
                "    K=0",
                "    while IFS=$'\\t' read -r TEST MODULE; do",
                "      K=$((K + 1))",
                "      LEFT=$((DEADLINE - SECONDS))",
                '      [ "$LEFT" -ge 1 ] || break',
                '      OUTPUT="$A/$K"',
                '      mkdir -p -- "$OUTPUT"',
                "      mkenv",
                f'      watched "$A/$K.log" "" "$LEFT" {one}',
                '      printf \'%s\\n\' "$?" > "$A/$K.rc"',
                '    done < "$A/tests"',
            ]
        else:
            lines += [
                '    OUTPUT="$A/output"',
                '    mkdir -p -- "$OUTPUT"',
                "    mkenv",
                f'    watched "$A/command.log" "" {limit} {argv}',
                '    printf \'%s\\n\' "$?" > "$A/rc"',
            ]
        lines += ["  fi", "fi"]
    lines += [
        "# 7. the environment record",
        "phase record",
        f'"$PYTHON" -c {q(_RECORD_ENV)} {q(str(spec.get("runner") or ""))} "$RECORD/environment.json" || true',
        "phase done",
        "exit 0",
    ]
    return "\n".join(lines) + "\n"


def _text(folder: str, name: str) -> str | None:
    try:
        with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _json(folder: str, name: str):
    text = _text(folder, name)
    if text is None:
        return None
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def read_record(folder) -> dict:
    """What the job's record folder says."""
    folder = str(folder)
    rc_text = (_text(folder, "rc") or "").strip()
    tail = (_text(folder, "timeout_tail.log") or "").splitlines()
    lines = [ln for ln in tail if ln.strip()]
    return {
        "phase": (_text(folder, "phase") or "").strip(),
        "rc": int(rc_text) if rc_text.lstrip("-").isdigit() else None,
        "timed_out": _text(folder, "timed_out") is not None,
        "last_lines": tail,
        "last_test": lines[-1].strip()[:120] if lines else "",
        "activation_failed": (_text(folder, "activation_failed") or "").strip(),
        "cwd_missing": (_text(folder, "cwd_missing") or "").strip(),
        "preflight": _json(folder, "preflight.json"),
        "recheck": _json(folder, "recheck.json"),
        "environment": _json(folder, "environment.json") or {},
    }
