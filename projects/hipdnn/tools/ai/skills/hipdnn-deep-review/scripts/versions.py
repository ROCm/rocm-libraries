#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Package and plugin-API version check for hipdnn-deep-review (RFC 0005).

  versions.py fetch --evidence DIR --round N
  versions.py check (--evidence DIR --round N
                     | --clone DIR --base REF --head REF (--tip REF | --range))
              [--release REF | --no-release] [--target NAME] [--stacked]
              [--conflicts PATH[,PATH...]]

`fetch` reads KEY, TARGET and CLONE from the round's PIN.md, fetches the live target tip and
the newest release ref, and writes r<N>/versions.txt (`Version tip:`, `Release ref:`,
`Target:`). It removes any existing versions.txt first and writes the file only when every
fetch succeeded.

`check` compares each component's version at the base, the target tip, the head and the
release ref with the change between base and head, and prints one record per line:

  Version tip: <sha> | N/A (range review)
  Release ref: <ref> <sha> | none
  Target: <name> (develop|release|stacked)
  Note: stacked on <name>; collisions on develop are out of reach
  COMPONENT <name> base=<v> tip=<v> head=<v> release=<v> class=<class> surface=<n> src=<n>
  SIGNAL <name> <id> <tier> source-claim
  PROOF <name> <id> <kind> <payload>
  HANDOFF DRIFT <name> version.json base=<v> tip=<v> head=<v>
  JUDGE <name> <id> <path>: <before> -> <after>
  HUMAN <provider> base=<v> tip=<v> head=<v> release=<v> changed=<n>
  UNKNOWN <dir> version=<v|absent>

Round mode (--evidence/--round) reads PIN.md, drift.txt and versions.txt of the round;
explicit --clone/--base/--head/--tip/--release/--target override the round's values (replay).
Replay mode without a round takes --target develop by default.

Exit codes: 0 whenever a report is produced (signals are data, not failures). 1, with a
one-line `versions: <reason>`, for a missing or invalid input (a flag replay mode needs, --evidence
without --round, a missing or incomplete versions.txt or PIN.md), an unreadable ref or a failed
fetch. 2 for an argparse usage error (an unknown flag, a missing subcommand argument, --release
with --no-release, --tip with --range).

`check` and `fetch` write UTF-8 to stdout whatever the console code page.
"""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reviewlib as rl  # noqa: E402

HIPDNN = "projects/hipdnn"
API_HEADERS = f"{HIPDNN}/plugin_sdk/include/hipdnn_plugin_sdk"

# Component -> root, version source and public-surface globs (relative to the root). Printed
# in this order. engine_api and heuristic_api take their numbers from the macros of the named
# header and have no surface of their own.
COMPONENTS = {
    "backend": {
        "root": f"{HIPDNN}/backend",
        "version": f"{HIPDNN}/backend/version.json",
        "surface": ("include/*.h", "cmake/*Config.cmake.in"),
        "exclude": (),
    },
    "frontend": {
        "root": f"{HIPDNN}/frontend",
        "version": f"{HIPDNN}/frontend/version.json",
        "surface": ("include/**/*.h", "include/**/*.hpp", "cmake/*Config.cmake.in"),
        "exclude": (),
    },
    "data_sdk": {
        "root": f"{HIPDNN}/data_sdk",
        "version": f"{HIPDNN}/data_sdk/version.json",
        "surface": (
            "include/**/*.h",
            "include/**/*.hpp",
            "include/**/*.h.in",
            "cmake/*Config.cmake.in",
        ),
        "exclude": (),
    },
    "flatbuffers_sdk": {
        "root": f"{HIPDNN}/flatbuffers_sdk",
        "version": f"{HIPDNN}/flatbuffers_sdk/version.json",
        "surface": (
            "schemas/*.fbs",
            "include/**/*.h",
            "include/**/*.hpp",
            "cmake/*Config.cmake.in",
            "cmake/hipdnn_flatbuffers_version_check.cmake",
            "op_schema_registry.json",
        ),
        # op_schema_registry.json installs to share/hipdnn_flatbuffers_sdk for build-time tools
        # (flatbuffers_sdk/CMakeLists.txt, kernel-ingestor builds).
        # flatc writes <name>_generated.h from schemas/<name>.fbs, so the .fbs is the surface and
        # the header is regenerated noise. cachekey_generated.h and node_operands_generated.h
        # come from Python generators, have no .fbs and install: `keep` returns them to the
        # surface. Both are committed and rewritten from the .fbs files, so a schema change
        # edits their existing bodies: mixed_pass leaves `keep` files out of mixed-fix-add.
        "exclude": ("include/**/data_objects/*_generated.h",),
        "keep": (
            "include/**/data_objects/cachekey_generated.h",
            "include/**/data_objects/node_operands_generated.h",
        ),
    },
    "plugin_sdk": {
        "root": f"{HIPDNN}/plugin_sdk",
        "version": f"{HIPDNN}/plugin_sdk/version.json",
        "surface": (
            "include/**/*.h",
            "include/**/*.hpp",
            "include/**/*.inl",
            "data/*.json",
            "schemas/universal_engine_descriptor.schema.json",
            "cmake/GpuGenericTargetsTable.hpp.in",
            "cmake/*Config.cmake.in",
        ),
        # The UED schema is named, not globbed: schemas/uhd.schema.json sits beside it and is
        # not installed (plugin_sdk/CMakeLists.txt installs only the UED schema).
        "exclude": (),
    },
    "test_sdk": {
        "root": f"{HIPDNN}/test_sdk",
        "version": f"{HIPDNN}/test_sdk/version.json",
        "surface": ("include/**/*.h", "include/**/*.hpp", "cmake/*Config.cmake.in"),
        "exclude": (),
    },
    "engine_api": {
        "root": f"{HIPDNN}/plugin_sdk",
        "version": f"{API_HEADERS}/engine_api_version.h",
        "surface": (),
        "exclude": (),
    },
    "heuristic_api": {
        "root": f"{HIPDNN}/plugin_sdk",
        "version": f"{API_HEADERS}/heuristic_api_version.h",
        "surface": (),
        "exclude": (),
    },
}
PACKAGES = tuple(c for c in COMPONENTS if COMPONENTS[c]["surface"])
APIS = tuple(c for c in COMPONENTS if not COMPONENTS[c]["surface"])

# Providers print a HUMAN row only when the change touches their files or moves their
# version.json (head != base); a tip-only bump prints nothing. No tier is computed for them.
PROVIDERS = {
    "hip_kernel_provider": "dnn-providers/hip-kernel-provider",
    "hipblaslt_provider": "dnn-providers/hipblaslt-provider",
    "miopen_provider": "dnn-providers/miopen-provider",
}

# The extern "C" declarations of these headers are the plugin-API signature.
PLUGIN_API_HEADERS = (
    f"{API_HEADERS}/EnginePluginApi.h",
    f"{API_HEADERS}/HeuristicsPluginApi.h",
    f"{API_HEADERS}/PluginApi.h",
)
FLOOR_CONSTANTS = f"{API_HEADERS}/PluginVersionConstants.hpp"
ENGINE_LOADER = f"{HIPDNN}/backend/src/plugin/EnginePlugin.cpp"
HEURISTIC_LOADER = f"{HIPDNN}/backend/src/plugin/HeuristicPlugin.cpp"
PLUGIN_BASE_LOADER = f"{HIPDNN}/backend/src/plugin/PluginCore.cpp"
# API row -> (its own plugin-API header, the backend sources that resolve its entry points, in
# merge order: a later source wins on a conflict). EnginePlugin is built on PluginBase, whose
# resolveSymbols() in PluginCore.cpp resolves the shared PluginApi.h entry points, so engine_api
# reads PluginCore.cpp before EnginePlugin.cpp. HeuristicPlugin resolves every entry point,
# PluginApi.h ones included, in its own resolveSymbols(), so heuristic_api reads only
# HeuristicPlugin.cpp. A declaration that none of a row's sources resolves is unresolved for it.
API_SOURCES = {
    "engine_api": (PLUGIN_API_HEADERS[0], (PLUGIN_BASE_LOADER, ENGINE_LOADER)),
    "heuristic_api": (PLUGIN_API_HEADERS[1], (HEURISTIC_LOADER,)),
}

# Signal id -> (tier, keyword of the policy.md row that states the rule).
SIGNALS = {
    "break-no-major": ("BLOCKING", "Break of API"),
    "version-decrease": ("BLOCKING", "below $BASE"),
    "required-entry-point-no-major": ("BLOCKING", "Required plugin entry point"),
    "api-version-collision": ("BLOCKING", "bumped above $BASE but not above"),
    "release-target-not-above-tip": ("BLOCKING", "release branch"),
    "not-above-tip": ("IMPORTANT", "not above the target tip"),
    "dependent-not-bumped": ("IMPORTANT", "Dependent of a bumped"),
    "addition-patch-only": ("IMPORTANT", "bumped only at patch"),
    "optional-entry-point-no-minor": ("IMPORTANT", "Optional plugin entry point"),
    "plugin-sdk-bump-filter-tests": ("IMPORTANT", "plugin-filter tests"),
    "missing-introduced-in": ("SUGGESTION", "New public declaration"),
    "behavior-no-patch": ("SUGGESTION", "Behavior-only change"),
}

# Records the lane judges; they carry no tier.
JUDGE_IDS = (
    "cxx-signature-changed",
    "default-argument-changed",
    "enum-insert-or-implicit-change",
    "schema-struct-changed",
    "schema-field-reordered-or-retyped",
    "macro-or-constant-changed",
    "mixed-fix-add",
    "config-changed",
    "entry-point-unresolved",
    "no-release-ref",
    "heuristic-version-literal-mismatch",
    "introduced-in-version-mismatch",
)

VERSIONS_FILE = "versions.txt"
RANGE_TIP = "N/A (range review)"
NO_RELEASE = "none"
ABSENT = "absent"
NA = "n/a"
PAYLOAD_CUT = 120

DOC_SUFFIXES = (".md", ".rst", ".txt")
TEST_DIRS = {"tests", "test"}
PROVIDER_TEST_DIRS = TEST_DIRS | {"integration_tests"}
HEADER_SUFFIXES = (".h", ".hpp", ".inl", ".h.in", ".hpp.in")


def die(msg):
    sys.exit(f"versions: {msg}")


# ---------------------------------------------------------------------------------------------
# git access
# ---------------------------------------------------------------------------------------------


def _git_bytes(clone, *args, stdin=None):
    """Run `git -C clone args` with bytes on stdin and stdout; returns (rc, stdout, stderr)."""
    cmd = ["git", "-c", "core.quotepath=off", "-C", str(clone), *args]
    r = subprocess.run(cmd, input=stdin, capture_output=True)
    return r.returncode, r.stdout, r.stderr.decode("utf-8", errors="replace")


def git_text(clone, *args, stdin=None):
    rc, out, err = rl.git(clone, *args, stdin=stdin)
    if rc:
        lines = err.strip().splitlines()
        raise rl.Fail(f"git {args[0]} failed: {lines[-1] if lines else f'exit {rc}'}")
    return out


def resolve_commits(clone, revs):
    """Full sha of each revision (one `cat-file --batch-check` call); a missing one fails."""
    revs = list(dict.fromkeys(revs))
    out = git_text(
        clone,
        "cat-file",
        "--batch-check",
        stdin="".join(f"{r}^{{commit}}\n" for r in revs),
    )
    shas = {}
    for rev, line in zip(revs, out.splitlines()):
        parts = line.split()
        if len(parts) != 3 or parts[1] != "commit":
            raise rl.Fail(f"unknown revision {rev}")
        shas[rev] = parts[0]
    if len(shas) != len(revs):
        raise rl.Fail("git cat-file --batch-check returned too few lines")
    return shas


def _prefetch(clone, oids):
    """Fetch the blobs a partial clone lacks in one request; without it every missing blob
    is fetched by its own lazy round trip during `cat-file --batch`."""
    rc, out, _ = rl.git(
        clone,
        "--no-lazy-fetch",
        "cat-file",
        "--batch-check",
        stdin="".join(f"{o}\n" for o in oids),
    )
    if rc:
        return  # a git without --no-lazy-fetch: cat-file fetches lazily instead
    missing = [ln.split()[0] for ln in out.splitlines() if ln.endswith(" missing")]
    if missing:
        rl.git(
            clone,
            "-c",
            "fetch.negotiationAlgorithm=noop",
            "fetch",
            "--no-tags",
            "--no-write-fetch-head",
            "--recurse-submodules=no",
            "--filter=blob:none",
            "--stdin",
            "origin",
            stdin="".join(f"{o}\n" for o in missing),
        )


def read_blobs(clone, oids):
    """Text of each blob id, read with one `cat-file --batch` (after one prefetch of the
    blobs a partial clone lacks). The output is sliced as bytes: sizes are byte counts.
    """
    oids = list(dict.fromkeys(oids))
    if not oids:
        return {}
    _prefetch(clone, oids)
    rc, out, err = _git_bytes(
        clone, "cat-file", "--batch", stdin="".join(f"{o}\n" for o in oids).encode()
    )
    if rc:
        raise rl.Fail(f"git cat-file --batch failed: {err.strip()}")
    blobs, pos = {}, 0
    for oid in oids:
        end = out.index(b"\n", pos)
        parts = out[pos:end].decode("utf-8", errors="replace").split()
        pos = end + 1
        if len(parts) == 3 and parts[1] == "blob" and parts[2].isdigit():
            size = int(parts[2])
            blobs[oid] = out[pos : pos + size].decode("utf-8", errors="replace")
            pos += size + 1
        else:
            blobs[oid] = None
    return blobs


# ---------------------------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------------------------


def vkey(v):
    return tuple(int(p) for p in re.findall(r"\d+", v)[:3])


def json_version(text):
    if text is None:
        return ABSENT
    try:
        data = json.loads(text)
    except ValueError:
        return ABSENT
    values = (
        [v for v in data.values() if isinstance(v, str)]
        if isinstance(data, dict)
        else []
    )
    return values[0] if values and re.fullmatch(r"\d+\.\d+\.\d+", values[0]) else ABSENT


def macro_version(text):
    if text is None:
        return ABSENT
    parts = []
    for part in ("MAJOR", "MINOR", "PATCH"):
        m = re.search(rf"#\s*define\s+\w+_VERSION_{part}\s+(\d+)", text)
        if not m:
            return ABSENT
        parts.append(m.group(1))
    return ".".join(parts)


def present(v):
    return v not in (ABSENT, NA, None)


def gt(a, b):
    """a > b, where an absent b (a new component) is below every number."""
    if not present(a):
        return False
    return not present(b) or vkey(a) > vkey(b)


def le(a, b):
    return present(a) and present(b) and vkey(a) <= vkey(b)


# ---------------------------------------------------------------------------------------------
# File classes
# ---------------------------------------------------------------------------------------------


def _glob_re(pattern):
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:[^/]+/)*", i + 3
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


GLOBS = {
    c: (
        [_glob_re(p) for p in spec["surface"]],
        [_glob_re(p) for p in spec["exclude"]],
        [_glob_re(p) for p in spec.get("keep", ())],
    )
    for c, spec in COMPONENTS.items()
}


def owner(path):
    """(component or provider, path relative to its root) or (None, None)."""
    for comp in PACKAGES:
        root = COMPONENTS[comp]["root"] + "/"
        if path.startswith(root):
            return comp, path[len(root) :]
    for prov, root in PROVIDERS.items():
        if path.startswith(root + "/"):
            return prov, path[len(root) + 1 :]
    return None, None


def is_doc(parts):
    return parts[-1].endswith(DOC_SUFFIXES) or "docs" in parts[:-1]


def file_class(comp, rel):
    """version | none | surface | patch for a file of a package."""
    parts = rel.split("/")
    name = parts[-1]
    if rel == "version.json":
        return "version"
    if TEST_DIRS & set(parts[:-1]):
        return "none"
    if name != "CMakeLists.txt" and is_doc(parts):
        return "none"
    surface, exclude, keep = GLOBS[comp]
    if any(g.match(rel) for g in surface):
        if any(g.match(rel) for g in exclude) and not any(g.match(rel) for g in keep):
            return "none"
        return "patch" if "detail" in parts[:-1] else "surface"
    if (
        name == "CMakeLists.txt"
        or name == "CMakePresets.json"
        or name.endswith((".cmake", ".h.in", ".rc.in"))
        or parts[0] == "cmake"
    ):
        return "none"
    return "patch"


def public_header(comp, rel):
    return file_class(comp, rel) == "surface" and rel.endswith(HEADER_SUFFIXES)


def provider_counts(rel):
    parts = rel.split("/")
    return (
        rel != "version.json"
        and not is_doc(parts)
        and not (PROVIDER_TEST_DIRS & set(parts[:-1]))
    )


# ---------------------------------------------------------------------------------------------
# C and C++ extraction
# ---------------------------------------------------------------------------------------------


def _is_quote(text, i):
    """True when text[i] opens a string or character literal; a `'` inside a number literal
    is a digit separator (1'000, 0x1'ff)."""
    c = text[i]
    if c == '"':
        return True
    if c != "'":
        return False
    j = i
    while j and (text[j - 1].isalnum() or text[j - 1] in "_.'"):
        j -= 1
    return not (j < i and text[j].isdigit())


def _skip_quoted(code, i):
    quote, i = code[i], i + 1
    while i < len(code) and code[i] != quote:
        if code[i] == "\\":
            i += 1
        elif code[i] == "\n":
            break
        i += 1
    return i + 1


def strip_comments(text):
    """Text with comments blanked (newlines kept); string and character literals kept."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            i = j
        elif c == "/" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif _is_quote(text, i):
            j = _skip_quoted(text, i)
            out.append(text[i:j])
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def collapse(text):
    return re.sub(r"\s+", " ", text).strip()


def compact(text):
    """Whitespace removed where C++ does not need it."""
    text = collapse(text)
    text = re.sub(r"\s*([*&,<>()\[\]:=])\s*", r"\1", text)
    return text


def cut_pair(before, after):
    """Both sides of a `<before> -> <after>` payload, each cut at PAYLOAD_CUT characters.
    When the cut sides read the same although the texts differ, both windows start shortly
    before the first difference."""
    before, after = collapse(before), collapse(after)
    cb, ca = cut(before), cut(after)
    if cb != ca or before == after:
        return f"{cb} -> {ca}"
    k = len(os.path.commonprefix([before, after]))
    start = max(0, k - 20)

    def window(text):
        end = start + PAYLOAD_CUT
        return "..." + text[start:end] + ("..." if len(text) > end else "")

    return f"{window(before)} -> {window(after)}"


def cut(text):
    text = collapse(text)
    return text if len(text) <= PAYLOAD_CUT else text[:PAYLOAD_CUT] + "..."


def preprocess(code):
    """(code without preprocessor lines, macros name -> value, include targets). A macro
    defined more than once, as the alternatives of a conditional, takes every definition in
    order as its value, `<empty>` for an empty one, joined by ` | `."""
    code = re.sub(r"\\\r?\n", " ", code)
    defs, includes, lines = {}, [], []
    for line in code.split("\n"):
        s = line.strip()
        if s.startswith("#"):
            m = re.match(r"#\s*include\s*[<\"]([^>\"]+)[>\"]", s)
            if m:
                includes.append(m.group(1))
            m = re.match(r"#\s*define\s+([A-Za-z_]\w*)(\([^)]*\))?\s*(.*)$", s)
            if m:
                defs.setdefault(m.group(1), []).append(
                    collapse((m.group(2) or "") + " " + m.group(3))
                )
            lines.append("")
        else:
            lines.append(line)
    macros = {}
    for name, values in defs.items():
        if any(values):
            macros[name] = " | ".join(v or "<empty>" for v in values)
    return "\n".join(lines), macros, includes


def _match(code, i, open_, close):
    """Index after the bracket that closes the one at code[i]."""
    depth, n = 0, len(code)
    while i < n:
        c = code[i]
        if c in "\"'" and _is_quote(code, i):
            i = _skip_quoted(code, i)
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _top_level(text, chars):
    """Indices of `chars` outside (), [], {} and <> nesting."""
    out, depth, i = [], 0, 0
    while i < len(text):
        c = text[i]
        if c in "\"'" and _is_quote(text, i):
            i = _skip_quoted(text, i)
            continue
        if depth == 0 and c in chars:
            out.append(i)
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "<" and not text.startswith("<<", i) and not text.startswith("<=", i):
            depth += 1
        elif c == ">" and depth > 0 and not text.startswith(">=", i):
            depth -= 1
        i += 1
    return out


def _assigns(text):
    """True when `text` holds a top-level `=` that is an assignment, not an operator name or
    a comparison."""
    text = re.sub(r"operator\s*(\(\)|[^\w\s(]+)", "operator", text)
    for k in _top_level(text, "="):
        if text[k + 1 : k + 2] != "=" and text[k - 1 : k] not in ("=", "<", ">", "!"):
            return True
    return False


def split_top(text, sep=","):
    idx = _top_level(text, sep)
    parts, prev = [], 0
    for i in idx:
        parts.append(text[prev:i])
        prev = i + 1
    parts.append(text[prev:])
    return parts


ATTR_RE = re.compile(r"\[\[.*?\]\]", re.S)
MACRO_CALL_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\s*\([^()]*\)")
MACRO_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9_]*_[A-Z0-9_]+\b")
LABEL_RE = re.compile(r"^\s*(public|private|protected)\s*:(?!:)")
NON_NAMES = {
    "decltype",
    "alignas",
    "sizeof",
    "noexcept",
    "__attribute__",
    "alignof",
    "requires",
}
BUILTIN_TYPES = {
    "int", "char", "short", "long", "unsigned", "signed", "float", "double", "bool", "void",
    "auto", "const", "volatile", "size_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "wchar_t",
}  # fmt: skip
COUNTED_SPECIFIERS = ("static", "virtual", "explicit", "constexpr", "consteval")
# Words that never form a parameter type on their own: `struct Foo` is an unnamed parameter.
TYPE_PREFIX_WORDS = {
    "const",
    "volatile",
    "struct",
    "union",
    "enum",
    "class",
    "typename",
}
# The declarator of a function pointer, member-function pointer or array reference,
# `(*name)`, `(Cls::*name)`, `(&name)`, followed by its parameter list or array bound.
FNPTR_RE = re.compile(
    r"\(\s*((?:[A-Za-z_][\w:]*::\s*)?[*&^]+(?:\s*\b(?:const|volatile)\b)*)\s*"
    r"([A-Za-z_]\w*)?\s*\)\s*(?=[(\[])"
)
# A using-declaration `using [typename] A::B::name`: group 1 the qualifier, group 2 the name.
USING_DECL_RE = re.compile(
    r"using\s+(?:typename\s+)?((?:::\s*)?(?:[A-Za-z_]\w*\s*(?:<.*?>)?\s*::\s*)+)"
    r"(operator\b.*|~?[A-Za-z_]\w*)"
)


def _strip_template(text):
    text = text.lstrip()
    if text.startswith("template"):
        m = re.match(r"template\s*<", text)
        if m:
            j = m.end() - 1
            depth = 0
            for k in range(j, len(text)):
                if text[k] == "<":
                    depth += 1
                elif text[k] == ">":
                    depth -= 1
                    if depth == 0:
                        return collapse(text[: k + 1]), text[k + 1 :]
    return "", text


def _attributes(text):
    attrs = ATTR_RE.findall(text)
    deprecated = " ".join(compact(a) for a in attrs if "deprecated" in a)
    text = ATTR_RE.sub(" ", text)
    text = re.sub(r"\b(?:alignas|__attribute__)\s*\(", " (", text)
    return text, deprecated


# A template-argument list `<...>` with balanced nested lists (four levels) and no
# parentheses: it cannot run across the `&` or `,` of a return type that is itself a
# template-id.
_TARG_BODY = "[^()<>]*"
for _level in range(3):
    _TARG_BODY = f"[^()<>]*(?:<{_TARG_BODY}>[^()<>]*)*"
_TARGS = f"<{_TARG_BODY}>"


def template_shape(tmpl):
    """The kinds of a template parameter list, without parameter names and defaults:
    `template <typename T, int N = 3>` is `template<typename,int>`; empty for no list.
    """
    if not tmpl:
        return ""
    inner = tmpl[tmpl.index("<") + 1 : tmpl.rindex(">")]
    kinds = []
    for p in split_top(inner):
        eq = _top_level(p, "=")
        p = collapse(p[: eq[0]] if eq else p)
        if not p:
            continue
        if re.fullmatch(r"(?:typename|class)\b\s*(?:\.\.\.)?\s*(?:[A-Za-z_]\w*)?", p):
            kinds.append("typename..." if "..." in p else "typename")
        elif p.startswith("template"):
            kinds.append(compact(re.sub(r"\s*\b[A-Za-z_]\w*\s*$", "", p)))
        else:
            p = re.sub(r"\.\.\.\s*[A-Za-z_]\w*$", "...", p)
            kinds.append(param_types(p)[0][0])
    return "template<" + ",".join(kinds) + ">"


def _strip_angles(text):
    """`text` without the contents of its balanced `<...>` groups, `->` not a bracket."""
    out, depth = [], 0
    for k, c in enumerate(text):
        if c == "<":
            depth += 1
        elif c == ">" and depth and text[k - 1 : k] != "-":
            depth -= 1
        elif not depth:
            out.append(c)
    return "".join(out)


def fnptr_declarator(text):
    """(name or None, type) of a function-pointer declaration `R (*name)(params)`: the type
    drops the name and the parameter names of its parameter list. None for other text.
    """
    m = FNPTR_RE.search(text)
    if not m:
        return None
    rest = text[m.end() :]
    if rest.startswith("("):
        close = _match(rest, 0, "(", ")")
        inner = param_types(rest[1 : close - 1])[0]
        rest = "(" + ",".join(inner) + ")" + rest[close:]
    return m.group(2), compact(text[: m.start()] + "(" + m.group(1) + ")" + rest)


def param_types(params):
    """The parameter-type list of a parameter clause: names and default values dropped."""
    params = params.strip()
    if params in ("", "void"):
        return (), ()
    types, defaults = [], []
    for p in split_top(params):
        p, _ = _attributes(p)
        eq = _top_level(p, "=")
        default = ""
        if eq:
            default = compact(p[eq[0] + 1 :])
            p = p[: eq[0]]
        p = collapse(p)
        fp = fnptr_declarator(p)
        if fp:
            types.append(fp[1])
            defaults.append(default)
            continue
        m = re.match(r"^(.*?[\w>*&\])])\s*\b([A-Za-z_]\w*)\s*((?:\[[^\]]*\])*)$", p)
        if (
            m
            and m.group(2) not in BUILTIN_TYPES
            and not set(m.group(1).split()) <= TYPE_PREFIX_WORDS
        ):
            p = m.group(1) + (m.group(3) or "")
        types.append(compact(p))
        defaults.append(default)
    return tuple(types), tuple(defaults)


class Decl:
    """One declaration: `ident` is its overload key, `key` the counted declaration elements,
    `body` its body or initializer, `scope` public, skipped (private/protected) or detail.
    """

    __slots__ = (
        "kind", "qname", "name", "ident", "key", "defaults", "body", "display", "path",
        "scope", "const", "enum", "pos",
    )  # fmt: skip

    def __init__(self, **kw):
        for slot in self.__slots__:
            setattr(self, slot, kw.get(slot))


class _Scope:
    """`hidden`: the scope is a type declared in a private or protected region, so none of
    its members is public whatever their own access."""

    def __init__(self, kind, q, ns, detail, access, cname="", hidden=False):
        self.kind, self.q, self.ns, self.detail = kind, q, ns, detail
        self.access, self.cname, self.hidden = access, cname, hidden

    def flag(self):
        if self.detail:
            return "detail"
        if self.hidden or (self.kind == "class" and self.access != "public"):
            return "skipped"
        return "public"


class CxxParser:
    """A brace-and-statement scope tracker over comment-free, preprocessor-free text. It
    reads namespace-scope declarations, class members with their access, friend functions,
    enums and aliases; function bodies are kept as text and never parsed."""

    def __init__(self, path, cset):
        self.path, self.cset = path, cset
        self.decls = []
        self._shaped = []  # (function decl, defined out of class) pairs

    # -- recording --

    def add(self, scope_flag, kind, qparts, name, ident, key, body, display, **kw):
        qname = "::".join(p for p in qparts + [name] if p)
        if kw.get("bare"):
            ident = (name,)
        else:
            ident = (qname,) + tuple(ident)
        self.decls.append(
            Decl(
                kind=kind,
                qname=qname,
                name=name,
                ident=ident,
                key=key,
                body=body,
                display=collapse(display),
                path=self.path,
                scope=scope_flag,
                defaults=kw.get("defaults", ()),
                const=kw.get("const", False),
                enum=kw.get("enum"),
                pos=kw.get("pos"),
            )
        )

    # -- driver --

    def parse(self, code):
        top = _Scope("ns", [], [], False, "public")
        stack = [top]
        i, start, n = 0, 0, len(code)
        while i < n:
            c = code[i]
            if c in "\"'" and _is_quote(code, i):
                i = _skip_quoted(code, i)
                continue
            if c == "(":
                close = _match(code, i, "(", ")")
                if self._macro_call(code, start, i, close, stack[-1]):
                    start = close
                i = close
                continue
            if c == "[":
                i = _match(code, i, "[", "]")
                continue
            if c == ";":
                self.statement(code[start:i], stack[-1])
                i += 1
                start = i
                continue
            if c == "}":
                rest = code[start:i]
                scope = stack[-1]
                self._labels(rest, scope)
                if len(stack) > 1:
                    stack.pop()
                i += 1
                if scope.kind == "class":
                    j = code.find(";", i)
                    i = n if j < 0 else j + 1
                start = i
                continue
            if c == "{":
                i, start = self.block(code, start, i, stack)
                continue
            i += 1
        self._adopt_declared_shapes()

    @staticmethod
    def _is_macro_name(name):
        return re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", name) is not None

    def _macro_call(self, code, start, open_, close, scope):
        """Record `NAME(args)` as a declaration when it is a whole namespace-scope statement
        with no `;`: nothing precedes the name, and what follows is a closing brace, the end
        of the text, or a new line that starts another statement. The call is a prefix macro
        of the declaration, not a statement, when that declaration follows on the same line
        (`NAME(args) type f();`) or on the very next line (`NAME(args)` then `type f();`
        with no blank line between); another macro call, `namespace` or `extern` on the next
        line, or a blank line, ends the statement. The identity is the macro name and its
        first argument, the entity the call declares; the whole argument text is the body, so
        an edited table is a body change and a new call is an addition."""
        if scope.kind not in ("ns", "extern"):
            return False
        name = code[start:open_].strip()
        if not self._is_macro_name(name):
            return False
        tail = code[close:]
        nxt = tail.lstrip()
        gap = tail[: len(tail) - len(nxt)]
        if nxt and nxt[0] != "}":
            if "\n" not in gap:
                return False
            if gap.count("\n") == 1 and not re.match(
                r"(?:[A-Z][A-Z0-9_]{2,}\s*\(|(?:namespace|extern)\b)", nxt
            ):
                return False
        args = compact(code[open_ + 1 : close - 1])
        entity = compact(split_top(args)[0])
        self.add(
            scope.flag(), "macro-call", scope.q, name, (entity,), ("macro-call",), args,
            f"{name}({args})",
        )  # fmt: skip
        return True

    def _adopt_declared_shapes(self):
        """An out-of-class definition `template <...> R C::f(...)` is the definition of a
        member declared in the class; its template header may be the class's own. When the
        declaration of the same function has one template shape, the definition takes it.
        """
        declared = {}
        for d, qualified in self._shaped:
            if not qualified:
                declared.setdefault(d.ident[:-1], set()).add(d.ident[-1])
        for d, qualified in self._shaped:
            shapes = declared.get(d.ident[:-1])
            if qualified and shapes and d.ident[-1] not in shapes and len(shapes) == 1:
                d.ident = d.ident[:-1] + (next(iter(shapes)),)

    def _labels(self, text, scope):
        while True:
            m = LABEL_RE.match(text)
            if not m:
                return text
            if scope.kind == "class":
                scope.access = m.group(1)
            text = text[m.end() :]

    def block(self, code, start, i, stack):
        scope = stack[-1]
        head = self._labels(code[start:i], scope)
        tmpl, rest = _strip_template(head)
        rest_attr, _ = _attributes(rest)
        h = collapse(rest_attr)
        m = re.fullmatch(r"(?:inline\s+)?namespace\b\s*([\w:]*)", h)
        if m:
            names = [p for p in m.group(1).split("::") if p and p != "inline"]
            detail = scope.detail or "detail" in names
            stack.append(
                _Scope("ns", scope.q + names, scope.ns + names, detail, "public")
            )
            return i + 1, i + 1
        if re.fullmatch(r'extern\s*"C(\+\+)?"', h):
            stack.append(_Scope("extern", scope.q, scope.ns, scope.detail, "public"))
            return i + 1, i + 1
        j = _match(code, i, "{", "}")
        m = re.fullmatch(
            r"(typedef\s+)?enum\b(?:\s+(?:class|struct))?\s*([A-Za-z_][\w:]*)?\s*(?::\s*[\w:\s]+)?",
            h,
        )
        if m:
            k = code.find(";", j)
            k = len(code) if k < 0 else k
            tail = collapse(code[j:k])
            name = m.group(2) or (tail.split()[-1] if m.group(1) and tail else "")
            self.enum(scope, name, code[i + 1 : j - 1], h)
            return k + 1, k + 1
        if self._is_class(h):
            name = self._class_name(h, tmpl)
            if not name and h.startswith("typedef"):
                k = code.find(";", j)
                tail = collapse(code[j : k if k >= 0 else len(code)])
                name = tail.split()[-1] if tail else ""
            if not h.startswith("friend"):
                self.add(
                    scope.flag(),
                    "type",
                    scope.q,
                    name,
                    (),
                    (
                        "type",
                        self._positional(tmpl, tmpl),
                        self._positional(tmpl, compact(h)),
                    ),
                    None,
                    f"{tmpl} {h}",
                )
            is_class = re.match(r"(?:typedef\s+)?class\b", h) is not None
            stack.append(
                _Scope(
                    "class",
                    scope.q + [name],
                    scope.ns,
                    scope.detail,
                    "private" if is_class else "public",
                    name.split("<")[0].split("::")[-1],
                    hidden=scope.flag() == "skipped",
                )
            )
            return i + 1, i + 1
        if "(" in h and not _assigns(h):
            if self._init_brace(head):
                return j, start
            self.function(scope, head, code[i + 1 : j - 1])
            return j, j
        # A braced initializer (or a block this tracker does not model): part of the statement.
        return j, start

    @staticmethod
    def _init_brace(head):
        """True for a `{` inside a constructor's member-initializer list."""
        k = head.find("(")
        if k < 0:
            return False
        tail = head[_match(head, k, "(", ")") :]
        if not re.search(r"(?<!:):(?!:)", tail):
            return False
        prev = head.rstrip()[-1:]
        return prev.isalnum() or prev in "_>"

    @staticmethod
    def _class_head(h):
        """The class head `h` without its keyword and its base clause."""
        h = re.sub(r"^(?:typedef\s+)?(class|struct|union)\b", "", h)
        colon = [
            k
            for k in _top_level(h, ":")
            if h[k + 1 : k + 2] != ":" and h[k - 1 : k] != ":"
        ]
        return collapse(h[: colon[0]] if colon else h)

    @staticmethod
    def _is_class(h):
        h = re.sub(r"^friend\s+", "", h)
        if re.match(r"(?:typedef\s+)?(class|struct|union)\b", h) is None:
            return False
        return "(" not in _strip_angles(CxxParser._class_head(h))

    @staticmethod
    def _positional(tmpl, text):
        """`text` with each name that `tmpl` (a `template <...>` header) declares replaced by
        its position, `$0`, `$1`, ...: a renamed template parameter is the same parameter.
        """
        if not tmpl:
            return text
        names = {}
        for k, p in enumerate(split_top(tmpl[tmpl.index("<") + 1 : tmpl.rindex(">")])):
            eq = _top_level(p, "=")
            m = re.search(
                r"[\s*&.>]([A-Za-z_]\w*)\s*$", collapse(p[: eq[0]] if eq else p)
            )
            if m and m.group(1) not in BUILTIN_TYPES:
                names[m.group(1)] = f"${k}"
        if not names:
            return text
        return re.sub(
            r"(?<![\w:.$])(" + "|".join(map(re.escape, names)) + r")\b(?!\w)",
            lambda m: names[m.group(1)],
            text,
        )

    @staticmethod
    def _class_name(h, tmpl=""):
        """The declared name, with its template arguments for a specialization, the template
        parameters of `tmpl` named by position:
        `struct Has<T, std::void_t<X>> : std::true_type` is `Has<$0,std::void_t<X>>`."""
        head = CxxParser._class_head(h)
        m = re.fullmatch(
            r"(?:[^<\s]+\s+)*?([A-Za-z_][\w:]*)\s*(<.*>)?(?:\s+final)?", head
        )
        if m and not (
            MACRO_TOKEN_RE.fullmatch(m.group(1)) and not m.group(2) and " " in head
        ):
            return m.group(1) + CxxParser._positional(tmpl, compact(m.group(2) or ""))
        words = [
            w for w in head.split() if w != "final" and not MACRO_TOKEN_RE.fullmatch(w)
        ]
        return words[-1] if words else ""

    # -- statements --

    def statement(self, text, scope):
        text = self._labels(text, scope)
        tmpl, rest = _strip_template(text)
        rest, deprecated = _attributes(rest)
        h = collapse(rest)
        if not h:
            return
        if re.match(r"static_assert\b", h):
            self.add(
                scope.flag(),
                "assert",
                scope.q,
                "static_assert",
                (),
                ("assert",),
                compact(h),
                h,
            )
            return
        first = h.split()[0]
        if first in ("using", "typedef") and not h.startswith("using namespace"):
            self.alias(scope, h, tmpl)
            return
        if re.match(r'extern\s*"C(\+\+)?"\s*', h):
            h = re.sub(r'^extern\s*"C(\+\+)?"\s*', "", h)
            text = re.sub(r'extern\s*"C(\+\+)?"', " ", text, count=1)
            if not h:
                return
            first = h.split()[0]
        if re.match(r"(static_assert|namespace|using)\b", h) or h.startswith(
            ("template", "extern template")
        ):
            return
        if first == "friend":
            body = h[len("friend") :].strip()
            if re.match(r"(class|struct|union)\b", body) or "(" not in body:
                return
            self.function(scope, text, None, friend=True)
            return
        if re.fullmatch(r"(?:enum|class|struct|union)\b[^(=]*", h) and "{" not in h:
            return  # forward declaration
        if self._is_function_stmt(h):
            self.function(scope, text, None)
            return
        self.variable(scope, h, tmpl)

    @staticmethod
    def _is_function_stmt(h):
        k = h.find("(")
        if k < 0:
            return False
        if "operator" in h[:k]:
            return True
        if _assigns(h[:k]):
            return False
        m = re.search(r"([A-Za-z_]\w*)\s*(<[^()]*>)?\s*$", h[:k])
        return (
            bool(m)
            and m.group(1) not in NON_NAMES
            and not h[k + 1 :].lstrip().startswith("*")
        )

    def alias(self, scope, h, tmpl):
        if h.startswith("using"):
            m = re.match(r"using\s+([A-Za-z_]\w*)\s*=\s*(.*)$", h)
            if not m:
                self.using(scope, h)
                return
            name, target = m.group(1), m.group(2)
            fp = fnptr_declarator(target)
            if fp:
                target = fp[1]
        else:
            fp = fnptr_declarator(h)
            if fp and fp[0]:
                name, target = fp
            else:
                words = re.findall(r"[A-Za-z_]\w*", h)
                if len(words) < 2:
                    return
                name, target = words[-1], h[: h.rfind(words[-1])]
        self.add(
            scope.flag(),
            "type",
            scope.q,
            name,
            (),
            ("alias", tmpl, compact(target)),
            None,
            h,
        )

    def using(self, scope, h):
        """A using-declaration `using A::B::f;` declares `f` in the enclosing scope; its key
        is the name it refers to. In a class, `using Base::Base;` (the member named as the
        last component of the base) inherits the base's constructors, so it is recorded
        under the class's own constructor name."""
        m = USING_DECL_RE.fullmatch(h)
        if not m:
            return
        name = collapse(m.group(2))
        if scope.kind == "class" and scope.cname:
            base = m.group(1).replace(" ", "")
            while "<" in base:
                stripped = re.sub(r"<[^<>]*>", "", base)
                if stripped == base:
                    break
                base = stripped
            base = base.rstrip(":")
            if name == base.split("::")[-1]:
                name = scope.cname
        self.add(
            scope.flag(),
            "using",
            scope.q,
            name,
            ("using",),
            ("using", compact(m.group(1) + m.group(2))),
            None,
            h,
        )

    def variable(self, scope, h, tmpl):
        cuts = _top_level(h, "={")
        fp = fnptr_declarator(h[: cuts[0]] if cuts else h)
        if fp and fp[0]:  # a function-pointer field or variable: R (*name)(params)
            vtype = fp[1] + (compact(h[cuts[0] :]) if cuts else "")
            self.add(
                scope.flag(),
                "var",
                scope.q,
                fp[0],
                (),
                ("var", tmpl, vtype),
                "",
                h,
            )
            return
        declarators = split_top(h)
        first = declarators[0]
        cuts = _top_level(first, "={")
        cutpos = cuts[0] if cuts else None
        decl = first if cutpos is None else first[:cutpos]
        init = "" if cutpos is None else first[cutpos:].lstrip("=")
        decl = re.sub(r"(?:\s*\[[^\]]*\])+\s*$", "", decl.strip())
        decl = re.sub(r":\s*\d+\s*$", "", decl)  # bit field
        m = re.search(r"([A-Za-z_]\w*)\s*$", decl)
        if not m:
            return
        name, vtype = m.group(1), decl[: m.start()]
        words = vtype.split()
        if not words or name in BUILTIN_TYPES:
            return
        const = bool({"const", "constexpr"} & set(words))
        key = ("var", tmpl, compact(vtype))
        self.add(
            scope.flag(), "var", scope.q, name, (), key, compact(init), h, const=const
        )
        for extra in declarators[1:]:
            m = re.match(r"\s*\**\s*&?\s*([A-Za-z_]\w*)", extra)
            if m:
                rest = extra[m.end() :].lstrip(" =")
                self.add(
                    scope.flag(),
                    "var",
                    scope.q,
                    m.group(1),
                    (),
                    key,
                    compact(rest),
                    h,
                    const=const,
                )

    def function(self, scope, head, body, friend=False):
        tmpl, rest = _strip_template(self._labels(head, scope))
        rest, deprecated = _attributes(rest)
        rest = collapse(rest)
        if rest.startswith("friend"):
            friend = True
            rest = rest[len("friend") :].strip()
        # The parameter clause: the first parenthesis group whose name is not a macro or a
        # specifier such as decltype.
        k, name_end = None, None
        i = 0
        while i < len(rest):
            c = rest[i]
            if c in "\"'" and _is_quote(rest, i):
                i = _skip_quoted(rest, i)
                continue
            if (
                c == "<"
                and re.search(r"[\w]\s*$", rest[:i])
                and not re.search(r"operator\s*$", rest[:i])
            ):
                i = self._skip_angle(rest, i)
                continue
            if c == "(":
                before = rest[:i]
                if re.search(r"operator\s*$", before) and rest[i : i + 2] == "()":
                    i += 2
                    continue
                m = re.search(
                    r"([A-Za-z_~][\w]*|operator\s*\S+?)\s*(<[^()]*>)?\s*$", before
                )
                word = m.group(1) if m else ""
                if word in NON_NAMES or (
                    re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", word)
                    and rest[_match(rest, i, "(", ")") :].strip()
                ):
                    i = _match(rest, i, "(", ")")
                    continue
                k = i
                name_end = m.start() if m else i
                break
            i += 1
        if k is None:
            return
        close = _match(rest, k, "(", ")")
        params = rest[k + 1 : close - 1]
        post = rest[close:]
        prefix = rest[:k]
        m = re.search(
            rf"((?:::\s*)?(?:[A-Za-z_]\w*\s*(?:{_TARGS})?\s*::\s*)*"
            r"(?:operator\s*(?:\(\)|\[\]|[^\w\s(]+|\s[\w:<>\s*&]+?)|~?\w+))"
            rf"\s*({_TARGS})?\s*$",
            prefix,
        )
        if not m:
            return
        full = collapse(m.group(1))
        targs = compact(m.group(2) or "")
        ret_text = prefix[: m.start()]
        mo = re.search(r"(?<!\w)operator\b", full)
        head = full[: mo.start()] if mo else full
        qual = [p.strip() for p in _strip_angles(head).split("::")]
        if mo:
            qual = qual[:-1] + [full[mo.start() :]]
        name = qual[-1]
        if not name or name in NON_NAMES:
            return
        if re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", name) and not collapse(ret_text):
            return  # a macro invocation
        ret_text = MACRO_CALL_RE.sub(" ", ret_text)
        words = [w for w in ret_text.split() if not MACRO_TOKEN_RE.fullmatch(w)]
        in_class = scope.kind == "class" and not friend
        specs = tuple(sorted(w for w in words if w in COUNTED_SPECIFIERS))
        inline = "inline" in words and not in_class
        ret = compact(
            " ".join(
                w
                for w in words
                if w not in COUNTED_SPECIFIERS + ("inline", "friend", "extern")
            )
        )
        post = collapse(re.split(r"(?<!:):(?!:)", post)[0])
        quals = []
        for tok in re.findall(r"[A-Za-z_]\w*|&&|&", post.split("->")[0]):
            if tok in ("noexcept", "override", "final", "throw"):
                break
            quals.append(tok)
        cv = tuple(t for t in ("const", "volatile") if t in quals)
        ref = "&&" if "&&" in quals else "&" if "&" in quals else ""
        noexcept = ""
        mn = re.search(r"noexcept\s*(\([^()]*\))?", post)
        if mn:
            noexcept = compact(mn.group(0))
        eqm = re.search(r"=\s*(0|default|delete)\b", post)
        eqv = eqm.group(1) if eqm else ""
        trailing = ""
        mt = re.search(r"->\s*([^=]+?)\s*(?:=|$)", post)
        if mt:
            trailing = compact(mt.group(1))
        types, defaults = param_types(params)
        if friend:
            qparts = scope.ns + qual[:-1]
            flag = "detail" if scope.detail else "public"
        else:
            qparts = scope.q + qual[:-1]
            flag = scope.flag()
        bare = self.cset and scope.kind != "class"
        if bare:
            key = ("cfunc", ret, types)
        else:
            key = (
                "func",
                tmpl,
                ret,
                specs,
                inline,
                noexcept,
                eqv,
                deprecated,
                trailing,
            )
        display = f"{tmpl} {deprecated} {rest[:close]} {post}".strip()
        display = re.sub(r"\s*=\s*(default|delete|0)\s*$", r" = \1", display)
        self.add(
            flag,
            "func",
            qparts,
            name,
            (types, cv, ref, targs, template_shape(tmpl)),
            key,
            None if body is None else compact(body),
            display,
            defaults=defaults,
            bare=bare,
        )
        if not bare:
            self._shaped.append((self.decls[-1], len(qual) > 1))

    @staticmethod
    def _skip_angle(text, i):
        depth = 0
        while i < len(text):
            c = text[i]
            if c == "<":
                depth += 1
            elif c == ">":
                depth -= 1
                if depth == 0:
                    return i + 1
            elif c in "();{}":
                return i + 1
            i += 1
        return i

    def enum(self, scope, name, body, head):
        qparts = scope.q + ([name] if name and not self.cset else [])
        self.add(
            scope.flag(), "type", scope.q, name, (), ("enum", compact(head)), None, head
        )
        last, offset = None, 0
        for pos, item in enumerate(split_top(body)):
            item, _ = _attributes(item)
            item = collapse(item)
            if not item:
                continue
            m = re.match(r"([A-Za-z_]\w*)\s*(?:=\s*(.+))?$", item)
            if not m:
                continue
            if m.group(2) is not None:
                last, offset = compact(m.group(2)), 0
            else:
                offset = offset + 1 if pos else 0
            value = last if offset == 0 and last is not None else f"{last}+{offset}"
            self.add(
                scope.flag(),
                "enumerator",
                qparts,
                m.group(1),
                (),
                ("enumerator",),
                value,
                f"{name}::{item}" if name else item,
                enum=name,
                pos=pos,
            )


def parse_header(path, text, cset):
    """(declarations, macros, includes) of a C or C++ header."""
    code, macros, includes = preprocess(strip_comments(text))
    parser = CxxParser(path, cset)
    parser.parse(code)
    for name, value in macros.items():
        parser.decls.append(
            Decl(
                kind="macro", qname=name, name=name, ident=(name,), key=("macro",), body=value,
                display=f"#define {name} {value}", path=path, scope="public", defaults=(),
                const=True,
            )
        )  # fmt: skip
    return parser.decls, includes


def parse_fbs(path, text):
    """Declarations of a FlatBuffers schema: types, table and struct fields, enum values."""
    code = re.sub(r"//[^\n]*", "", text)
    decls = []

    def add(kind, qname, key, body, display, pos=None, enum=None):
        decls.append(
            Decl(
                kind=kind, qname=qname, name=qname.split(".")[-1], ident=(qname,), key=key,
                body=body, display=collapse(display), path=path, scope="public", defaults=(),
                const=False, enum=enum, pos=pos,
            )
        )  # fmt: skip

    for m in re.finditer(
        r"\b(table|struct|enum|union)\s+(\w+)\s*(?::\s*([\w.]+))?\s*(\([^)]*\))?\s*\{([^}]*)\}",
        code,
    ):
        kind, name, base, attrs, body = m.groups()
        add(
            "schema-" + kind,
            name,
            ("schema", kind, base or "", compact(attrs or "")),
            None,
            f"{kind} {name}",
        )
        if kind in ("table", "struct"):
            for pos, fm in enumerate(
                re.finditer(
                    r"(\w+)\s*:\s*([\w.\[\]:]+)\s*(?:=\s*([^;(]+?))?\s*(\([^)]*\))?\s*;",
                    body,
                )
            ):
                fname, ftype, default, fattrs = fm.groups()
                add(
                    f"{kind}-field",
                    f"{name}.{fname}",
                    ("field", compact(ftype), compact(fattrs or "")),
                    compact(default or ""),
                    f"{fname}:{ftype}" + (f" {fattrs}" if fattrs else ""),
                    pos=pos,
                    enum=name,
                )
        else:
            last, offset = None, 0
            # An enumerator's metadata list `(deprecated, id: 2)` holds commas of its own.
            for pos, item in enumerate(
                i.strip() for i in re.split(r",(?![^()]*\))", body)
            ):
                em = re.match(r"([\w.]+)\s*(?:=\s*([^\s(]+))?\s*(?:\([^)]*\))?$", item)
                if not em:
                    continue
                if em.group(2) is not None:
                    last, offset = em.group(2), 0
                else:
                    offset = offset + 1 if pos else 0
                value = last if offset == 0 and last is not None else f"{last}+{offset}"
                add(
                    "enumerator",
                    f"{name}.{em.group(1)}",
                    ("enumerator",),
                    value,
                    item,
                    pos=pos,
                    enum=name,
                )
    return decls


def config_text(path, text):
    if text is None:
        return None
    if path.endswith(".json"):
        try:
            return json.dumps(json.loads(text), sort_keys=True)
        except ValueError:
            return collapse(text)
    lines = [re.sub(r"#.*$", "", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


# ---------------------------------------------------------------------------------------------
# Introduced-in comments
# ---------------------------------------------------------------------------------------------

INTRO_RE = re.compile(r"(introduced|added) in", re.I)
TRIPLE_RE = re.compile(r"\d+\.\d+\.\d+")
# A package name, or a plugin API: "engine plugin API" or "engine API" names engine_api,
# "heuristic plugin API" or "heuristic API" names heuristic_api (any case).
NAMED_RE = re.compile(
    r"\bhipdnn_(backend|frontend|data_sdk|flatbuffers_sdk|plugin_sdk|test_sdk)\b"
    r"|\b(?i:(engine|heuristic)(?:\s+plugin)?\s+API)\b"
)
COMMENT_LINE_RE = re.compile(r"^\s*(//|/\*|\*)")


def added_lines(before, after):
    """Line numbers (0-based, in `after`) of lines added between the two texts."""
    a = (before or "").splitlines()
    b = (after or "").splitlines()
    added = set()
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(
        None, a, b, autojunk=False
    ).get_opcodes():
        if tag in ("replace", "insert"):
            added.update(range(j1, j2))
    return added, b


def intro_comments(before, after):
    """(named component or None, named version or None) for every added comment block that
    carries an Introduced-in phrase."""
    added, lines = added_lines(before, after)
    blocks, cur = [], []
    for k in range(len(lines)):
        if k in added and COMMENT_LINE_RE.match(lines[k]):
            cur.append(lines[k])
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    found = []
    for block in blocks:
        text = collapse(
            " ".join(re.sub(r"^\s*(?:/\*+|\*+/?|//+)", " ", ln) for ln in block)
        )
        text = text.replace("*/", " ")
        for m in INTRO_RE.finditer(text):
            window = text[m.end() : m.end() + PAYLOAD_CUT]
            tm = TRIPLE_RE.search(window)
            named = None
            if tm:
                nm = NAMED_RE.search(window[: tm.start()])
                if nm:
                    named = nm.group(1) or f"{nm.group(2).lower()}_api"
            found.append((named, tm.group(0) if tm else None))
    return found


# ---------------------------------------------------------------------------------------------
# Plugin API sets
# ---------------------------------------------------------------------------------------------


def loader_entries(text):
    """Entry-point name -> required | optional, from a backend plugin loader source."""
    if text is None:
        return {}
    code = collapse(strip_comments(text))
    names = dict(re.findall(r"(\w+)\s*=\s*\"(hipdnn\w+)\"", code))

    def resolve(arg):
        arg = arg.strip()
        if arg.startswith('"'):
            return arg.strip('"')
        return names.get(arg)

    kinds = {}
    for m in re.finditer(
        r"getSymbol\s*<(?:[^<>]|<[^<>]*>)*>\s*\(\s*(\"\w+\"|\w+)\s*\)", code
    ):
        n = resolve(m.group(1))
        if n:
            kinds[n] = "required"
    for m in re.finditer(
        r"GET_REQUIRED_SYMBOL\s*\(\s*[^,()]+,\s*(\"\w+\"|\w+)\s*\)", code
    ):
        n = resolve(m.group(1))
        if n:
            kinds[n] = "required"
    for m in re.finditer(r"tryAssignSymbol\s*\(\s*[^,()]+,\s*(\"\w+\"|\w+)\s*\)", code):
        n = resolve(m.group(1))
        if n:
            kinds.setdefault(n, "optional")
    return kinds


def c_functions(path, text):
    if text is None:
        return {}
    decls, _ = parse_header(path, text, True)
    return {d.name: d for d in decls if d.kind == "func"}


def floor_set(text):
    if text is None:
        return frozenset()
    code = collapse(strip_comments(text))
    return frozenset(
        (m.group(1), compact(m.group(2)))
        for m in re.finditer(r"constexpr\s[^;={}]*?\b(K_\w+)\s*=\s*([^;]+);", code)
    )


def heuristic_literal(text):
    m = re.search(
        r"#\s*define\s+HIPDNN_HEURISTIC_API_VERSION\s+\"([^\"]*)\"", text or ""
    )
    return m.group(1) if m else None


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


def read_kv(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            values.setdefault(key.strip(), value.strip())
    return values


def target_kind(name, stacked):
    if stacked:
        return "stacked"
    if name.startswith("release/"):
        return "release"
    return "develop"


def check_inputs(args):
    """The refs and target of the check from the round files and the explicit flags."""
    inp = {"conflicts": [], "release_name": None, "release": None}
    if args.evidence is None and args.round is None:
        for flag in ("clone", "base", "head"):
            if getattr(args, flag) is None:
                die(f"--{flag} is required without --evidence/--round")
        if args.tip is None and not args.range:
            die("--tip or --range is required without --evidence/--round")
        inp.update(
            clone=args.clone,
            base=args.base,
            head=args.head,
            target=args.target or "develop",
        )
        inp["tip"] = None if args.range else args.tip
        inp["stacked"] = args.stacked
    elif args.evidence is None or args.round is None:
        die("--evidence and --round go together")
    else:
        rdir = rl.round_dir(args.evidence, args.round)
        vfile = rdir / VERSIONS_FILE
        if not vfile.is_file():
            raise rl.Fail(f"missing {vfile}; run `versions.py fetch` first")
        vt = read_kv(vfile)
        tip = vt.get("Version tip", "")
        rel = vt.get("Release ref", "")
        if not tip or not rel:
            raise rl.Fail(f"{vfile} lacks the Version tip or Release ref line")
        parent = rl.pin_value(rdir, "Stack parent") or "none"
        inp.update(
            clone=args.clone or rl.pin_value(rdir, "CLONE"),
            base=args.base or rl.pin_value(rdir, "BASE"),
            head=args.head or rl.pin_value(rdir, "HEAD"),
            target=args.target or rl.pin_value(rdir, "TARGET") or "develop",
            stacked=args.stacked or parent.lower() != "none",
        )
        inp["tip"] = args.tip or (None if args.range or tip == RANGE_TIP else tip)
        if rel != NO_RELEASE:
            inp["release_name"], _, inp["release"] = rel.rpartition(" ")
        drift = rdir / "drift.txt"
        if drift.is_file():
            conflicts = read_kv(drift).get("Conflicts", "")
            inp["conflicts"] = [p.strip() for p in conflicts.split(",") if p.strip()]
        for flag in ("clone", "base", "head"):
            if not inp[flag]:
                raise rl.Fail(f"PIN.md has no {flag.upper()}")
    if args.no_release:
        inp["release_name"] = inp["release"] = None
    elif args.release:
        inp["release_name"], inp["release"] = args.release, args.release
    if args.conflicts:
        inp["conflicts"] = [p.strip() for p in args.conflicts.split(",") if p.strip()]
    return inp


# ---------------------------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------------------------


class Report:
    def __init__(self):
        self.signals = {}  # comp -> {sid: [proof lines]}
        # (comp, jid, path, distinct) -> [pairs]; `distinct` separates records that share
        # a path, such as two named versions of one introduced-in mismatch.
        self.judges = {}
        self.handoffs = {}

    def signal(self, comp, sid, *proofs):
        self.signals.setdefault(comp, {}).setdefault(sid, []).extend(proofs)

    def judge(self, comp, jid, path, pair, distinct=""):
        pairs = self.judges.setdefault((comp, jid, path, distinct), [])
        if pair not in pairs:
            pairs.append(pair)


class Check:
    def __init__(self, inp):
        self.clone = inp["clone"]
        names = [inp["base"], inp["head"]] + [
            r for r in (inp["tip"], inp["release"]) if r
        ]
        shas = resolve_commits(self.clone, names)
        self.base, self.head = shas[inp["base"]], shas[inp["head"]]
        self.tip = shas[inp["tip"]] if inp["tip"] else None
        self.release = shas[inp["release"]] if inp["release"] else None
        self.release_name = inp["release_name"]
        self.target = inp["target"]
        self.kind = target_kind(self.target, inp["stacked"])
        self.conflicts = set(inp["conflicts"])
        self.report = Report()

    def refs(self):
        return {
            "base": self.base,
            "tip": self.tip,
            "head": self.head,
            "release": self.release,
        }

    # -- reading --

    def load(self):
        out = git_text(
            self.clone, "diff", "--name-status", "--no-renames", self.base, self.head
        )
        self.changed = {}
        for line in out.splitlines():
            status, _, path = line.partition("\t")
            self.changed[path] = status[:1]
        self.trees, self.blobs = {}, {}
        self.head_files = list(self.tree(self.head))
        specs = []
        refs = {k: v for k, v in self.refs().items() if v}
        api_files = PLUGIN_API_HEADERS + (
            FLOOR_CONSTANTS,
            ENGINE_LOADER,
            HEURISTIC_LOADER,
            PLUGIN_BASE_LOADER,
        )
        for sha in refs.values():
            specs += [f"{sha}:{COMPONENTS[c]['version']}" for c in COMPONENTS]
            specs += [f"{sha}:{root}/version.json" for root in PROVIDERS.values()]
            specs += [f"{sha}:{p}" for p in api_files]
        self.unknown = sorted(
            p
            for p in self.head_files
            if re.fullmatch(rf"{HIPDNN}/[^/]+/version\.json", p)
            and p.split("/")[2] not in PACKAGES
        )
        specs += [f"{self.head}:{p}" for p in self.unknown]
        self.surface_changed = {}
        for path, status in self.changed.items():
            comp, rel = owner(path)
            if comp in PACKAGES and file_class(comp, rel) == "surface":
                self.surface_changed.setdefault(comp, []).append(path)
                specs += [f"{self.base}:{path}", f"{self.head}:{path}"]
        self.read(specs)

    def tree(self, sha):
        """Path -> blob id of every file under projects/hipdnn and of the provider version
        files at `sha` (one `ls-tree` per revision; a partial clone has every tree)."""
        if sha not in self.trees:
            out = git_text(
                self.clone,
                "ls-tree",
                "-r",
                sha,
                "--",
                HIPDNN,
                *(f"{root}/version.json" for root in PROVIDERS.values()),
            )
            files = {}
            for line in out.splitlines():
                meta, _, path = line.partition("\t")
                parts = meta.split()
                if len(parts) == 3 and parts[1] == "blob":
                    files[path] = parts[2]
            self.trees[sha] = files
        return self.trees[sha]

    def read(self, specs):
        """Read `<sha>:<path>` specs into the blob cache; a path absent at its revision reads
        as None."""
        oids = {}
        for spec in specs:
            sha, _, path = spec.partition(":")
            oids[spec] = self.tree(sha).get(path)
        texts = read_blobs(self.clone, [o for o in oids.values() if o])
        for spec, oid in oids.items():
            self.blobs[spec] = texts.get(oid) if oid else None

    def blob(self, sha, path):
        return self.blobs.get(f"{sha}:{path}") if sha else None

    def versions(self, comp):
        spec = COMPONENTS.get(comp)
        path = spec["version"] if spec else f"{PROVIDERS[comp]}/version.json"
        read = macro_version if comp in APIS else json_version
        out = {}
        for k, sha in self.refs().items():
            out[k] = read(self.blob(sha, path)) if sha else NA
        return out

    # -- per package --

    def analyse(self):
        self.load()
        self.nums = {c: self.versions(c) for c in list(COMPONENTS) + list(PROVIDERS)}
        self.info = {}
        for comp in PACKAGES:
            self.info[comp] = self.package(comp)
        self.release_pass()
        self.intro_pass()
        self.mixed_pass()
        self.dependency_pass()
        for comp in APIS:
            self.info[comp] = self.api(comp)

    def package(self, comp):
        info = {
            "surface": 0, "src": 0, "patch": False, "additions": [], "candidates": [],
            "changes": [], "d": {}, "files": [], "added_files": set(), "cls": "none",
        }  # fmt: skip
        root = COMPONENTS[comp]["root"] + "/"
        base_decls, head_decls = [], []
        for path, status in sorted(self.changed.items()):
            if not path.startswith(root):
                continue
            fc = file_class(comp, path[len(root) :])
            if fc == "surface":
                info["surface"] += 1
                info["files"].append(path)
            elif fc == "patch":
                info["src"] += 1
                info["patch"] = True
                info["files"].append(path)
        for path in self.surface_changed.get(comp, []):
            before, after = self.blob(self.base, path), self.blob(self.head, path)
            if path.endswith(".fbs"):
                base_decls += parse_fbs(path, before or "")
                head_decls += parse_fbs(path, after or "")
            elif path.endswith(HEADER_SUFFIXES):
                cset = self._cset(comp, path)
                base_decls += parse_header(path, before or "", cset)[0]
                head_decls += parse_header(path, after or "", cset)[0]
            elif config_text(path, before) != config_text(path, after):
                self.report.judge(
                    comp, "config-changed", path, f"{path.rsplit('/', 1)[-1]} changed"
                )
        self.compare(comp, info, base_decls, head_decls)
        return info

    @staticmethod
    def _cset(comp, path):
        return (comp == "backend") or path in PLUGIN_API_HEADERS

    def compare(self, comp, info, base_decls, head_decls):
        """Additions, removal candidates, declaration changes and body changes of one
        package's changed surface files (rule: per qualified name, identities only at the base
        are removed, identities only at the head are added). The declarations that share an
        identity, such as a member declaration and its out-of-class definition, are compared
        in order of appearance."""

        def group(decls, scope):
            """qualified name -> identity -> every declaration of that identity."""
            out = {}
            for d in decls:
                if d.scope == scope and d.kind not in ("struct-field", "assert"):
                    out.setdefault(d.qname, {}).setdefault(d.ident, []).append(d)
            return out

        def detail_set(decls):
            return {(d.ident, d.key, d.body) for d in decls if d.scope == "detail"}

        def body_changed(d):
            info["d"][d.path] = info["d"].get(d.path, 0) + 1

        def assert_set(decls):
            return sorted(
                d.body for d in decls if d.kind == "assert" and d.scope != "detail"
            )

        # detail changes and static_assert changes are non-declaration (patch-class) changes.
        if detail_set(base_decls) != detail_set(head_decls) or assert_set(
            base_decls
        ) != assert_set(head_decls):
            info["patch"] = True
        # private/protected regions: only a function body change counts.
        sb, sh = group(base_decls, "skipped"), group(head_decls, "skipped")
        for q, ids in sh.items():
            for ident, ds in ids.items():
                for o, d in zip(sb.get(q, {}).get(ident, ()), ds):
                    if d.kind == "func" and o.body != d.body:
                        info["patch"] = True
                        body_changed(d)
        pb, ph = group(base_decls, "public"), group(head_decls, "public")
        for q in list(pb) + [q for q in ph if q not in pb]:
            b, h = pb.get(q, {}), ph.get(q, {})
            removed = [b[i][0] for i in b if i not in h]
            added = [h[i][0] for i in h if i not in b]
            if added and not removed:
                info["additions"].extend(added)
            elif added and removed:
                info["changes"].append(("cxx-signature-changed", removed, added))
                # A re-signed declaration whose body also changed is a changed body too.
                if len(removed) == len(added) == 1 and None not in (
                    removed[0].body,
                    added[0].body,
                ):
                    if removed[0].body != added[0].body:
                        body_changed(added[0])
            elif removed:
                info["candidates"].append(("removal", removed[0], removed))
            for o, d in (p for i in h if i in b for p in zip(b[i], h[i])):
                if o.key != d.key:
                    if d.key[0] == "cfunc":
                        info["candidates"].append(("c-signature", o, [d]))
                    elif d.kind == "table-field" or d.kind.startswith("schema-"):
                        info["changes"].append(
                            ("schema-field-reordered-or-retyped", [o], [d])
                        )
                    else:
                        info["changes"].append(("cxx-signature-changed", [o], [d]))
                elif d.kind == "func" and d.defaults != o.defaults:
                    info["changes"].append(("default-argument-changed", [o], [d]))
                if o.body == d.body or o.body is None or d.body is None:
                    continue
                if d.kind == "enumerator":
                    info["changes"].append(("enum-insert-or-implicit-change", [o], [d]))
                elif d.kind in ("macro", "table-field") or (
                    d.kind == "var" and d.const
                ):
                    info["changes"].append(("macro-or-constant-changed", [o], [d]))
                    if d.kind == "var":
                        body_changed(d)
                else:
                    body_changed(d)
        self._schema_order(info, base_decls, head_decls)
        info["added_files"] = {d.path for d in info["additions"]}

    @staticmethod
    def _schema_order(info, base_decls, head_decls):
        """Any change of a schema struct; table fields reordered or inserted before an
        existing field (an append is an addition, a removal a candidate)."""

        def fields(decls, kind):
            out = {}
            for d in decls:
                if d.kind == kind:
                    out.setdefault(d.enum, []).append(d)
            return out

        def record(kind, name, decls):
            text = f"{kind} {name} {{{', '.join(d.display for d in decls)}}}"
            return Decl(
                display=text, path=decls[0].path if decls else None, ident=(name,)
            )

        for kind in ("struct", "table"):
            fb, fh = fields(base_decls, f"{kind}-field"), fields(
                head_decls, f"{kind}-field"
            )
            for name in sorted(fb.keys() & fh.keys()):
                b, h = fb[name], fh[name]
                bn, hn = [d.name for d in b], [d.name for d in h]
                if kind == "struct":
                    changed = [(d.name, d.key, d.body) for d in b] != [
                        (d.name, d.key, d.body) for d in h
                    ]
                    jid = "schema-struct-changed"
                else:
                    inserted = any(
                        n not in bn and any(m in bn for m in hn[k + 1 :])
                        for k, n in enumerate(hn)
                    )
                    changed = inserted or [n for n in bn if n in hn] != [
                        n for n in hn if n in bn
                    ]
                    jid = "schema-field-reordered-or-retyped"
                if changed:
                    info["changes"].append(
                        (jid, [record(kind, name, b)], [record(kind, name, h)])
                    )

    # -- release membership --

    def release_pass(self):
        """Candidates and declaration changes are tested against the release ref: a name the
        release does not ship is reshaped, not broken."""
        need = [
            c for c in PACKAGES if self.info[c]["candidates"] or self.info[c]["changes"]
        ]
        self.release_ids = {}
        if self.release and need:
            files = self.tree(self.release)
            specs = []
            per = {}
            for path in files:
                comp, rel = owner(path)
                if comp in need and file_class(comp, rel) == "surface":
                    per.setdefault(comp, []).append(path)
                    if path.endswith(HEADER_SUFFIXES + (".fbs",)):
                        specs.append(f"{self.release}:{path}")
            self.read(specs)
            for comp, paths in per.items():
                ids = {}
                for path in paths:
                    text = self.blob(self.release, path)
                    if text is None:
                        continue
                    if path.endswith(".fbs"):
                        decls = parse_fbs(path, text)
                    elif path.endswith(HEADER_SUFFIXES):
                        decls = parse_header(path, text, self._cset(comp, path))[0]
                    else:
                        continue
                    for d in decls:
                        if d.scope == "public":
                            ids.setdefault(d.ident, d)
                self.release_ids[comp] = ids
        for comp in PACKAGES:
            info = self.info[comp]
            rel_absent = self.release and not present(self.nums[comp]["release"])
            ids = self.release_ids.get(comp, {})
            breaks = []
            for kind, old, decls in info["candidates"]:
                if rel_absent:
                    continue
                if not self.release:
                    after = "removed" if kind == "removal" else decls[0].display
                    for d in decls if kind == "removal" else [old]:
                        self.report.judge(
                            comp,
                            "no-release-ref",
                            d.path,
                            cut_pair(d.display, after) + " (no release ref)",
                        )
                    continue
                for d in decls if kind == "removal" else [old]:
                    rd = ids.get(d.ident)
                    if rd is None:
                        continue
                    if kind == "c-signature" and rd.key == decls[0].key:
                        continue
                    breaks.append(
                        (kind, d, decls[0] if kind == "c-signature" else None)
                    )
            info["breaks"] = breaks
            kept = []
            for jid, removed, added in info["changes"]:
                if self.release and (
                    rel_absent or not any(r.ident in ids for r in removed)
                ):
                    continue  # reshapes a declaration the release does not ship
                kept.append((jid, removed, added))
            info["changes"] = kept
            for jid, removed, added in kept:
                path = added[0].path
                pair = cut_pair(
                    " / ".join(r.display for r in removed),
                    " / ".join(a.display for a in added),
                )
                self.report.judge(comp, jid, path, pair)

    # -- introduced-in comments --

    def intro_pass(self):
        self.missing = {}
        for comp in PACKAGES:
            info = self.info[comp]
            missing = []
            for path in self.surface_changed.get(comp, []):
                if not path.endswith(HEADER_SUFFIXES + (".fbs",)):
                    continue
                found = intro_comments(
                    self.blob(self.base, path), self.blob(self.head, path)
                )
                if path in info["added_files"] and not found:
                    missing.append(path)
                for named, version in dict.fromkeys(found):
                    if version is None:
                        continue
                    compared = named or comp
                    head = self.nums[compared]["head"]
                    if present(head) and version != head:
                        self.report.judge(
                            compared,
                            "introduced-in-version-mismatch",
                            path,
                            f"{version} vs head={head}",
                            distinct=version,
                        )
            self.missing[comp] = missing

    def mixed_pass(self):
        for comp in PACKAGES:
            info = self.info[comp]
            adds = info["additions"]
            if not adds:
                continue
            names = [d.name for d in adds]
            shown = ", ".join(names[:3]) + (
                f" +{len(names) - 3}" if len(names) > 3 else ""
            )
            for path, d in sorted(info["d"].items()):
                if any(g.match(owner(path)[1]) for g in GLOBS[comp][2]):
                    continue
                if d:
                    self.report.judge(
                        comp,
                        "mixed-fix-add",
                        path,
                        f"{d} changed declaration(s) -> {len(adds)} added declaration(s) in {comp}: {shown}",
                    )

    def classify(self, comp):
        info = self.info[comp]
        judged = any(
            k[0] == comp and k[1] != "introduced-in-version-mismatch"
            for k in self.report.judges
        )
        if info.get("breaks"):
            return "breaking"
        if judged:
            return "needs-judgement"
        if info["additions"]:
            return "minor"
        if info["patch"] or any(info["d"].values()):
            return "patch"
        return "none"

    # -- dependency edges --

    def dependency_pass(self):
        bumped = {c for c in PACKAGES if gt(self.nums[c]["head"], self.nums[c]["base"])}
        self.edges = {}
        scan = [
            c
            for c in PACKAGES
            if bumped - {c}
            and present(self.nums[c]["head"])
            and not gt(self.nums[c]["head"], self.nums[c]["base"])
        ]
        if not scan:
            return
        backend_names = {
            p.rsplit("/", 1)[-1]
            for p in self.head_files
            if owner(p)[0] == "backend" and public_header("backend", owner(p)[1])
        }
        specs, per = [], {}
        for path in self.head_files:
            comp, rel = owner(path)
            if comp in scan and public_header(comp, rel):
                per.setdefault(comp, []).append(path)
                specs.append(f"{self.head}:{path}")
        self.read(specs)
        prefixes = {
            "hipdnn_data_sdk/": "data_sdk",
            "hipdnn_flatbuffers_sdk/": "flatbuffers_sdk",
            "hipdnn_plugin_sdk/": "plugin_sdk",
            "hipdnn_test_sdk/": "test_sdk",
            "hipdnn_frontend/": "frontend",
            "hipdnn_compatibility/": "frontend",
        }
        for comp, paths in per.items():
            deps = set()
            for path in paths:
                includes = preprocess(strip_comments(self.blob(self.head, path) or ""))[
                    2
                ]
                for inc in includes:
                    dep = next(
                        (v for p, v in prefixes.items() if inc.startswith(p)), None
                    )
                    if dep is None and (inc == "hipdnn_frontend.hpp"):
                        dep = "frontend"
                    if dep is None and inc.rsplit("/", 1)[-1] in backend_names:
                        dep = "backend"
                    if dep and dep != comp:
                        deps.add(dep)
            self.edges[comp] = deps

    # -- plugin API rows --

    def api(self, comp):
        header, loaders = API_SOURCES[comp]
        shared = PLUGIN_API_HEADERS[2]
        sets = {}
        for k, sha in self.refs().items():
            if not sha:
                continue
            kinds = {}
            for path in loaders:
                kinds.update(loader_entries(self.blob(sha, path)))
            own = c_functions(header, self.blob(sha, header))
            common = c_functions(shared, self.blob(sha, shared))
            entries = {n: kinds.get(n, "unresolved") for n in (*common, *own)}
            floors = (
                floor_set(self.blob(sha, FLOOR_CONSTANTS))
                if comp == "engine_api"
                else frozenset()
            )
            sets[k] = {
                "entries": entries,
                "floors": floors,
                "decls": {**common, **own},
                "own": frozenset(own),
            }
        info = {"sets": sets, "cls": "none"}
        nums = self.nums[comp]
        base, head = sets["base"], sets["head"]
        new_required = sorted(
            n for n, kind in head["entries"].items()
            if kind == "required" and base["entries"].get(n) != "required"
        )  # fmt: skip
        new_optional = sorted(
            n for n, kind in head["entries"].items()
            if kind == "optional" and n not in base["entries"]
        )  # fmt: skip
        changed_sig = []
        if self.release and "release" in sets:
            rel_decls = sets["release"]["decls"]
            for n, d in head["decls"].items():
                o = base["decls"].get(n)
                r = rel_decls.get(n)
                if o and r and o.key != d.key and r.key != d.key:
                    changed_sig.append(n)
        unresolved = sorted(
            n for n, kind in head["entries"].items()
            if kind == "unresolved" and n not in base["entries"]
        )  # fmt: skip
        removed = sorted(n for n in base["entries"] if n not in head["entries"])
        if self.release and "release" in sets:
            removed = [n for n in removed if n in sets["release"]["entries"]]
        base_floor_names = {name for name, _ in base["floors"]}
        new_floors = sorted(
            name for name, _ in head["floors"] if name not in base_floor_names
        )
        for n in unresolved:
            self.report.judge(
                comp,
                "entry-point-unresolved",
                header if n in head["own"] else PLUGIN_API_HEADERS[2],
                f"{n} declared -> no loader resolves it",
            )
        if comp == "heuristic_api":
            literal = heuristic_literal(
                self.blob(self.head, COMPONENTS[comp]["version"])
            )
            if (
                literal is not None
                and present(nums["head"])
                and literal != nums["head"]
            ):
                self.report.judge(
                    comp,
                    "heuristic-version-literal-mismatch",
                    COMPONENTS[comp]["version"],
                    f"literal {literal} -> macros {nums['head']}",
                )
        bv, hv = nums["base"], nums["head"]
        if present(bv) and present(hv) and vkey(hv) < vkey(bv):
            self.report.signal(
                comp,
                "version-decrease",
                f"numbers base={bv} tip={nums['tip']} head={hv}",
            )
        if (
            (new_required or changed_sig or removed)
            and present(hv)
            and present(bv)
            and vkey(hv)[0] <= vkey(bv)[0]
        ):
            parts = []
            if new_required or changed_sig:
                names = ", ".join(new_required + changed_sig)
                parts.append(f"required entry points {names}")
            if removed:
                parts.append(f"removed entry points {', '.join(removed)}")
            self.report.signal(
                comp,
                "required-entry-point-no-major",
                f"evidence {'; '.join(parts)} with API {bv} -> {hv}",
            )
        if (
            (new_optional or new_floors)
            and present(hv)
            and present(bv)
            and vkey(hv)[:2] <= vkey(bv)[:2]
        ):
            self.report.signal(
                comp,
                "optional-entry-point-no-minor",
                f"evidence optional entry points {', '.join(new_optional + new_floors)} with API {bv} -> {hv}",
            )
        # The row's class describes the change, whatever the version bump.
        if new_required or changed_sig or removed:
            info["cls"] = "breaking"
        elif new_optional or head["floors"] != base["floors"]:
            info["cls"] = "minor"
        # Two PRs that took the same API number, or one that sits below the tip's, with
        # different sets; an unbumped change (head at base) belongs to the no-major and
        # no-minor signals.
        tip = sets.get("tip")
        if (
            tip is not None
            and gt(hv, bv)
            and le(hv, nums["tip"])
            and (head["entries"], head["floors"]) != (tip["entries"], tip["floors"])
            and (head["entries"], head["floors"]) != (base["entries"], base["floors"])
        ):
            diff = sorted(
                set(head["entries"].items()) ^ set(tip["entries"].items())
            ) + sorted(head["floors"] ^ tip["floors"])
            self.report.signal(
                comp,
                "api-version-collision",
                f"evidence head {hv} not above tip {nums['tip']} with different sets: {', '.join(str(x[0]) for x in diff)}",
            )
        return info

    # -- signals --

    def signals(self):
        rel_name = self.release_name
        for comp in PACKAGES:
            info = self.info[comp]
            info["cls"] = self.classify(comp)
            n = self.nums[comp]
            numbers = f"numbers base={n['base']} tip={n['tip']} head={n['head']}"
            files = f"files {','.join(info['files'])}" if info["files"] else None
            cls = info["cls"]
            if (
                info["breaks"]
                and present(n["head"])
                and present(n["release"])
                and vkey(n["head"])[0] <= vkey(n["release"])[0]
            ):
                self.report.signal(
                    comp,
                    "break-no-major",
                    numbers,
                    f"release {rel_name} {self.release}",
                    *(
                        "evidence "
                        + (
                            f"{cut(d.display)} removed"
                            if kind == "removal"
                            else cut_pair(d.display, new.display)
                        )
                        for kind, d, new in info["breaks"]
                    ),
                )
            if (
                present(n["base"])
                and present(n["head"])
                and vkey(n["head"]) < vkey(n["base"])
            ):
                self.report.signal(comp, "version-decrease", numbers)
            p_holds = (
                self.tip
                and present(n["tip"])
                and present(n["head"])
                and (
                    (
                        cls in ("minor", "breaking", "needs-judgement")
                        and le(n["head"], n["tip"])
                    )
                    or (gt(n["head"], n["base"]) and le(n["head"], n["tip"]))
                )
            )
            if p_holds and COMPONENTS[comp]["version"] in self.conflicts:
                self.report.handoffs[comp] = n
            elif p_holds:
                sid = (
                    "release-target-not-above-tip"
                    if self.kind == "release"
                    else "not-above-tip"
                )
                proofs = [numbers] + ([files] if files else [])
                if n["tip"] == n["head"]:
                    taken = self.taken(comp, n["head"])
                    if taken:
                        proofs.append(f"taken {taken}")
                self.report.signal(comp, sid, *proofs)
            deps = sorted(
                x
                for x in self.edges.get(comp, ())
                if gt(self.nums[x]["head"], self.nums[x]["base"])
            )
            if deps and present(n["head"]) and not gt(n["head"], n["base"]):
                self.report.signal(
                    comp,
                    "dependent-not-bumped",
                    numbers,
                    "evidence includes "
                    + ", ".join(
                        f"{x} ({self.nums[x]['base']} -> {self.nums[x]['head']})"
                        for x in deps
                    ),
                )
            if (
                cls == "minor"
                and present(n["base"])
                and present(n["head"])
                and vkey(n["head"])[:2] == vkey(n["base"])[:2]
                and vkey(n["head"]) != vkey(n["base"])
            ):
                self.report.signal(comp, "addition-patch-only", numbers)
            if comp == "plugin_sdk" and gt(n["head"], n["base"]):
                self.report.signal(comp, "plugin-sdk-bump-filter-tests", numbers)
            if self.missing.get(comp):
                self.report.signal(
                    comp,
                    "missing-introduced-in",
                    f"files {','.join(self.missing[comp])}",
                )
            if cls == "patch" and present(n["head"]) and not gt(n["head"], n["base"]):
                self.report.signal(
                    comp, "behavior-no-patch", numbers, *([files] if files else [])
                )

    def taken(self, comp, version):
        """`<sha12> <subject>` of the newest target commit that set the version file to
        `version`, searched from the tip in that file's history only."""
        rc, out, _ = rl.git(
            self.clone,
            "log",
            "-1",
            "--format=%H%x09%s",
            f'-S"{version}"',
            self.tip,
            "--",
            COMPONENTS[comp]["version"],
        )
        if rc or not out.strip():
            return None
        sha, _, subject = out.strip().partition("\t")
        return f"{sha[:12]} {subject}"

    # -- output --

    def print(self):
        tip_line = self.tip if self.tip else RANGE_TIP
        rel_line = f"{self.release_name} {self.release}" if self.release else NO_RELEASE
        lines = [
            f"Version tip: {tip_line}",
            f"Release ref: {rel_line}",
            f"Target: {self.target} ({self.kind})",
        ]
        if self.kind == "stacked":
            lines.append(
                f"Note: stacked on {self.target}; collisions on develop are out of reach"
            )
        rep = self.report
        for comp in COMPONENTS:
            n, info = self.nums[comp], self.info[comp]
            lines.append(
                f"COMPONENT {comp} base={n['base']} tip={n['tip']} head={n['head']} "
                f"release={n['release']} class={info['cls']} surface={info.get('surface', 0)} "
                f"src={info.get('src', 0)}"
            )
            for sid in SIGNALS:
                proofs = rep.signals.get(comp, {}).get(sid)
                if proofs is None:
                    continue
                lines.append(f"SIGNAL {comp} {sid} {SIGNALS[sid][0]} source-claim")
                lines += [f"PROOF {comp} {sid} {p}" for p in proofs]
            if comp in rep.handoffs:
                h = rep.handoffs[comp]
                lines.append(
                    f"HANDOFF DRIFT {comp} version.json base={h['base']} tip={h['tip']} head={h['head']}"
                )
            for k in sorted(
                (k for k in rep.judges if k[0] == comp),
                key=lambda k: (JUDGE_IDS.index(k[1]), k[2], k[3]),
            ):
                lines.append(f"JUDGE {comp} {k[1]} {k[2]}: {' ; '.join(rep.judges[k])}")
        for prov, root in PROVIDERS.items():
            n = self.nums[prov]
            changed = sum(
                1
                for p in self.changed
                if p.startswith(root + "/") and provider_counts(p[len(root) + 1 :])
            )
            differs = n["head"] != n["base"]
            if changed or differs:
                lines.append(
                    f"HUMAN {prov} base={n['base']} tip={n['tip']} head={n['head']} "
                    f"release={n['release']} changed={changed}"
                )
        for path in self.unknown:
            lines.append(
                f"UNKNOWN {path.split('/')[2]} version={json_version(self.blob(self.head, path))}"
            )
        print("\n".join(lines))


def cmd_check(args):
    """Print the version records of the change (see module docs)."""
    check = Check(check_inputs(args))
    check.analyse()
    check.signals()
    check.print()


# ---------------------------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------------------------


def newest_release(lines):
    """Branch name of the newest `release/therock-<x>` head by integer version sort."""
    best = None
    for line in lines:
        _, _, ref = line.partition("\t")
        m = re.fullmatch(r"refs/heads/(release/therock-(\d+(?:\.\d+)*))", ref.strip())
        if not m:
            continue
        key = tuple(int(p) for p in m.group(2).split("."))
        if best is None or key > best[0]:
            best = (key, m.group(1))
    return best[1] if best else None


def cmd_fetch(args):
    """Fetch the live target tip and the release ref; write r<N>/versions.txt."""
    rdir = rl.round_dir(args.evidence, args.round)
    out = rdir / VERSIONS_FILE
    if out.exists():
        out.unlink()
    key = rl.pin_value(rdir, "KEY")
    target = rl.pin_value(rdir, "TARGET")
    clone = rl.pin_value(rdir, "CLONE")
    if not (key and target and clone):
        raise rl.Fail("PIN.md lacks KEY, TARGET or CLONE")
    drift = rdir / "drift.txt"
    range_review = (
        drift.is_file() and read_kv(drift).get("Trigger", "") == "no (range review)"
    )
    if range_review:
        tip_line = RANGE_TIP
    else:
        rc, _, err = rl.git(
            clone, "fetch", "--no-tags", "--refmap=", "origin",
            f"+refs/heads/{target}:refs/review/{key}/tip",
        )  # fmt: skip
        if rc:
            raise rl.Fail(f"cannot fetch {target}: {collapse(err)}")
        tip_line = git_text(
            clone, "rev-parse", "--verify", f"refs/review/{key}/tip^{{commit}}"
        ).strip()
    rc, listing, err = rl.git(
        clone, "ls-remote", "--heads", "origin", "refs/heads/release/therock-*"
    )
    if rc:
        raise rl.Fail(f"cannot list release branches: {collapse(err)}")
    name = newest_release(listing.splitlines())
    if name:
        rc, _, err = rl.git(
            clone, "fetch", "--no-tags", "--refmap=", "origin",
            f"+refs/heads/{name}:refs/review/{key}/release",
        )  # fmt: skip
        if rc:
            raise rl.Fail(f"cannot fetch {name}: {collapse(err)}")
        sha = git_text(
            clone, "rev-parse", "--verify", f"refs/review/{key}/release^{{commit}}"
        ).strip()
        rel_line = f"origin/{name} {sha}"
    else:
        rl.git(clone, "update-ref", "-d", f"refs/review/{key}/release")
        rel_line = NO_RELEASE
    text = f"Version tip: {tip_line}\nRelease ref: {rel_line}\nTarget: {target}\n"
    rl.write(out, text)
    print(text, end="")


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch", help=cmd_fetch.__doc__)
    s.add_argument("--evidence", required=True)
    s.add_argument("--round", type=int, required=True)
    s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("check", help=cmd_check.__doc__)
    s.add_argument("--evidence")
    s.add_argument("--round", type=int)
    for a in ("--clone", "--base", "--head", "--target"):
        s.add_argument(a)
    tip = s.add_mutually_exclusive_group()
    tip.add_argument("--tip", help="target tip ref")
    tip.add_argument("--range", action="store_true", help="range review: no target tip")
    rel = s.add_mutually_exclusive_group()
    rel.add_argument("--release", help="release ref name, resolved with rev-parse")
    rel.add_argument("--no-release", action="store_true", help="no release ref")
    s.add_argument("--stacked", action="store_true", help="target is a stack parent")
    s.add_argument(
        "--conflicts", help="comma-separated paths the target merge conflicts on"
    )
    s.set_defaults(fn=cmd_check)
    args = p.parse_args(argv)
    # Commit subjects and paths are written as they are; a legacy console code page cannot
    # encode every one of them.
    if (sys.stdout.encoding or "").lower().replace("-", "") != "utf8":
        reconfigure = getattr(sys.stdout, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8")
    try:
        args.fn(args)
    except rl.Fail as e:
        die(e)


if __name__ == "__main__":
    main()
