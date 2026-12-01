#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The client library (jitkc_client) and the public header use no compiler extension MSVC rejects.

  check_client_portable.py [--self-test]

libjitkc is compiled into hipDNN's hip kernel provider, which builds with MSVC on Windows. GCC and Clang
accept several extensions silently even under -Wpedantic (__builtin_*_overflow, _Float16, typeof, ...), so this
scans the sources instead: every file in JITKC_CLIENT_SOURCES (CMakeLists.txt), every project header they include
(transitively), and include/jitkc/jitkc.h. A use that is guarded for its compiler is listed in ALLOWED
with the reason. Runs anywhere (ctest label nogpu); the real proof is the Windows build.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))

# (pattern, what it is, the portable form)
FORBIDDEN = [
    (
        r"\b__builtin_\w+",
        "GCC/Clang builtin",
        "core/portable_math.h, <bit>, or an #ifdef'd intrinsic",
    ),
    (
        r"\b(unsigned\s+)?__int128\b",
        "__int128",
        "core/portable_math.h (mulU64Wide, congruent)",
    ),
    (
        r"\b_Float16\b|\b__fp16\b|\b__bf16\b",
        "half-precision extension type",
        "uint16_t bits + jitkc::floatToHalfBits",
    ),
    (
        r"\b__attribute__\b",
        "__attribute__",
        "a guarded macro, or a standard [[attribute]]",
    ),
    (r"\b(__)?typeof(__)?\b", "typeof", "decltype"),
    (r"#\s*pragma\s+GCC\b", "#pragma GCC", "guard it with #if defined(__GNUC__)"),
    # "({" not after a callee or a closing bracket: f({1, 2}) and v.push_back({a, b}) are braced initializers.
    (
        r"(^|[=,(?:;{}!&|+*/%-]|\breturn)\s*\(\s*\{",
        "statement expression",
        "a lambda or a function",
    ),
    (
        r"\(\s*(const\s+)?[A-Za-z_][\w:]*\s*\**\s*\[\s*\w*\s*\]\s*\)\s*\{",
        "compound literal",
        "a named array",
    ),
    (r"\b__extension__\b", "__extension__", "standard C++"),
    (
        r"\b__PRETTY_FUNCTION__\b",
        "__PRETTY_FUNCTION__",
        "__func__ or std::source_location",
    ),
    (r"\balloca\s*\(", "alloca", "std::vector or a fixed array"),
]
# POSIX-only names: fine inside a !_WIN32 branch.
POSIX_ONLY = [
    (r"\bssize_t\b", "ssize_t (POSIX)", "std::ptrdiff_t / int64_t"),
    # The MSVC runtime deprecates these (warning C4996, under clang-cl too).
    (r"\bgetenv\s*\(", "getenv (C4996 under MSVC)", "jitkc::getEnv (core/env.h)"),
    (
        r"\b(fopen|freopen|sscanf|fscanf|strerror|strcpy|strncpy|strcat|sprintf|vsprintf|localtime|gmtime|strtok|strdup)\s*\(",
        "CRT function MSVC deprecates (C4996)",
        "std::ifstream, std::snprintf, std::string, std::strerror only in a POSIX branch",
    ),
]
# Platform headers are fine inside a platform branch; outside one they break the other platform.
POSIX_HEADERS = (
    r"#\s*include\s*<(unistd|dlfcn|spawn|poll|dirent|link|pthread|sys/[\w/]+)\.h>"
)
WINDOWS_HEADERS = r"#\s*include\s*<(windows|io|psapi|process|direct)\.h>"

# file -> substrings of lines allowed to match, each with its reason.
ALLOWED = {
    "include/jitkc/jitkc.h": {
        '__attribute__((visibility("default")))': "the non-_WIN32 branch of JITKC_API (MSVC takes __declspec)",
    },
    "src/core/env.h": {
        "std::getenv(name)": "the non-MSVC branch of jitkc::getEnv (MSVC takes _dupenv_s)",
    },
}


def client_sources():
    text = open(os.path.join(B, "CMakeLists.txt"), encoding="utf-8").read()
    m = re.search(r"set\(JITKC_CLIENT_SOURCES(.*?)\)", text, re.S)
    if not m:
        sys.exit("FAIL: JITKC_CLIENT_SOURCES not found in CMakeLists.txt")
    return [s for s in m.group(1).split() if not s.startswith("${")]


def closure(files):
    seen, todo = [], list(files)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.append(f)
        for inc in re.findall(
            r'^\s*#\s*include\s+"([^"]+)"',
            open(os.path.join(B, f), encoding="utf-8").read(),
            re.M,
        ):
            for base in (os.path.dirname(f), "src", "include"):
                cand = os.path.normpath(os.path.join(base, inc))
                if os.path.exists(os.path.join(B, cand)):
                    todo.append(cand.replace(os.sep, "/"))
                    break
    return sorted(seen)


def strip_comments_and_strings(text):
    """Blank out comments and string/char literals (keeping line structure), so prose never matches."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif text.startswith('R"', i) and (
            i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
        ):
            m = re.match(r'R"([^(\s]*)\(', text[i:])
            if not m:
                out.append(c)
                i += 1
                continue
            end = text.find(")" + m.group(1) + '"', i)
            j = n if end < 0 else end + len(m.group(1)) + 2
            out.append('""' + re.sub(r"[^\n]", " ", text[i + 2 : j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + " " * (j - i - 1) + (c if j < n else ""))
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def platform_regions(lines):
    """Per line: 'posix', 'win' or None, from #if/#ifdef on _WIN32 (a coarse but sufficient model)."""
    stack, out = [], []
    for ln in lines:
        s = ln.strip()
        m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", s)
        if m:
            kw, cond = m.group(1), m.group(2)
            if kw in ("if", "ifdef", "ifndef"):
                win = "_WIN32" in cond
                neg = kw == "ifndef" or bool(
                    re.search(r"!\s*defined\s*\(?\s*_WIN32", cond)
                )
                stack.append(("posix" if neg else "win") if win else None)
            elif kw in ("elif", "else") and stack:
                top = stack[-1]
                stack[-1] = (
                    {"win": "posix", "posix": "win"}.get(top) if kw == "else" else None
                )
            elif kw == "endif" and stack:
                stack.pop()
        region = next((r for r in reversed(stack) if r), None)
        out.append(region)
    return out


def scan(rel, text):
    findings = []
    raw = text.split("\n")
    code = strip_comments_and_strings(text).split("\n")
    regions = platform_regions(raw)
    allowed = ALLOWED.get(rel, {})
    for no, (line, src) in enumerate(zip(code, raw), 1):
        if any(a in src for a in allowed):
            continue
        for pat, what, fix in FORBIDDEN:
            if re.search(pat, line):
                findings.append(f"{rel}:{no}: {what}: {src.strip()}\n    use {fix}")
        for pat, what, fix in POSIX_ONLY:
            if re.search(pat, line) and regions[no - 1] != "posix":
                findings.append(
                    f"{rel}:{no}: {what} outside a !_WIN32 branch: {src.strip()}\n    use {fix}"
                )
        if re.search(POSIX_HEADERS, src) and regions[no - 1] != "posix":
            findings.append(
                f"{rel}:{no}: POSIX header outside a !_WIN32 branch: {src.strip()}"
            )
        if re.search(WINDOWS_HEADERS, src) and regions[no - 1] != "win":
            findings.append(
                f"{rel}:{no}: Windows header outside a _WIN32 branch: {src.strip()}"
            )
    return findings


def self_test():
    bad = {
        "a.cpp": "int64_t r; if(__builtin_add_overflow(a, b, &r)) {}\n",
        "b.cpp": "auto x = static_cast<__int128>(i);\n",
        "c.cpp": "_Float16 h = f;\n",
        "d.cpp": 'os << (const char*[]){"a", "b"}[i];\n',
        "e.cpp": "int y = ({ int z = 1; z; });\n",
        "f.cpp": "#include <unistd.h>\n",
        "g.cpp": "#if defined(_WIN32)\n#include <unistd.h>\n#endif\n",
        "h.cpp": "#if !defined(_WIN32)\n#include <windows.h>\n#endif\n",
        "i.cpp": "typeof(x) y;\n",
        "j.cpp": "ssize_t n = read(0, p, 1);\n",
        "k.cpp": "return ({ 1; });\n",
    }
    good = {
        "a.cpp": '// __builtin_add_overflow in a comment\nconst char* s = "_Float16 in a string";\n',
        "b.cpp": "#if defined(_WIN32)\n#include <windows.h>\n#else\n#include <dlfcn.h>\n#include <sys/wait.h>\n#endif\n",
        "c.cpp": '#ifndef _WIN32\n#include <unistd.h>\n#endif\nstatic constexpr const char* k[] = {"a"};\n',
        "d.cpp": 'auto j = R"({"x": ({1})})";\nf({1, 2});\nv.push_back({a, b});\nx = g(h({1}));\n',
        "e.cpp": "#if !defined(_WIN32)\nssize_t n = 0;\n#endif\n",
    }
    fails = 0
    for name, text in bad.items():
        if not scan(name, text):
            print(f"self-test FAIL: {name} not flagged: {text!r}")
            fails += 1
    for name, text in good.items():
        if f := scan(name, text):
            print(f"self-test FAIL: {name} flagged: {f}")
            fails += 1
    print(f"self-test: {len(bad)} bad + {len(good)} good cases, {fails} failures")
    return fails


def main():
    fails = self_test()
    files = closure(client_sources() + ["include/jitkc/jitkc.h"])
    findings = []
    for rel in files:
        findings += scan(rel, open(os.path.join(B, rel), encoding="utf-8").read())
    for f in findings:
        print(f)
    print(
        f"scanned {len(files)} files (jitkc_client sources, the headers they include, jitkc.h): {len(findings)} findings"
    )
    if "--self-test" in sys.argv:
        return 1 if fails else 0
    if findings or fails:
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
