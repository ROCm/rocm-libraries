#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""jitkc's C and C++ build and behave the same with GCC, Clang, MSVC and clang-cl, on Linux and Windows.

  check_portable.py [--self-test]

Scans every C and C++ file under src/, include/, tools/, tests/ and examples/ (comments are ignored; string
literals are read only where a rule says so), and the standard library's jkl code (std/). Each rule below has an
id; docs/building.md, "Writing code that also runs on Windows", gives the reasons.

  extension    no compiler extension (__builtin_*, __int128, _Float16, typeof, statement expressions, ...).
               __builtin_* and __attribute__ only inside a #define (a macro layer) under a compiler or platform #if.
  platform     POSIX and Windows headers and APIs only in PLATFORM_FILES, and there only inside an #if on the
               platform (_WIN32, __linux__, ...).
  crt          no C runtime function MSVC deprecates (C4996), outside a POSIX branch.
  env          the environment only through jitkc::getEnv (src/core/env.h) or the tests' setEnv (test_platform.h).
  locale       no setlocale or global C++ locale: jitkc's text never depends on one.
  path         no find_last_of('/'): Windows paths also use '\\'.
  float-text   no float conversion (%a %e %f %g) in a printf-family format, no printf with a computed format and
               no double into an iostream, in code whose text reaches kernels, keys, BIR, metadata or recordings
               (FORMAT_SCOPE): core/float_text.h formats doubles the same on every platform.
  gen-math     jkl code in std/: no math.exp/log/sin/cos/tan/asin/acos/atan, and '^' only as an exact power of two
               (tools/check_kernel_tree.py applies the same rule to kernel trees). These differ in the last bit
               between C libraries, so a constant computed with them differs between platforms.

A use that is right for its file is listed in ALLOWED with the reason. --self-test plants a violation of every
rule and checks that the rule, and only it, reports it. Runs anywhere (ctest jitkc_portable, label nogpu); the
real proof is the Windows build.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
from check_kernel_tree import generation_math  # noqa: E402

SCAN_DIRS = ("src", "include", "tools", "tests", "examples")
CXX_EXT = (".c", ".cc", ".cpp", ".h", ".hpp", ".inc")
SKIP_DIRS = ("__pycache__", "jitkc_modules", "third_party")

# Text these files produce reaches kernels, content keys, BIR, code-object metadata or a byte-for-byte recording.
FORMAT_SCOPE = ("src/", "include/", "tools/", "tests/jkl/")

# The platform layer: the files that may hold POSIX or Windows code, each inside its platform's #if.
PLATFORM_FILES = {
    "include/jitkc/jitkc.h": "JITKC_API: __declspec on Windows",
    "src/core/env.h": "jitkc::getEnv: Win32 GetEnvironmentVariableW on Windows",
    "src/core/secure_env.h": "jitkc::isSecureExecution: AT_SECURE (getauxval) on Linux, set-ID checks elsewhere",
    "src/worker/process.h": "the process layer's interface",
    "src/worker/process.cpp": "the process layer: spawning, pipes, Job Objects / rlimits, exit statuses",
    "src/codegen/toolchain.cpp": "finding the loaded LLVM and comgr (dladdr / EnumProcessModules)",
    "src/runtime/hip_runtime.cpp": "loading the HIP runtime (dlopen / LoadLibrary)",
    "tools/jitkc_worker.cpp": "the worker's crash and memory handling",
    "tools/jitkc.cpp": "the CLI's memory cap and out-of-memory handling",
    "tests/worker/test_platform.h": "the tests' process and environment helpers",
    "tests/worker/test_worker.cpp": "worker tests that inspect processes and handles",
    "tests/worker/test_unload.cpp": "load/unload cycles of libjitkc (dlopen, glibc's mallinfo2)",
    "tests/unit/test_sanitizer_cap.cpp": "RLIMIT_AS under a sanitizer's shadow (fork, setrlimit, mmap)",
    "tests/jkl/mock_front.cpp": "binary stdout on Windows",
}

# file -> {substring of the line: reason}; the line is exempt from every rule.
ALLOWED = {
    "src/core/env.h": {
        "std::getenv(name)": "the wrapper itself (non-Windows branch)",
    },
    "tests/worker/test_platform.h": {
        "_putenv_s(name": "the tests' setEnv / unsetEnv wrapper (Windows branch)",
        "setenv(name, value, 1)": "the tests' setEnv wrapper (POSIX branch)",
        "unsetenv(name)": "the tests' unsetEnv wrapper (POSIX branch)",
    },
    "src/jkl/lib_string.cpp": {
        "form.c_str(), static_cast<int>(jklL_checkinteger": "%c of an integer: the same text everywhere",
        "form.c_str(), static_cast<long long>(n)": "%d %i %u %o %x %X of an integer: the same text everywhere",
        'form.c_str(), "(null)")': "%p of a null pointer, as text",
        "form.c_str(), ptr)": "%p: an address, which differs from run to run anyway",
        "form.c_str(), s)": "%s of a string",
    },
    "src/core/generate.cpp": {
        "gen_ms=%.1f emit_ms=%.1f": "JITKC_PHASE_TIMES: a timing line on stderr, never in an artifact",
    },
    "tests/unit/test_portable_math.cpp": {
        "__builtin_": "compares portable_math.h with the GCC/Clang builtins it replaces (guarded)",
        "__int128": "compares portable_math.h with the extension it replaces (guarded)",
        "_Float16": "compares portable_math.h with the extension it replaces (guarded)",
    },
}

# (rule, pattern on code, what, the portable form)
EXTENSIONS = [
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
# Only in a macro layer: a #define under a compiler or platform #if.
MACRO_ONLY = [
    (
        r"\b__builtin_\w+",
        "GCC/Clang builtin",
        "core/portable_math.h, <bit>, or a guarded macro",
    ),
    (
        r"\b__attribute__\b",
        "__attribute__",
        "a standard [[attribute]], or a guarded macro",
    ),
]
POSIX_HEADERS = (
    r"#\s*include\s*<(unistd|dlfcn|spawn|poll|dirent|link|elf|pthread|sys/[\w/]+)\.h>"
)
WINDOWS_HEADERS = (
    r"#\s*include\s*<(windows|io|psapi|process|direct|tlhelp32|winternl|dbghelp)\.h>"
)
POSIX_API = (
    r"(?<![\w.>])(fork|vfork|execv|execvp|execve|execl|execlp|execle|waitpid|setrlimit|getrlimit|sysconf|dlopen|"
    r"dlsym|dlclose|dlerror|dladdr|dl_iterate_phdr|posix_spawnp?|pipe2|dup2|mmap|munmap|mprotect|flock|getpid|"
    r"getppid|setsid|sigaction|sigprocmask|pthread_\w+|isatty|readlink|realpath|_exit)\s*\("
    r"|(?<![\w:])::(open|read|write|close|kill|pipe|dup|wait|poll)\s*\("
)
WINDOWS_API = (
    r"\b(CreateProcess[AW]?|CreateFile[AW]?|CreateNamedPipe[AW]?|ConnectNamedPipe|CreateJobObject[AW]?|"
    r"AssignProcessToJobObject|SetInformationJobObject|QueryInformationJobObject|TerminateJobObject|"
    r"WaitForSingleObject|WaitForMultipleObjects|LoadLibrary(Ex)?[AW]?|GetProcAddress|FreeLibrary|CloseHandle|"
    r"GetModuleHandle(Ex)?[AW]?|GetModuleFileName[AW]?|SetUnhandledExceptionFilter|TerminateProcess|"
    r"GetExitCodeProcess|GetLastError|EnumProcessModules|GetProcessMemoryInfo|SetDllDirectory[AW]?|AddDllDirectory|"
    r"MultiByteToWideChar|WideCharToMultiByte|_setmode|_fileno|_isatty|__declspec|HANDLE|HMODULE|DWORD)\b"
)
CRT_DEPRECATED = (
    r"\b(fopen|freopen|sscanf|fscanf|strerror|strcpy|strncpy|strcat|sprintf|vsprintf|localtime|gmtime|strtok|"
    r"strdup)\s*\("
)
ENV_GET = r"(?<![\w.>])(std::)?(getenv|_dupenv_s|secure_getenv)\s*\("
ENV_SET_POSIX = r"(?<![\w.>])(std::)?(setenv|unsetenv|putenv)\s*\("
ENV_SET_WIN = r"(?<![\w.>])(_putenv|_putenv_s|_wputenv|_wputenv_s|SetEnvironmentVariable[AW]?)\s*\("
LOCALE = r"\bsetlocale\s*\(|\blocale::global\s*\(|\bstd::locale\s*\(\s*\""
PATH = r"\b(find_last_of|find_first_of|rfind)\s*\(\s*(\'/\'|\"/\")"
PRINTF = r"(?<![\w.>])(?:std::)?(printf|fprintf|sprintf|snprintf|vprintf|vfprintf|vsprintf|vsnprintf|dprintf)\s*\("
FORMAT_ARG = {
    "printf": 0,
    "vprintf": 0,
    "fprintf": 1,
    "vfprintf": 1,
    "dprintf": 1,
    "sprintf": 1,
    "vsprintf": 1,
    "snprintf": 2,
    "vsnprintf": 2,
}
FLOAT_CONV = re.compile(
    r"%[-+ #0]*(\d+|\*)?(\.(\d+|\*)?)?(hh|h|ll|l|L|q|j|z|t)?([aAeEfFgG])"
)
# A double into an iostream: the BIR's float attribute, a jkl number, a cast to a floating type, or a float
# manipulator. A scan cannot see types; the recorded jkl and BIR cases are the behavioural check.
STREAM_DOUBLE = (
    r"<<\s*((?:[A-Za-z_]\w*(?:\.|->))*(floatAttr\b|n\(\))|static_cast<\s*(double|float)\s*>"
    r"|std::(fixed|scientific|hexfloat|defaultfloat|setprecision)\b)"
)

RULES = (
    "extension",
    "platform",
    "crt",
    "env",
    "locale",
    "path",
    "float-text",
    "gen-math",
)


def cxx_files():
    out = []
    for d in SCAN_DIRS:
        for root, dirs, files in os.walk(os.path.join(B, d)):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
            for f in sorted(files):
                if f.endswith(CXX_EXT):
                    out.append(
                        os.path.relpath(os.path.join(root, f), B).replace(os.sep, "/")
                    )
    return out


def jkl_files():
    out = []
    for root, dirs, files in os.walk(os.path.join(B, "std")):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            if f.endswith((".lua", ".jitkc")):
                out.append(
                    os.path.relpath(os.path.join(root, f), B).replace(os.sep, "/")
                )
    return out


def strip(text, keep_strings):
    """Blank out comments, and string/char literals unless keep_strings (keeping the line structure)."""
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
            out.append(
                text[i:j]
                if keep_strings
                else '""' + re.sub(r"[^\n]", " ", text[i + 2 : j])
            )
            i = j
        elif c in "\"'" and not (
            c == "'" and i > 0 and text[i - 1].isalnum()
        ):  # 1'000 digit separators
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(
                text[i : j + 1]
                if keep_strings
                else c + " " * (j - i - 1) + (c if j < n else "")
            )
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def classify(cond):
    """What an #if condition selects: (region, region of its #else). Regions: 'win', 'posix', 'gnu', 'msvc', None.
    Only _WIN32 splits the platforms in two; the #else of __linux__ (or of a compiler test) is not known.
    """
    neg = lambda m: bool(re.search(r"!\s*defined\s*\(?\s*" + m, cond))
    if "_WIN32" in cond:
        return ("posix", "win") if neg("_WIN32") else ("win", "posix")
    if re.search(r"__linux__|__unix__|__APPLE__|__GLIBC__", cond):
        return (
            (None, None)
            if re.search(
                r"!\s*\(?\s*(defined\s*\(?\s*)?__(linux|unix|APPLE|GLIBC)", cond
            )
            else ("posix", None)
        )
    if re.search(r"__GNUC__|__clang__|JITKC_HAVE_BUILTIN", cond):
        return (None, None) if neg("__GNUC__") or neg("__clang__") else ("gnu", None)
    if "_MSC_VER" in cond:
        return (None, None) if neg("_MSC_VER") else ("msvc", None)
    return (None, None)


def regions(lines):
    """Per line: (platform 'win'/'posix'/None, guarded by any compiler or platform #if, inside a #define)."""
    stack, out, in_define = [], [], False
    for ln in lines:
        s = ln.strip()
        define = in_define or bool(re.match(r"#\s*define\b", s))
        in_define = define and s.endswith("\\")
        m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", s)
        if m:
            kw, cond = m.group(1), m.group(2)
            if kw in ("if", "ifdef", "ifndef"):
                k = classify(cond)
                stack.append((k[1], k[0]) if kw == "ifndef" else k)
            elif kw == "elif" and stack:
                stack[-1] = classify(cond)
            elif kw == "else" and stack:
                stack[-1] = (stack[-1][1], None)
            elif kw == "endif" and stack:
                stack.pop()
        platform = next((r for r, _ in reversed(stack) if r in ("win", "posix")), None)
        out.append((platform, any(r for r, _ in stack), define))
    return out


def call_args(text, start):
    """The top-level arguments of the call whose '(' is at text[start], and the index after its ')'."""
    depth, args, cur, i, n = 0, [], [], start, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            cur.append(text[i : j + 1])
            i = j + 1
            continue
        if c in "([{":
            depth += 1
            if depth == 1:
                i += 1
                continue
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(cur))
                return args, i + 1
        elif c == "," and depth == 1:
            args.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    return args, n


def float_conversions(literal_text):
    """The float conversions in the string literals of an expression ('%%' is not one)."""
    found = []
    for lit in re.findall(r'"((?:[^"\\\n]|\\.)*)"', literal_text):
        k = 0
        while k < len(lit):
            if lit[k] == "%":
                if lit[k + 1 : k + 2] == "%":
                    k += 2
                    continue
                m = FLOAT_CONV.match(lit, k)
                if m:
                    found.append(m.group(0))
            k += 1
    return found


def scan(rel, text):
    """Findings for one C/C++ file: (rule, line number, message)."""
    findings = []
    raw = text.split("\n")
    code = strip(text, keep_strings=False).split("\n")
    nocomment = strip(text, keep_strings=True)
    nclines = nocomment.split("\n")
    reg = regions(raw)
    allowed = ALLOWED.get(rel, {})
    platform_file = rel in PLATFORM_FILES
    in_format_scope = rel.startswith(FORMAT_SCOPE)
    exempt = [any(a in src for a in allowed) for src in raw]

    def add(rule, no, what, fix=""):
        if not exempt[no - 1]:
            findings.append(
                (
                    rule,
                    no,
                    f"{rel}:{no}: [{rule}] {what}: {raw[no - 1].strip()}"
                    + (f"\n    use {fix}" if fix else ""),
                )
            )

    for no, (line, ncl) in enumerate(zip(code, nclines), 1):
        platform, guarded, define = reg[no - 1]
        for pat, what, fix in EXTENSIONS:
            if re.search(pat, line):
                add("extension", no, what, fix)
        for pat, what, fix in MACRO_ONLY:
            if re.search(pat, line) and not (define and guarded):
                add("extension", no, what + " outside a guarded #define", fix)
        for pat, kind, what in (
            (POSIX_HEADERS, "posix", "POSIX header"),
            (WINDOWS_HEADERS, "win", "Windows header"),
            (POSIX_API, "posix", "POSIX API"),
            (WINDOWS_API, "win", "Windows API"),
        ):
            target = ncl if "header" in what else line
            if re.search(pat, target):
                if not platform_file:
                    add(
                        "platform",
                        no,
                        what + " outside the platform layer",
                        "a function in a PLATFORM_FILES file",
                    )
                elif platform != kind:
                    add(
                        "platform",
                        no,
                        what
                        + " outside a %s #if"
                        % ("_WIN32" if kind == "win" else "POSIX"),
                    )
        if '"/proc/' in ncl and (not platform_file or platform != "posix"):
            add("platform", no, "/proc outside a POSIX #if in the platform layer")
        if re.search(CRT_DEPRECATED, line) and platform != "posix":
            add(
                "crt",
                no,
                "C runtime function MSVC deprecates (C4996)",
                "std::ifstream, std::snprintf, std::string",
            )
        if re.search(r"\bssize_t\b", line) and platform != "posix":
            add("crt", no, "ssize_t (POSIX)", "std::ptrdiff_t / int64_t")
        if re.search(ENV_GET, line):
            add(
                "env",
                no,
                "reads the environment without the wrapper",
                "jitkc::getEnv (core/env.h)",
            )
        for pat, kind in ((ENV_SET_POSIX, "posix"), (ENV_SET_WIN, "win")):
            if re.search(pat, line) and (not platform_file or platform != kind):
                add(
                    "env",
                    no,
                    "sets the environment outside the platform layer's %s #if" % kind,
                    "tests: setEnv / unsetEnv (tests/worker/test_platform.h)",
                )
        if re.search(LOCALE, ncl):
            add(
                "locale",
                no,
                "a process locale",
                "nothing: jitkc's text is locale-independent",
            )
        if re.search(PATH, ncl):
            add(
                "path",
                no,
                "a path split on '/' only",
                'find_last_of("/\\\\") or std::filesystem',
            )
        if in_format_scope and re.search(STREAM_DOUBLE, line):
            add(
                "float-text",
                no,
                "a double into an iostream",
                "jitkc::floatG / formatFloat (core/float_text.h)",
            )
    # printf-family calls (they span lines): the format argument. %a anywhere; the rest in FORMAT_SCOPE.
    for m in re.finditer(PRINTF, strip(text, keep_strings=False)):
        no = nocomment.count("\n", 0, m.start()) + 1
        args, end = call_args(nocomment, m.end() - 1)
        last = nocomment.count("\n", 0, end) + 1
        if any(
            exempt[no - 1 : last]
        ):  # an allowed call, whichever of its lines names it
            continue
        idx = FORMAT_ARG[m.group(1)]
        if idx >= len(args):
            continue
        fmt = args[idx]
        convs = float_conversions(fmt)
        if any(c[-1] in "aA" for c in convs):
            add(
                "float-text",
                no,
                "%a in a printf format (the MSVC runtime prints 13 digits)",
                "jitkc::formatFloat",
            )
        elif convs and in_format_scope:
            add(
                "float-text",
                no,
                "float conversion %s in a printf format" % convs[0],
                "jitkc::formatFloat / floatG",
            )
        elif in_format_scope and rel.startswith("src/") and '"' not in fmt:
            add(
                "float-text",
                no,
                "printf with a computed format",
                "a literal format, or core/float_text.h for doubles",
            )
    return findings


def scan_jkl(rel, text):
    return [
        ("gen-math", no, f"{rel}:{no}: [gen-math] {what}")
        for no, what in generation_math(text, rel.endswith(".jitkc"))
    ]


# One planted violation per rule (the self-test checks that rule fires, and no other), and code that passes.
BAD = [
    ("extension", "src/a.cpp", "int64_t r; if(__builtin_add_overflow(a, b, &r)) {}\n"),
    ("extension", "src/a.cpp", "auto x = static_cast<__int128>(i);\n"),
    ("extension", "src/a.cpp", "_Float16 h = f;\n"),
    ("extension", "src/a.cpp", 'os << (const char*[]){"a", "b"}[i];\n'),
    ("extension", "src/a.cpp", "int y = ({ int z = 1; z; });\n"),
    ("extension", "src/a.cpp", "typeof(x) y;\n"),
    ("extension", "src/a.cpp", "return ({ 1; });\n"),
    ("extension", "src/a.cpp", "__attribute__((noinline)) void f();\n"),
    ("extension", "src/a.cpp", "#define NOINL __attribute__((noinline))\n"),
    ("platform", "src/a.cpp", "#include <unistd.h>\n"),
    ("platform", "src/a.cpp", "#if defined(_WIN32)\n#include <windows.h>\n#endif\n"),
    (
        "platform",
        "src/worker/process.cpp",
        "#if defined(_WIN32)\n#include <unistd.h>\n#endif\n",
    ),
    (
        "platform",
        "src/worker/process.cpp",
        "#if !defined(_WIN32)\n#include <windows.h>\n#endif\n",
    ),
    ("platform", "src/worker/process.cpp", "pid_t p = fork();\n"),
    ("platform", "src/a.cpp", "#ifndef _WIN32\nvoid* h = dlopen(n, 0);\n#endif\n"),
    ("platform", "src/worker/process.cpp", "CloseHandle(h);\n"),
    ("platform", "src/worker/process.cpp", "int n = ::read(fd, p, 1);\n"),
    ("platform", "tools/jitkc.cpp", 'std::ifstream f("/proc/self/statm");\n'),
    ("crt", "src/a.cpp", 'std::sscanf(s, "%d", &x);\n'),
    ("crt", "src/a.cpp", "ssize_t n = 0;\n"),
    ("env", "src/a.cpp", 'const char* v = std::getenv("X");\n'),
    ("env", "tests/t.cpp", 'setenv("X", "1", 1);\n'),
    ("locale", "src/a.cpp", 'setlocale(LC_ALL, "");\n'),
    ("locale", "tools/t.cpp", 'std::locale::global(std::locale(""));\n'),
    ("path", "src/a.cpp", "auto i = p.find_last_of('/');\n"),
    ("float-text", "src/a.cpp", 'std::snprintf(b, n, "%a", d);\n'),
    ("float-text", "tests/t.cpp", 'std::printf("%s %A\\n", s, d);\n'),
    (
        "float-text",
        "src/a.cpp",
        'std::snprintf(b.data(),\n              b.size(),\n              "x=%.14g", d);\n',
    ),
    ("float-text", "tests/jkl/m.cpp", 'std::fprintf(stdout, "%-+8.3e", d);\n'),
    ("float-text", "src/a.cpp", "std::snprintf(b, n, form.c_str(), v);\n"),
    ("float-text", "src/ir/x.cpp", 'os << " " << op->floatAttr;\n'),
    ("float-text", "src/a.cpp", "os << std::setprecision(17) << v;\n"),
    ("gen-math", "std/x.lua", "local c = math.exp(2)\n"),
    ("gen-math", "std/x.lua", "local c = 3 ^ 0.5\n"),
]
GOOD = [
    (
        "src/a.cpp",
        '// __builtin_add_overflow in a comment\nconst char* s = "_Float16 in a string";\n',
    ),
    (
        "src/a.cpp",
        'auto j = R"({"x": ({1})})";\nf({1, 2});\nv.push_back({a, b});\nx = g(h({1}));\n',
    ),
    (
        "src/a.cpp",
        "#if defined(__GNUC__)\n#define NOINL __attribute__((noinline))\n#else\n#define NOINL\n#endif\n",
    ),
    (
        "src/worker/process.cpp",
        "#if defined(_WIN32)\n#include <windows.h>\nCloseHandle(h);\n#else\n#include <dlfcn.h>\n#include <sys/wait.h>\npid_t p = fork();\nint n = ::read(fd, p, 1);\n#endif\n",
    ),
    (
        "src/worker/process.cpp",
        '#ifdef __linux__\nstd::ifstream f("/proc/self/statm");\n#endif\n',
    ),
    (
        "src/a.cpp",
        'child->kill();\nw.wait();\nproc::read(x);\nint n = p.find_last_of("/\\\\");\n',
    ),
    ("src/a.cpp", 'std::snprintf(b, n, "%016llx %d %5.2s %%f %s", h, i, s, t);\n'),
    ("src/a.cpp", 'std::snprintf(b, n, d ? "\\\\%03d" : "\\\\%d", c);\n'),
    ("tests/t.cpp", 'std::printf("%.1f ms\\n", ms);\n'),
    ("src/a.cpp", "#if !defined(_WIN32)\nssize_t n = 0;\n#endif\n"),
    ("src/a.cpp", 'auto v = jitkc::getEnv("X");\nos << floatG(d, 6) << n;\n'),
    (
        "std/x.lua",
        '-- math.exp(1) and 3 ^ 0.5 in a comment\nlocal s = "math.log"\nlocal c = 2 ^ -23 + 2.0^31\nlocal e = std.math.exp2(x)\n',
    ),
]


def run_one(rel, text):
    return scan_jkl(rel, text) if rel.startswith("std/") else scan(rel, text)


def self_test():
    fails = 0
    for rule, rel, text in BAD:
        rules = {f[0] for f in run_one(rel, text)}
        if rules != {rule}:
            print(
                f"self-test FAIL: {rel} {text!r}: rules {sorted(rules)}, want [{rule!r}]"
            )
            fails += 1
    for rel, text in GOOD:
        if f := run_one(rel, text):
            print(f"self-test FAIL: {rel} {text!r} flagged: {[x[2] for x in f]}")
            fails += 1
    missing = set(RULES) - {r for r, _, _ in BAD}
    if missing:
        print(f"self-test FAIL: no planted violation for {sorted(missing)}")
        fails += 1
    print(
        f"self-test: {len(BAD)} planted violations ({len(RULES)} rules), {len(GOOD)} clean cases, {fails} failures"
    )
    return fails


def main():
    fails = self_test()
    findings = []
    files = cxx_files()
    for rel in files:
        findings += scan(rel, open(os.path.join(B, rel), encoding="utf-8").read())
    jkl = jkl_files()
    for rel in jkl:
        findings += scan_jkl(rel, open(os.path.join(B, rel), encoding="utf-8").read())
    for f in findings:
        print(f[2])
    print(
        f"scanned {len(files)} C/C++ files and {len(jkl)} std jkl files: {len(findings)} findings"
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
