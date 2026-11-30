// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * parity_stdio.h -- the stdio setup every native parity emitter's main runs
 * first.
 *
 * An emitter prints the engine's text, whose line ends are LF. The
 * differential gates hash or compare those bytes with the Python emitter's,
 * which run_emit (_emit_common.py) writes as UTF-8 with LF line ends on every
 * OS. Windows opens stdout and stderr in text mode and writes each LF as CRLF,
 * so an emitter that printed through them as they are would print different
 * bytes there than on Linux. Binary mode passes the text through unchanged.
 *
 *   Python (_emit_common.py)                          C (this file)
 *   sys.stdout.reconfigure(encoding="utf-8",   ->     rocke_parity_stdio_binary()
 *                          newline="\n")
 *
 * Header-only: the emitters are single-file programs that run_diff.py and the
 * CMake build compile against the engine alone. Library emitters reach it on
 * the include path run_diff.py gives them.
 */
#ifndef ROCKE_PARITY_STDIO_H
#define ROCKE_PARITY_STDIO_H

#include <stdio.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

/* Put stdout and stderr in binary mode, so the bytes an emitter prints are the
 * bytes the engine produced on every OS. Call it first in main, before
 * anything is written. A no-op where the C runtime does not translate line
 * ends. */
static inline void rocke_parity_stdio_binary(void)
{
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
#endif
}

#endif /* ROCKE_PARITY_STDIO_H */
