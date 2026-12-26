#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""Two-pass instruction-prefetch offset patcher.

Round 1: build with koffset=0 so the compiler emits s_prefetch_inst_pc_rel
         with placeholder operands.
Round 2: assemble the GPU .s via llvm-mc, disassemble with llvm-objdump to
         get exact hex addresses, compute correct PC-relative koffset/klength,
         then patch both the .s file and the GPU ELF inside the fat .o via
         direct binary patching (no recompilation needed, only a relink).

If the computed prefetch region has zero in-bounds cachelines, the 8-byte
s_prefetch_inst_pc_rel is replaced with 2× 4-byte s_nop 0.

Labels are discovered automatically from [ck_prefetch] / [ck_label] comments
in the generated .s assembly file — no source path needed.

Every object file of the target is processed (--jobs at a time): its GPU .s is
looked up by the source file's name, and objects whose .s carries no
[ck_prefetch] marker are left alone.  Objects the target links from OBJECT
libraries live under those libraries' directories; name them with
--object-target (repeatable).

A site is addressed by its offset from the start of its function, so a second
run over objects that are already patched (a relink) writes the same bytes.

--normalize needs no .s (and so no --save-temps, which fails on source files
whose names leave no room for the suffixes of the temporaries).  It serves the
requests of INST_PREFETCH_AHEAD, whose offsets the assembler has filled in:
every s_prefetch_inst_pc_rel of every GPU function is aligned to cache lines
and cut at the end of its function.  It takes the object files of the targets,
or with --file any object files or linked executables:
    python patch_prefetch_offset.py --normalize --file bin/tile_example_fmha_fwd

Standalone usage (runs both rounds):
    python patch_prefetch_offset.py \\
        --build-dir  /path/to/build \\
        --target     <cmake-target> \\
        --objdump-mcpu gfx1201 \\
        [--dry-run]

CMake PRE_LINK usage (round 1 already done by cmake, only patch the .o):
    python patch_prefetch_offset.py \\
        --build-dir  /path/to/build \\
        --target     <cmake-target> \\
        --objdump-mcpu gfx1201 \\
        --skip-build-round1

A target whose kernels come from an OBJECT library:
    python patch_prefetch_offset.py \\
        --build-dir  /path/to/build \\
        --target     tile_example_fmha_fwd \\
        --object-target tile_fmha_fwd_instances
"""

import argparse
import multiprocessing
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

CACHELINE_SIZE = 128  # bytes per instruction cache line
KLENGTH_SHIFT = 6
KLENGTH_MAX = 0x1F                     # lines - 1; the encoding has 5 bits
KLENGTH_MASK = KLENGTH_MAX << KLENGTH_SHIFT  # klength occupies bits [10:6] of dw0
KOFFSET_MASK = 0x00FFFFFF               # 24-bit signed PC-relative offset in dw1[23:0]
S_NOP_ENCODING = 0xBF800000             # s_nop 0 — SOPP opcode 0, simm16=0
S_PREFETCH_INST_PC_REL_DW0 = 0xF404A000 # s_prefetch_inst_pc_rel <koffset>, null, 0 (gfx12)
NOP_KLENGTH_SENTINEL = -1               # klength sentinel: replace prefetch with 2× s_nop
PLACE_MODE_DEFAULT = 0
PLACE_MODE_BLOCK_ENTRY = 1
DIR_FORWARD = "forward"
DIR_BACKWARD = "backward"

# ---------------------------------------------------------------------------
# Module-level regex patterns
# ---------------------------------------------------------------------------

# Function-header label in .s files
FUNC_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_$.]*):\s*(?:;.*)?$")

# objdump function header (e.g. "0000000000001000 <funcname>:")
OBJDUMP_FUNC_RE = re.compile(r'^[0-9a-fA-F]+ <(.+?)>:\s*$')

# objdump instruction address from trailing comment (e.g. "// 00001000: F4...")
OBJDUMP_ADDR_RE = re.compile(r'//\s*([0-9a-fA-F]+):\s+[0-9a-fA-F]')

# Block label in .s (e.g. ".LBB1_3:")
BLOCK_LABEL_RE = re.compile(r'^\.[A-Za-z_]\w*:')


# ---------------------------------------------------------------------------
# Structured types for label classification
# ---------------------------------------------------------------------------

class PrefetchSite(NamedTuple):
    """A [ck_prefetch] marker in the merged .s ↔ objdump table."""
    idx: int            # index in merged list
    direction: str      # DIR_FORWARD or DIR_BACKWARD
    offset_cl: int      # cacheline offset from target

class TargetSite(NamedTuple):
    """A [ck_label] marker (INST_PREFETCH_TARGET) in the merged table."""
    idx: int            # index in merged list
    mode: int           # PLACE_MODE_DEFAULT or PLACE_MODE_BLOCK_ENTRY


class Patch(NamedTuple):
    """What to write at one s_prefetch_inst_pc_rel site."""
    rel: int            # offset of the instruction from the first instruction of its function
    koffset: int
    klength: int        # NOP_KLENGTH_SENTINEL: the site becomes 2x s_nop


# {function: {ordinal of the [ck_prefetch] marker within the function: Patch}}
FuncPatches = dict[str, dict[int, Patch]]

ANY_PREFETCH_MARKER_RE = re.compile(r';\s*\[ck_prefetch\]')


class _Tee:
    """Write to both stdout and a log file simultaneously."""
    def __init__(self, log_path: Path):
        self._file = log_path.open("w", encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, data: str) -> int:
        self._stdout.write(data)
        self._file.write(data)
        return len(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()
        sys.stdout = self._stdout


# ---------------------------------------------------------------------------
# Instruction classification
# ---------------------------------------------------------------------------

def is_asm_instruction(line: str) -> bool:
    """Return True if the line is an instruction (not a comment/label/directive/blank)."""
    s = line.strip()
    if not s:
        return False
    if s[0] in (';', '/', '.', '#'):
        return False
    if s.split()[0].endswith(':'):
        return False
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    print(f"[run] {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode != 0:
        sys.exit(f"Command failed with exit code {result.returncode}")
    return result


def cmake_build(build_dir: Path, target: str, jobs: int) -> None:
    run(["cmake", "--build", str(build_dir), "--target", target, "-j", str(jobs), "--"], build_dir)


def is_gpu_asm(p: Path, gpu_arch: str = "") -> bool:
    n = p.name
    if "-host-" in n:
        return False
    if "-hip-" in n:
        return True
    return bool(gpu_arch) and gpu_arch in n


def index_gpu_asm_files(search_dirs: list[Path], build_dir: Path) -> dict[str, Path]:
    """Map a source file's stem to the newest GPU .s that --save-temps wrote for it.

    The compiler writes the .s into its working directory: the build root with
    Ninja, the target's binary directory with Makefiles.  The build root is
    listed, the given directories are searched recursively.
    """
    found: set[Path] = set(build_dir.glob("*.s"))
    for d in search_dirs:
        found.update(d.rglob("*.s"))
    index: dict[str, Path] = {}
    for p in sorted(found, key=lambda p: p.stat().st_mtime):
        if is_gpu_asm(p):
            # "<stem>-hip-<triple>.s", or "<stem>.cpp-hip-<triple>.<...>.s" with the linker wrapper
            stem = p.name.split("-hip-")[0]
            if Path(stem).suffix in (".cpp", ".cc", ".cxx", ".c", ".hip"):
                stem = Path(stem).stem
            index[stem] = p
    return index


def find_obj_files(build_dir: Path, targets: list[str]) -> list[Path]:
    """Find the object files of the given CMake targets.

    Uses ``**`` under ``{target}.dir/`` so that multi-config generators
    (e.g. Ninja Multi-Config, Visual Studio) whose object files live in a
    config subdirectory like ``{target}.dir/Release/`` are also found.
    """
    objs: list[Path] = []
    for target in targets:
        found = sorted(build_dir.rglob(f"{target}.dir/**/*.o"))
        if not found:
            sys.exit(
                f"No .o file found under '*/{target}.dir/' in {build_dir}.\n"
                "Check that the target was built before running the patch script."
            )
        objs.extend(found)
    return objs


def run_objdump(objdump_path: str, mcpu: str, obj_path: Path) -> str:
    cmd = [objdump_path, f"--mcpu={mcpu}", "-d", str(obj_path)]
    print(f"[run] {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode != 0:
        sys.exit(f"objdump failed:\n{result.stderr}")
    return result.stdout


def detect_mcpu_from_asm(asm_text: str) -> str:
    """Extract the GPU architecture from .amdgcn_target directive in the .s file.

    Looks for lines like:  .amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
                      or:  .amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx1250"
    Returns the gfx* portion (e.g. "gfx1201") or empty string if not found.
    """
    m = re.search(r'\.amdgcn_target\s+"[^"]*-(gfx[0-9a-zA-Z]+)"', asm_text)
    return m.group(1) if m else ""


# ---------------------------------------------------------------------------
# Label discovery from .s
# ---------------------------------------------------------------------------

def find_prefetch_labels_from_asm(asm_text: str) -> list[str]:
    """Return unique label names from [ck_prefetch] comments in the .s file."""
    label_re = re.compile(r';\s*\[ck_prefetch\].*\bname\s*=\s*(\w+)')
    seen: dict[str, None] = {}
    for line in asm_text.splitlines():
        m = label_re.search(line)
        if m:
            seen.setdefault(m.group(1), None)
    return list(seen.keys())


# ---------------------------------------------------------------------------
# Assembly / objdump helpers
# ---------------------------------------------------------------------------

def assemble_gpu_asm(asm_file: Path, mcpu: str, objdump_path: str) -> Path:
    """Assemble GPU .s → temp .o via llvm-mc.  Returns path (caller deletes)."""
    llvm_mc = str(Path(objdump_path).parent / "llvm-mc")
    out_obj = asm_file.with_suffix(".ck_tmp_patching.o")
    run([llvm_mc, f"--mcpu={mcpu}", "--triple=amdgcn-amd-amdhsa",
         "--filetype=obj", "-o", str(out_obj), str(asm_file)], asm_file.parent)
    return out_obj


def parse_objdump_functions(objdump_text: str) -> dict[str, list[tuple[int, str]]]:
    """Parse llvm-objdump -d output into per-function (addr, instr_text) lists."""
    instr_re = re.compile(r'^\t(.+?)//\s*([0-9a-fA-F]+):\s+[0-9a-fA-F]')

    result: dict[str, list[tuple[int, str]]] = {}
    cur_name: str | None = None
    cur_entries: list[tuple[int, str]] = []

    for line in objdump_text.splitlines():
        m = OBJDUMP_FUNC_RE.match(line)
        if m:
            if cur_name is not None:
                result[cur_name] = cur_entries
            cur_name = m.group(1)
            cur_entries = []
        elif cur_name is not None:
            m2 = instr_re.match(line)
            if m2:
                cur_entries.append((int(m2.group(2), 16), m2.group(1).strip()))

    if cur_name is not None:
        result[cur_name] = cur_entries
    return result


def split_functions(asm_text: str) -> list[tuple[str, list[str]]]:
    """Split the .s file into per-function blocks."""
    blocks: list[tuple[str, list[str]]] = []
    current_name = "<top>"
    current_lines: list[str] = []
    for line in asm_text.splitlines():
        m = FUNC_LABEL_RE.match(line)
        if m:
            if current_lines:
                blocks.append((current_name, current_lines))
            current_name = m.group(1)
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        blocks.append((current_name, current_lines))
    return blocks


# ---------------------------------------------------------------------------
# Merge .s ↔ objdump and compute koffsets
# ---------------------------------------------------------------------------

def _merge_s_and_objdump(s_lines: list[str],
                          obj_entries: list[tuple[int, str]]) -> list[tuple[int | None, str]]:
    """Pair each .s instruction with its objdump entry by mnemonic matching.

    For each .s instruction we scan forward in objdump entries (up to
    MAX_LOOKAHEAD) to find a matching mnemonic.  This self-corrects drift
    from assembler-inserted NOPs or classifier mismatches.

    .p2align directives advance obj_idx to the next aligned entry.
    Comment/directive/label lines get addr=None.
    """
    MAX_LOOKAHEAD = 32
    p2align_re = re.compile(r'\.p2align\s+(\d+)')
    merged: list[tuple[int | None, str]] = []
    obj_idx = 0
    for line in s_lines:
        m = p2align_re.search(line)
        if m:
            if obj_idx < len(obj_entries):
                align = 1 << int(m.group(1))
                while obj_idx < len(obj_entries) and (obj_entries[obj_idx][0] % align) != 0:
                    obj_idx += 1
            merged.append((None, line))
            continue
        if is_asm_instruction(line):
            if obj_idx < len(obj_entries):
                s_mnem = line.strip().split()[0].lower()
                for scan in range(obj_idx, min(obj_idx + MAX_LOOKAHEAD, len(obj_entries))):
                    if obj_entries[scan][1].split()[0].lower() == s_mnem:
                        obj_idx = scan
                        break
                addr = obj_entries[obj_idx][0]
                obj_idx += 1
            else:
                addr = None
            merged.append((addr, line))
        else:
            merged.append((None, line))
    return merged


def _merge_all_functions(asm_text: str, objdump_text: str,
                         dump_dir: Path | None = None
                         ) -> dict[str, list[tuple[int | None, str]]]:
    """Merge .s ↔ objdump once per function.  Returns {funcname: merged_list}.
    Optionally dumps one file per function (not per label)."""
    s_blocks = split_functions(asm_text)
    obj_funcs = parse_objdump_functions(objdump_text)
    merged_funcs: dict[str, list[tuple[int | None, str]]] = {}

    for name, s_lines in s_blocks:
        if name not in obj_funcs:
            continue
        merged = _merge_s_and_objdump(s_lines, obj_funcs[name])
        merged_funcs[name] = merged

        if dump_dir is not None:
            safe = re.sub(r'[^A-Za-z0-9_]', '_', name)[:80]
            dump_path = dump_dir / f"merged_{safe}.txt"
            with dump_path.open('w', encoding='utf-8') as fh:
                for idx, (addr, line) in enumerate(merged):
                    addr_str = f'0x{addr:08x}' if addr is not None else '          '
                    fh.write(f'[{idx:5d}] {addr_str}  {line.rstrip()}\n')
            print(f"[dump] Merged table written to {dump_path}")

    return merged_funcs


def _resolve_target_address(
    merged: list[tuple[int | None, str]],
    tgt_idx: int,
    tgt_mode: int,
    name: str,
) -> int | None:
    """Resolve the target address for a prefetch's INST_PREFETCH_TARGET marker.

    BLOCK_ENTRY mode (1): scan backward for the nearest block label, then
    use the first instruction after it.
    DEFAULT mode (0): use the first instruction after the [ck_label] comment.
    """
    if tgt_mode == PLACE_MODE_BLOCK_ENTRY:
        block_idx: int | None = None
        for k in range(tgt_idx - 1, -1, -1):
            if BLOCK_LABEL_RE.match(merged[k][1].strip()):
                block_idx = k
                break

        scan_from = block_idx if block_idx is not None else tgt_idx
        target: int | None = None
        for k in range(scan_from + 1, len(merged)):
            if merged[k][0] is not None:
                target = merged[k][0]
                break

        if block_idx is not None and target is not None:
            orig_target: int | None = None
            for k in range(tgt_idx + 1, len(merged)):
                if merged[k][0] is not None:
                    orig_target = merged[k][0]
                    break
            if orig_target is not None and target != orig_target:
                print(f"[adjust] {name[:60]!r}: BLOCK_ENTRY mode — "
                      f"block label at merged[{block_idx}] "
                      f"→ target 0x{target:x} (was 0x{orig_target:x}, "
                      f"saved {orig_target - target}B)")
        return target

    # DEFAULT mode (mode=0): first instruction after [ck_label].
    for k in range(tgt_idx + 1, len(merged)):
        if merged[k][0] is not None:
            return merged[k][0]
    return None


def _clamp_prefetch_region(
    name: str,
    pair_idx: int,
    pc_next: int,
    target: int,
    orig_klength: int,
    direction: str,
    offset_cl: int,
    func_end: int,
) -> tuple[int, int] | None:
    """Compute (koffset, klength) for one prefetch pair with OOB clamping.

    *klength* may be ``NOP_KLENGTH_SENTINEL`` if the prefetch is entirely
    out of bounds.  Returns ``None`` if the pair should be skipped entirely
    (e.g. negative forward koffset).
    """
    target_aligned = target & ~(CACHELINE_SIZE - 1)
    offset_bytes = offset_cl * CACHELINE_SIZE
    klength = orig_klength

    if direction == DIR_BACKWARD:
        region_end = target_aligned + CACHELINE_SIZE + offset_bytes
        region_start = region_end - (klength + 1) * CACHELINE_SIZE

        min_base = (pc_next & ~(CACHELINE_SIZE - 1)) + CACHELINE_SIZE
        if region_start < min_base:
            region_start = min_base
            usable = (region_end - region_start) // CACHELINE_SIZE
            if usable <= 0:
                klength = NOP_KLENGTH_SENTINEL
                print(f"[nop] {name[:60]!r}: backward prefetch fully OOB "
                      f"(min_base 0x{min_base:x} >= region_end 0x{region_end:x}), "
                      f"replacing with 2× s_nop")
            else:
                klength = usable - 1
                print(f"[clamp] {name[:60]!r}: backward start clamped "
                      f"(first cacheline after pc_next: 0x{min_base:x}), "
                      f"klength {orig_klength} → {klength}")

        if klength == NOP_KLENGTH_SENTINEL:
            print(f"[debug]   func={name[:60]!r}  pair {pair_idx}:  "
                  f"pc_next=0x{pc_next:x}  dir=backward  → NOP (0 cachelines in bounds)")
            return (0, NOP_KLENGTH_SENTINEL)

        prefetch_base = region_start
        koffset = prefetch_base - pc_next
        print(f"[debug]   func={name[:60]!r}  pair {pair_idx}:  "
              f"pc_next=0x{pc_next:x}  target=0x{target:x}  dir=backward  "
              f"offset={offset_cl}cl  prefetch_base=0x{prefetch_base:x}  "
              f"koffset=0x{koffset:x} ({koffset}B)  klength={klength}  "
              f"region=[0x{region_start:x}, 0x{region_end:x}) "
              f"({(region_end - region_start)}B = {klength + 1} cachelines)")
        return (koffset, klength)

    # ── Forward direction ────────────────────────────────────────────────
    prefetch_base = target_aligned + offset_bytes
    koffset = prefetch_base - pc_next
    # A target in the cache line of pc_next aligns down to a base just ahead of it.
    if koffset <= -CACHELINE_SIZE:
        print(f"[warn] {name[:60]!r}: negative koffset — target before prefetch, skipping")
        return None
    region_end = prefetch_base + (klength + 1) * CACHELINE_SIZE
    if region_end > func_end:
        needed = max(0, (func_end - prefetch_base + CACHELINE_SIZE - 1) // CACHELINE_SIZE)
        if needed == 0:
            klength = NOP_KLENGTH_SENTINEL
            print(f"[nop] {name[:60]!r}: forward prefetch fully OOB "
                  f"(prefetch_base 0x{prefetch_base:x} >= func_end 0x{func_end:x}), "
                  f"replacing with 2× s_nop")
        else:
            klength = needed - 1
            region_end = prefetch_base + (klength + 1) * CACHELINE_SIZE
            print(f"[clamp] {name[:60]!r}: forward end clamped "
                  f"(func_end 0x{func_end:x}), klength {orig_klength} → {klength}")

    if klength == NOP_KLENGTH_SENTINEL:
        print(f"[debug]   func={name[:60]!r}  pair {pair_idx}:  "
              f"pc_next=0x{pc_next:x}  dir=forward  → NOP (0 cachelines in bounds)")
    else:
        region_start = prefetch_base
        print(f"[debug]   func={name[:60]!r}  pair {pair_idx}:  "
              f"pc_next=0x{pc_next:x}  target=0x{target:x}  dir=forward  "
              f"offset={offset_cl}cl  "
              f"koffset=0x{koffset:x} ({koffset}B)  klength={klength}  "
              f"region=[0x{region_start:x}, 0x{region_end:x}) "
              f"({(region_end - region_start)}B = {klength + 1} cachelines)")
    return (koffset, klength)


def find_best_koffset_hybrid(merged_funcs: dict[str, list[tuple[int | None, str]]],
                             label: str) -> FuncPatches:
    """Compute the Patch of every INST_PREFETCH site of the given label.

    Returns {funcname: {marker ordinal: Patch}} for each function containing
    the label.  klength is clamped so the prefetch does not extend past the end
    of the function; if no cachelines are in bounds, klength is set to
    NOP_KLENGTH_SENTINEL and the prefetch will be replaced with 2x s_nop.  A
    site that an earlier run turned into s_nop stays one.
    """
    # [ck_prefetch] marks INST_PREFETCH sites, [ck_label] marks INST_PREFETCH_TARGET targets.
    prefetch_re = re.compile(rf";\s*\[ck_prefetch\].*\bname\s*=\s*{re.escape(label)}\b")
    target_re   = re.compile(rf";\s*\[ck_label\].*\bname\s*=\s*{re.escape(label)}\b")
    either_re   = re.compile(rf";\s*(?:\[ck_label\]|\[ck_prefetch\]).*\bname\s*=\s*{re.escape(label)}\b")
    klength_re  = re.compile(r's_prefetch_inst_pc_rel\s+\S+\s*,\s*\S+\s*,\s*(\d+)')
    mode_re     = re.compile(r'\bmode\s*=\s*(\d+)')
    dir_re      = re.compile(r'\bdir\s*=\s*(\w+)')
    offset_re   = re.compile(r'\boffset\s*=\s*(-?\d+)')

    results: FuncPatches = {}

    for name, merged in merged_funcs.items():
        if not any(either_re.search(line) for _, line in merged):
            continue

        # Determine function end address (for OOB clamping).
        func_end: int = 0
        for addr, _ in reversed(merged):
            if addr is not None:
                func_end = addr + 8  # conservative: largest instruction is 8 bytes
                break
        func_start = next((addr for addr, _ in merged if addr is not None), None)
        if func_start is None:
            continue

        # Ordinal of every [ck_prefetch] marker of the function, whatever its label.
        ordinal_of = {idx: n for n, idx in enumerate(
            i for i, (_a, line) in enumerate(merged) if ANY_PREFETCH_MARKER_RE.search(line))}

        # Classify markers from .s comments.
        prefetch_sites: list[PrefetchSite] = []
        target_sites: list[TargetSite] = []
        for idx, (_addr, line) in enumerate(merged):
            if prefetch_re.search(line):
                m_dir = dir_re.search(line)
                m_off = offset_re.search(line)
                prefetch_sites.append(PrefetchSite(
                    idx=idx,
                    direction=m_dir.group(1) if m_dir else DIR_FORWARD,
                    offset_cl=int(m_off.group(1)) if m_off else 0,
                ))
            elif target_re.search(line):
                m_mode = mode_re.search(line)
                target_sites.append(TargetSite(
                    idx=idx,
                    mode=int(m_mode.group(1)) if m_mode else PLACE_MODE_DEFAULT,
                ))

        patches: dict[int, Patch] = {}

        for pf in prefetch_sites:
            # The instruction the marker stands in front of.
            pf_instr_idx: int | None = None
            for j in range(pf.idx + 1, len(merged)):
                if merged[j][0] is not None:
                    pf_instr_idx = j
                    break
            if pf_instr_idx is None:
                print(f"[warn] {name[:60]!r}: no instruction behind the prefetch marker at "
                      f"merged[{pf.idx}], skipping")
                continue
            rel = merged[pf_instr_idx][0] - func_start
            instr = merged[pf_instr_idx][1]

            if instr.split()[0] == 's_nop':
                print(f"[nop] {name[:60]!r}: prefetch at +0x{rel:x} is s_nop already")
                patches[ordinal_of[pf.idx]] = Patch(rel, 0, NOP_KLENGTH_SENTINEL)
                continue
            if 's_prefetch_inst_pc_rel' not in instr:
                print(f"[warn] {name[:60]!r}: {instr.strip()!r} behind the prefetch marker at "
                      f"merged[{pf.idx}], skipping")
                continue

            orig_klength = 3  # default
            m_kl = klength_re.search(instr)
            if m_kl:
                orig_klength = int(m_kl.group(1))

            # pc_next = address of the instruction after s_prefetch_inst_pc_rel.
            pc_next: int | None = None
            for k in range(pf_instr_idx + 1, len(merged)):
                if merged[k][0] is not None:
                    pc_next = merged[k][0]
                    break

            if pc_next is None:
                print(f"[warn] {name[:60]!r}: no pc_next for prefetch at merged[{pf.idx}], skipping")
                continue

            # Find the nearest INST_PREFETCH_TARGET after this INST_PREFETCH.
            tgt: TargetSite | None = None
            for t in target_sites:
                if t.idx > pf.idx:
                    tgt = t
                    break

            if tgt is None:
                # Unpaired prefetch — treat as forward with target=pc_next.
                print(f"[warn] {name[:60]!r}: unpaired prefetch label at merged[{pf.idx}] — "
                      f"using koffset=0, clamping klength")
                result = _clamp_prefetch_region(
                    name, len(patches), pc_next, pc_next, orig_klength,
                    DIR_FORWARD, 0, func_end)
                if result is not None:
                    patches[ordinal_of[pf.idx]] = Patch(rel, *result)
                continue

            target = _resolve_target_address(merged, tgt.idx, tgt.mode, name)
            if target is None:
                print(f"[warn] {name[:60]!r}: no target address for label at merged[{tgt.idx}]")
                continue

            result = _clamp_prefetch_region(
                name, len(patches), pc_next, target, orig_klength,
                pf.direction, pf.offset_cl, func_end)
            if result is not None:
                patches[ordinal_of[pf.idx]] = Patch(rel, *result)

        if patches:
            results[name] = patches

    if not results:
        print(f"[skip] Label '{label}' not found in any matching function block.")
    else:
        total = sum(len(v) for v in results.values())
        print(f"[offsets] {len(results)} function(s), {total} site(s) with koffset for '{label}'.")
    return results


# ---------------------------------------------------------------------------
# Patching
# ---------------------------------------------------------------------------

def patch_asm_s(asm_file: Path, func_patches: FuncPatches) -> bool:
    """Patch s_prefetch_inst_pc_rel koffset and klength operands in the .s file.
    Returns True if any change was made."""
    prefetch_re = re.compile(
        r'(s_prefetch_inst_pc_rel\s+)(?:-?0x[0-9a-fA-F]+|-?\d+)'
        r'(\s*,\s*null\s*,\s*)(?:\d+)')

    # Full-line regex to capture indentation and the entire prefetch instruction
    # (used for NOP replacement).
    prefetch_full_re = re.compile(
        r'^(\s*)s_prefetch_inst_pc_rel\s+\S+\s*,\s*\S+\s*,\s*\d+(.*)$')

    text = asm_file.read_text(encoding="utf-8", errors="replace")
    out_lines: list[str] = []
    current_func = "<top>"
    n_markers = 0                 # [ck_prefetch] markers seen in current_func
    pending: Patch | None = None  # patch of the marker whose instruction comes next
    n_patched = 0
    n_nopped = 0

    for line in text.splitlines(keepends=True):
        m = FUNC_LABEL_RE.match(line.rstrip())
        if m:
            current_func = m.group(1)
            n_markers = 0
            pending = None
        if ANY_PREFETCH_MARKER_RE.search(line):
            pending = func_patches.get(current_func, {}).get(n_markers)
            n_markers += 1
        elif pending is not None and is_asm_instruction(line):
            patch, pending = pending, None
            if patch.klength == NOP_KLENGTH_SENTINEL:
                # Replace 8-byte prefetch with 2x 4-byte s_nop 0
                m_full = prefetch_full_re.match(line.rstrip('\n\r'))
                if m_full:
                    indent = m_full.group(1)
                    trailing = m_full.group(2)  # e.g. comment
                    eol = line[len(line.rstrip('\n\r')):]  # preserve \n
                    print(f"[patch-s] {current_func[:60]}: prefetch[{n_markers - 1}] -> "
                          f"2x s_nop 0 (OOB)")
                    n_nopped += 1
                    n_patched += 1
                    out_lines.append(f"{indent}s_nop 0{trailing}{eol}"
                                     f"{indent}s_nop 0{eol}")
                    continue
            else:
                koffset_str = hex(patch.koffset)
                new_line, n = prefetch_re.subn(
                    rf'\g<1>{koffset_str}\g<2>{patch.klength}', line)
                if n:
                    print(f"[patch-s] {current_func[:60]}: prefetch[{n_markers - 1}] -> "
                          f"koffset={koffset_str} klength={patch.klength}")
                    n_patched += n
                    out_lines.append(new_line)
                    continue
        out_lines.append(line)

    new_text = ''.join(out_lines)
    print(f"[patch-s] {n_patched} operand(s) patched ({n_nopped} replaced with NOPs).")
    if new_text == text:
        print("[patch-s] No change.")
        return False
    asm_file.write_text(new_text, encoding="utf-8")
    print(f"[patch-s] Written: {asm_file}")
    return True


# ---------------------------------------------------------------------------
# ELF / fatbin helpers
# ---------------------------------------------------------------------------

def _find_elf_text_section(data: bytes | bytearray, base: int = 0) -> tuple[int, int, int] | None:
    """Find .text section in an ELF image starting at data[base:].
    Returns (file_offset_from_base, size, vaddr) or None."""
    import struct as _s
    d = data[base:]
    if len(d) < 64 or d[:4] != b'\x7fELF':
        return None
    ei_class, ei_data = d[4], d[5]
    endian = '<' if ei_data == 1 else '>'
    try:
        if ei_class == 2:
            e_shoff,     = _s.unpack_from(f'{endian}Q', d, 40)
            e_shentsize, = _s.unpack_from(f'{endian}H', d, 58)
            e_shnum,     = _s.unpack_from(f'{endian}H', d, 60)
            e_shstrndx,  = _s.unpack_from(f'{endian}H', d, 62)
            addr_in_shdr, off_in_shdr, sz_in_shdr = 16, 24, 32
            addr_fmt, off_fmt, sz_fmt = f'{endian}Q', f'{endian}Q', f'{endian}Q'
        else:
            e_shoff,     = _s.unpack_from(f'{endian}I', d, 32)
            e_shentsize, = _s.unpack_from(f'{endian}H', d, 46)
            e_shnum,     = _s.unpack_from(f'{endian}H', d, 48)
            e_shstrndx,  = _s.unpack_from(f'{endian}H', d, 50)
            addr_in_shdr, off_in_shdr, sz_in_shdr = 12, 16, 20
            addr_fmt, off_fmt, sz_fmt = f'{endian}I', f'{endian}I', f'{endian}I'

        shstr_sh = e_shoff + e_shstrndx * e_shentsize
        shstr_off, = _s.unpack_from(off_fmt, d, shstr_sh + off_in_shdr)

        for i in range(e_shnum):
            sh = e_shoff + i * e_shentsize
            name_idx, = _s.unpack_from(f'{endian}I', d, sh)
            ns = shstr_off + name_idx
            ne = d.index(b'\x00', ns)
            if d[ns:ne] == b'.text':
                sec_addr, = _s.unpack_from(addr_fmt, d, sh + addr_in_shdr)
                sec_off,  = _s.unpack_from(off_fmt,  d, sh + off_in_shdr)
                sec_sz,   = _s.unpack_from(sz_fmt,   d, sh + sz_in_shdr)
                return (sec_off, sec_sz, sec_addr)
    except (_s.error, ValueError):
        pass
    return None


def _find_gpu_bundle(data: bytes | bytearray, tag: str = "fatbin"
                     ) -> tuple[int, int, int, str] | None:
    """Locate the GPU bundle in a fat .o / fatbin.

    Returns (magic_idx, gpu_off, gpu_sz, gpu_triple) or None.
    *gpu_off* is relative to *magic_idx* (the absolute start of the GPU ELF
    in *data* is ``magic_idx + gpu_off``).
    """
    import struct as _s
    MAGIC = b'__CLANG_OFFLOAD_BUNDLE__'
    magic_idx = data.find(MAGIC)
    if magic_idx < 0:
        print(f"[{tag}] __CLANG_OFFLOAD_BUNDLE__ magic not found")
        return None

    hdr = magic_idx + len(MAGIC)
    if hdr + 8 > len(data):
        print(f"[{tag}] Truncated fatbin header")
        return None

    num_bundles, = _s.unpack_from('<Q', data, hdr)
    cur = hdr + 8
    gpu_off = gpu_sz = 0
    gpu_triple = ""

    for _ in range(num_bundles):
        if cur + 24 > len(data):
            break
        off, sz, triple_sz = _s.unpack_from('<QQQ', data, cur)
        cur += 24
        if triple_sz == 0 or triple_sz > 512 or cur + triple_sz > len(data):
            break
        triple = data[cur:cur + triple_sz].decode('utf-8', errors='replace')
        cur += triple_sz
        if 'amdgcn' in triple or (triple.startswith('hip') and 'host' not in triple):
            gpu_off, gpu_sz, gpu_triple = off, sz, triple

    if not gpu_triple:
        print(f"[{tag}] No GPU entry found in fatbin header")
        return None
    return (magic_idx, gpu_off, gpu_sz, gpu_triple)


def _objdump_gpu_elf(data: bytes | bytearray, abs_gpu_start: int, gpu_sz: int,
                     mcpu: str, objdump_path: str, tmp_path: Path,
                     tag: str = "fatbin") -> str | None:
    """Extract the GPU ELF from *data*, run objdump -d, return the text or None."""
    try:
        tmp_path.write_bytes(bytes(data[abs_gpu_start:abs_gpu_start + gpu_sz]))
        result = subprocess.run(
            [objdump_path, f"--mcpu={mcpu}", "-d", str(tmp_path)],
            text=True, capture_output=True,
        )
        if result.returncode != 0:
            print(f"[{tag}] objdump on GPU ELF failed: {result.stderr[:200]}")
            return None
        return result.stdout
    finally:
        tmp_path.unlink(missing_ok=True)


def _patch_one_prefetch(fat_data: bytearray, instr_pos: int, instr_va: int,
                        idx: int, new_koffset: int, new_klength: int) -> None:
    """Patch a single s_prefetch_inst_pc_rel at *instr_pos* in *fat_data*.

    If *new_klength* is NOP_KLENGTH_SENTINEL, replaces the 8-byte instruction
    with 2× s_nop 0.  Otherwise patches koffset (dw1[23:0]) and klength
    (dw0[10:6]) in place.
    """
    import struct as _struct

    old_dw0 = _struct.unpack_from('<I', fat_data, instr_pos)[0]
    old_dw1 = _struct.unpack_from('<I', fat_data, instr_pos + 4)[0]
    raw_before = fat_data[instr_pos:instr_pos + 8]
    print(f"[patch-obj] VA 0x{instr_va:x}: BEFORE  "
          f"dw0=0x{old_dw0:08x} dw1=0x{old_dw1:08x}  "
          f"raw={raw_before.hex()}  "
          f"klength_bits10_6={(old_dw0 >> KLENGTH_SHIFT) & KLENGTH_MAX}")

    if new_klength == NOP_KLENGTH_SENTINEL:
        _struct.pack_into('<I', fat_data, instr_pos, S_NOP_ENCODING)
        _struct.pack_into('<I', fat_data, instr_pos + 4, S_NOP_ENCODING)
        raw_after = fat_data[instr_pos:instr_pos + 8]
        print(f"[patch-obj] VA 0x{instr_va:x}: AFTER   "
              f"2× s_nop 0 (0x{S_NOP_ENCODING:08x})  "
              f"raw={raw_after.hex()}")
        print(f"[patch-obj] VA 0x{instr_va:x}: prefetch[{idx}] → "
              f"2× s_nop 0 (OOB)")
    else:
        first_dword = _struct.unpack_from('<I', fat_data, instr_pos)[0]
        if not 0 <= new_klength <= KLENGTH_MAX:
            raise ValueError(f"klength {new_klength} at VA 0x{instr_va:x}: a request holds at most "
                             f"{KLENGTH_MAX + 1} lines")
        first_dword = (first_dword & ~KLENGTH_MASK) | (new_klength << KLENGTH_SHIFT)
        _struct.pack_into('<I', fat_data, instr_pos, first_dword)
        second_dword = _struct.unpack_from('<I', fat_data, instr_pos + 4)[0]
        second_dword = (second_dword & ~KOFFSET_MASK) | (new_koffset & KOFFSET_MASK)
        _struct.pack_into('<I', fat_data, instr_pos + 4, second_dword)
        raw_after = fat_data[instr_pos:instr_pos + 8]
        new_dw0 = _struct.unpack_from('<I', fat_data, instr_pos)[0]
        new_dw1 = _struct.unpack_from('<I', fat_data, instr_pos + 4)[0]
        print(f"[patch-obj] VA 0x{instr_va:x}: AFTER   "
              f"dw0=0x{new_dw0:08x} dw1=0x{new_dw1:08x}  "
              f"raw={raw_after.hex()}  "
              f"klength_bits10_6={(new_dw0 >> KLENGTH_SHIFT) & KLENGTH_MAX}")
        print(f"[patch-obj] VA 0x{instr_va:x}: prefetch[{idx}] → "
              f"koffset={hex(new_koffset)} klength={new_klength}")


def _is_nop_pair(data: bytes | bytearray, pos: int) -> bool:
    import struct as _struct
    return _struct.unpack_from('<II', data, pos) == (S_NOP_ENCODING, S_NOP_ENCODING)


def replace_gpu_in_fatobj(fat_obj: Path, mcpu: str, objdump_path: str,
                          func_patches: FuncPatches) -> bool:
    """Patch s_prefetch_inst_pc_rel koffsets and klengths directly in the GPU ELF
    embedded in the fat .o via direct binary patching.  Returns True on success."""

    fat_data = bytearray(fat_obj.read_bytes())
    bundle = _find_gpu_bundle(fat_data, tag="patch-obj")
    if bundle is None:
        return False
    magic_idx, gpu_off, gpu_sz, gpu_triple = bundle
    abs_gpu_start = magic_idx + gpu_off
    print(f"[patch-obj] GPU bundle: '{gpu_triple}'  abs=0x{abs_gpu_start:x}  size={gpu_sz}")

    if fat_data[abs_gpu_start:abs_gpu_start + 4] != b'\x7fELF':
        print("[patch-obj] GPU data does not start with ELF magic")
        return False

    text_info = _find_elf_text_section(fat_data, abs_gpu_start)
    if text_info is None:
        print("[patch-obj] Cannot find .text in GPU ELF")
        return False
    text_foff, text_sz, text_va = text_info
    print(f"[patch-obj] .text: foff=0x{text_foff:x}  size={text_sz}  va=0x{text_va:x}")

    objdump_text = _objdump_gpu_elf(fat_data, abs_gpu_start, gpu_sz, mcpu, objdump_path,
                                     fat_obj.with_suffix(".ck_gpu_elf_tmp"), tag="patch-obj")
    if objdump_text is None:
        return False
    obj_funcs = parse_objdump_functions(objdump_text)

    n_patched = 0
    for fname, patches in func_patches.items():
        entries = obj_funcs.get(fname)
        if not entries:
            print(f"[patch-obj] {fname[:60]}: not in the GPU ELF")
            return False
        func_va = entries[0][0]
        instr_at = dict(entries)
        for idx, patch in sorted(patches.items()):
            instr_va = func_va + patch.rel
            instr_pos = abs_gpu_start + text_foff + (instr_va - text_va)
            instr = instr_at.get(instr_va, "")
            if patch.klength == NOP_KLENGTH_SENTINEL and _is_nop_pair(fat_data, instr_pos):
                print(f"[patch-obj] VA 0x{instr_va:x}: prefetch[{idx}] is 2x s_nop 0 already")
            elif 's_prefetch_inst_pc_rel' in instr:
                _patch_one_prefetch(fat_data, instr_pos, instr_va, idx,
                                    patch.koffset, patch.klength)
            else:
                # The .s and the object disagree on the function's layout.
                print(f"[patch-obj] {fname[:60]}: prefetch[{idx}] expected at VA "
                      f"0x{instr_va:x}, found {instr!r}")
                return False
            n_patched += 1

    if n_patched == 0:
        print("[patch-obj] No s_prefetch_inst_pc_rel found to patch")
        return False

    fat_obj.write_bytes(bytes(fat_data))
    # Sanity check: re-read and verify the write persisted
    import hashlib
    written_hash = hashlib.md5(fat_obj.read_bytes()).hexdigest()
    expected_hash = hashlib.md5(bytes(fat_data)).hexdigest()
    if written_hash != expected_hash:
        print(f"[patch-obj] WARNING: write verification failed! "
              f"expected={expected_hash} written={written_hash}")
    print(f"[patch-obj] Patched {n_patched} instruction(s) in {fat_obj.name}  "
          f"md5={written_hash}")
    return True


def verify_patched_obj(fat_obj: Path, mcpu: str, objdump_path: str,
                       func_patches: FuncPatches) -> bool:
    """Verify patched s_prefetch_inst_pc_rel koffsets and klengths.  Returns True if all match.

    For NOP-replaced entries (klength == NOP_KLENGTH_SENTINEL), verification
    checks that the raw bytes at the site are 2x s_nop encoding.
    """
    data = fat_obj.read_bytes()
    bundle = _find_gpu_bundle(data, tag="verify")
    if bundle is None:
        return False
    magic_idx, gpu_off, gpu_sz, _ = bundle
    abs_start = magic_idx + gpu_off

    text_info = _find_elf_text_section(data, abs_start)
    if text_info is None:
        print("[verify] Cannot find .text in GPU ELF")
        return False
    text_foff, _text_sz, text_va = text_info

    objdump_text = _objdump_gpu_elf(data, abs_start, gpu_sz, mcpu, objdump_path,
                                     fat_obj.with_suffix(".ck_verify_tmp"), tag="verify")
    if objdump_text is None:
        return False
    obj_funcs = parse_objdump_functions(objdump_text)

    prefetch_re = re.compile(
        r's_prefetch_inst_pc_rel\s+(-?0x[0-9a-fA-F]+|-?\d+)\s*,\s*\S+\s*,\s*(\d+)')
    ok = True
    checked = 0

    for fname, patches in func_patches.items():
        entries = obj_funcs.get(fname)
        if not entries:
            print(f"[verify] MISSING: {fname[:60]} not in the GPU ELF")
            ok = False
            continue
        func_va = entries[0][0]
        instr_at = dict(entries)
        for idx, patch in sorted(patches.items()):
            instr_va = func_va + patch.rel
            checked += 1
            if patch.klength == NOP_KLENGTH_SENTINEL:
                good = _is_nop_pair(data, abs_start + text_foff + (instr_va - text_va))
                print(f"[verify] {'OK' if good else 'MISMATCH'}: {fname[:60]}  prefetch[{idx}]  "
                      f"VA 0x{instr_va:x} -> 2x s_nop")
            else:
                m2 = prefetch_re.search(instr_at.get(instr_va, ""))
                actual = (int(m2.group(1), 0) & KOFFSET_MASK, int(m2.group(2))) if m2 else None
                good = actual == (patch.koffset & KOFFSET_MASK, patch.klength)
                print(f"[verify] {'OK' if good else 'MISMATCH'}: {fname[:60]}  prefetch[{idx}]  "
                      f"VA 0x{instr_va:x}  exp koffset={hex(patch.koffset)} "
                      f"klength={patch.klength}  act={instr_at.get(instr_va, '<none>')!r}")
            ok = ok and good

    if checked == 0:
        print("[verify] WARNING: no instructions found to verify")
        return False

    print(f"[verify] Checked {checked} instruction(s): {'ALL OK' if ok else 'FAILURES FOUND'}")
    return ok


# ---------------------------------------------------------------------------
# --normalize: requests whose offsets the assembler filled in
# ---------------------------------------------------------------------------

def _iter_gpu_elfs(data: bytes | bytearray):
    """Yield (absolute offset, size) of every GPU ELF of every offload bundle in *data*.

    An object file holds one bundle, a linked executable one per translation unit.
    A GPU entry that is no ELF (bitcode) and a compressed bundle (--offload-compress)
    cannot be checked: ValueError.
    """
    import struct as _s
    MAGIC = b'__CLANG_OFFLOAD_BUNDLE__'
    # Compressed bundle header: "CCOB", u16 version, u16 method (zlib 0, zstd 1).
    ccob = data.find(b'CCOB')
    while ccob >= 0:
        if len(data) >= ccob + 8:
            version, method = _s.unpack_from('<HH', data, ccob + 4)
            if 1 <= version <= 3 and method <= 1:
                raise ValueError("compressed offload bundle: build without --offload-compress")
        ccob = data.find(b'CCOB', ccob + 4)
    magic_idx = data.find(MAGIC)
    while magic_idx >= 0:
        cur = magic_idx + len(MAGIC)
        num_bundles, = _s.unpack_from('<Q', data, cur)
        cur += 8
        for _ in range(num_bundles):
            off, sz, triple_sz = _s.unpack_from('<QQQ', data, cur)
            cur += 24
            triple = bytes(data[cur:cur + triple_sz]).decode('utf-8', errors='replace')
            cur += triple_sz
            is_gpu = 'amdgcn' in triple or (triple.startswith('hip') and 'host' not in triple)
            if is_gpu and sz:
                if data[magic_idx + off:magic_idx + off + 4] != b'\x7fELF':
                    raise ValueError(f"GPU entry {triple!r} is not an ELF")
                yield (magic_idx + off, sz)
        magic_idx = data.find(MAGIC, magic_idx + len(MAGIC))


def _elf64_functions(data: bytes | bytearray, base: int) -> list[tuple[int, int]]:
    """(address, size) of the STT_FUNC symbols of the little-endian ELF64 at data[base:]."""
    import struct as _s
    e_shoff, = _s.unpack_from('<Q', data, base + 0x28)
    e_shentsize, e_shnum = _s.unpack_from('<HH', data, base + 0x3a)
    funcs: set[tuple[int, int]] = set()
    for i in range(e_shnum):
        _name, sh_type, _flags, _addr, sh_offset, sh_size = _s.unpack_from(
            '<IIQQQQ', data, base + e_shoff + i * e_shentsize)
        if sh_type != 2:  # SHT_SYMTAB
            continue
        for k in range(sh_size // 24):
            _st_name, st_info, _other, _shndx, st_value, st_size = _s.unpack_from(
                '<IBBHQQ', data, base + sh_offset + k * 24)
            if st_info & 0xf == 2 and st_size:  # STT_FUNC
                funcs.add((st_value, st_size))
    return sorted(funcs)


def _is_request(dw0: int, dw1: int) -> bool:
    return (dw0 & ~KLENGTH_MASK) == S_PREFETCH_INST_PC_REL_DW0 and dw1 >> 24 == 0xF8


def normalize_requests(path: Path, dry_run: bool) -> tuple[int, int, int]:
    """Align every s_prefetch_inst_pc_rel of *path* to cache lines and cut it at the end of
    its function; a request left with no line becomes 2x s_nop.

    A request the function symbols do not cover has no known bound: ValueError, nothing
    written. Returns (requests seen, requests rewritten, requests turned into s_nop).
    """
    import struct as _s
    data = bytearray(path.read_bytes())
    seen = rewritten = nopped = 0
    for elf, _sz in _iter_gpu_elfs(data):
        text_info = _find_elf_text_section(data, elf)
        if text_info is None:
            raise ValueError(f"GPU ELF at 0x{elf:x} has no .text")
        text_foff, text_sz, text_va = text_info
        bounded: set[int] = set()  # .text offsets of the requests inside a function
        for func_va, func_size in _elf64_functions(data, elf):
            if not text_va <= func_va < text_va + text_sz:
                continue
            func_end = func_va + func_size
            pos0 = elf + text_foff + (func_va - text_va)
            for off in range(0, func_size - 7, 4):
                dw0, dw1 = _s.unpack_from('<II', data, pos0 + off)
                if not _is_request(dw0, dw1):
                    continue
                if func_va - text_va + off in bounded:  # aliased symbols
                    continue
                bounded.add(func_va - text_va + off)
                seen += 1
                pc_next = func_va + off + 8
                koffset = dw1 & KOFFSET_MASK
                if koffset & 0x800000:
                    koffset -= 0x1000000
                start = (pc_next + koffset) & ~(CACHELINE_SIZE - 1)
                end = start + (((dw0 & KLENGTH_MASK) >> KLENGTH_SHIFT) + 1) * CACHELINE_SIZE
                start = max(start, func_va & ~(CACHELINE_SIZE - 1))
                end = min(end, func_end)
                lines = (end - start + CACHELINE_SIZE - 1) // CACHELINE_SIZE
                if lines <= 0:
                    new = (S_NOP_ENCODING, S_NOP_ENCODING)
                    nopped += 1
                else:
                    new = ((dw0 & ~KLENGTH_MASK) | ((lines - 1) << KLENGTH_SHIFT),
                           (dw1 & ~KOFFSET_MASK) | ((start - pc_next) & KOFFSET_MASK))
                if new != (dw0, dw1):
                    rewritten += 1
                    _s.pack_into('<II', data, pos0 + off, *new)
        for off in range(0, text_sz - 7, 4):
            if off not in bounded and _is_request(*_s.unpack_from('<II', data, elf + text_foff + off)):
                raise ValueError(f"request at VA 0x{text_va + off:x} of the GPU ELF at 0x{elf:x} "
                                 f"is inside no function symbol with a size")
    if rewritten and not dry_run:
        # Replace the file in one step, so a write that fails leaves the old one. Keep the
        # mtime: the build system must not see the file as changed.
        import os as _os
        st = _os.stat(path)
        tmp = path.with_name(path.name + ".prefetch_tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                _os.fsync(f.fileno())
            _os.chmod(tmp, st.st_mode & 0o7777)
            _os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
            _os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
    return (seen, rewritten, nopped)


def _normalize_job(job: tuple[Path, bool]) -> tuple[Path, tuple[int, int, int] | str]:
    try:
        return (job[0], normalize_requests(*job))
    except Exception as e:  # a truncated ELF, a request without a bound
        return (job[0], f"{type(e).__name__}: {e}")


def normalize_main(files: list[Path], jobs: int, dry_run: bool) -> None:
    job_list = [(f, dry_run) for f in files]
    if len(job_list) > 1 and jobs > 1:
        with multiprocessing.Pool(min(jobs, len(job_list))) as pool:
            results = sorted(pool.imap_unordered(_normalize_job, job_list))
    else:
        results = [_normalize_job(j) for j in job_list]
    total = [0, 0, 0]
    failed = 0
    for path, res in results:
        if isinstance(res, str):
            print(f"[normalize] {path.name}: {res}")
            failed += 1
        elif res[0]:
            print(f"[normalize] {path.name}: {res[0]} request(s), {res[1]} rewritten, "
                  f"{res[2]} turned into s_nop")
            total = [a + b for a, b in zip(total, res)]
    print(f"[summary] {len(files)} file(s): {total[0]} request(s), {total[1]} rewritten, "
          f"{total[2]} turned into s_nop" + (" (dry run)" if dry_run else ""))
    if failed:
        sys.exit(f"[error] {failed} file(s) could not be normalized.")


# ---------------------------------------------------------------------------
# One object file
# ---------------------------------------------------------------------------

ST_PATCHED = "patched"
ST_DRY_RUN = "dry-run"
ST_NO_MARKERS = "no markers"
ST_NO_ASM = "no .s"
ST_ERROR = "error"


def _patch_object(obj_file: Path, asm_file: Path, objdump_path: str, mcpu: str,
                  label: str | None, dry_run: bool, verify: bool,
                  dump_dir: Path | None) -> str:
    """Compute and write the prefetch operands of one object file.  Returns a status."""
    asm_text = asm_file.read_text(encoding="utf-8", errors="replace")
    labels = find_prefetch_labels_from_asm(asm_text)
    if label:
        labels = [l for l in labels if l == label]
    if not labels:
        return ST_NO_MARKERS
    print(f"[asm] Using {asm_file}")
    print(f"[labels] Discovered from .s: {labels}")

    # Auto-detect mcpu from .amdgcn_target directive if not provided.
    if not mcpu:
        mcpu = detect_mcpu_from_asm(asm_text)
        if not mcpu:
            print("Could not auto-detect GPU arch from .s file. "
                  "Please pass --objdump-mcpu explicitly (e.g. --objdump-mcpu gfx1201).")
            return ST_ERROR
        print(f"[mcpu] Auto-detected from .s: {mcpu}")

    # ── Assemble + objdump ───────────────────────────────────────────────────
    gpu_obj = assemble_gpu_asm(asm_file, mcpu, objdump_path)
    print(f"[hybrid] Assembled GPU .s → {gpu_obj}")
    try:
        objdump_text = run_objdump(objdump_path, mcpu, gpu_obj)
    finally:
        gpu_obj.unlink(missing_ok=True)

    if dump_dir is not None:
        objdump_dump = dump_dir / f"prefetch_patch_{obj_file.name}_objdump.txt"
        objdump_dump.write_text(objdump_text, encoding="utf-8")
        print(f"[dump] Raw objdump written to {objdump_dump}")

    # -- Merge .s <-> objdump (once per function), compute koffsets per label ---
    merged_funcs = _merge_all_functions(asm_text, objdump_text, dump_dir=dump_dir)
    func_patches: FuncPatches = {}
    for lbl in labels:
        print(f"\n[label] Processing '{lbl}'")
        for fname, patches in find_best_koffset_hybrid(merged_funcs, lbl).items():
            for i, patch in sorted(patches.items()):
                if patch.klength == NOP_KLENGTH_SENTINEL:
                    print(f"[offsets]   {fname[:70]}: prefetch[{i}] → 2× s_nop (OOB)")
                else:
                    print(f"[offsets]   {fname[:70]}: prefetch[{i}] "
                          f"koffset={hex(patch.koffset)} klength={patch.klength}")
            func_patches.setdefault(fname, {}).update(patches)

    if dry_run:
        return ST_DRY_RUN
    if not func_patches:
        print("[skip] no koffsets computed")
        return ST_NO_MARKERS

    # Save original mtimes so we can restore them after patching.
    # This prevents the patched files from appearing "newer" than the source,
    # which would cause CMake to skip recompilation on the next build.
    # Also save the .o.d dependency file mtime — if it drifts relative to
    # compiler_depend.internal, CMake re-evaluates dependencies unnecessarily.
    import os as _os
    obj_stat = _os.stat(obj_file)
    asm_stat = _os.stat(asm_file)
    obj_dep_file = obj_file.with_suffix(obj_file.suffix + ".d")
    obj_dep_stat = _os.stat(obj_dep_file) if obj_dep_file.exists() else None

    patch_asm_s(asm_file, func_patches)
    patched = replace_gpu_in_fatobj(obj_file, mcpu, objdump_path, func_patches)

    # Restore original mtimes so build-system dependency tracking is not disrupted.
    _os.utime(obj_file, ns=(obj_stat.st_atime_ns, obj_stat.st_mtime_ns))
    _os.utime(asm_file, ns=(asm_stat.st_atime_ns, asm_stat.st_mtime_ns))
    if obj_dep_stat is not None and obj_dep_file.exists():
        _os.utime(obj_dep_file, ns=(obj_dep_stat.st_atime_ns, obj_dep_stat.st_mtime_ns))

    if not patched:
        print("[error] Direct binary patching of fat .o failed.")
        return ST_ERROR
    print("[patch-obj] GPU code replaced via direct binary patching.")

    if verify and not verify_patched_obj(obj_file, mcpu, objdump_path, func_patches):
        print("[verify] verification failed")
        return ST_ERROR
    return ST_PATCHED


def _patch_object_job(job: tuple) -> tuple[Path, str, str]:
    """Pool entry: (object, status, everything the work printed)."""
    import contextlib
    import io
    obj_file = job[0]
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            status = _patch_object(*job)
        except SystemExit as e:  # run() and friends report a failed tool this way
            print(e)
            status = ST_ERROR
        except Exception:
            import traceback
            traceback.print_exc()
            status = ST_ERROR
    return (obj_file, status, out.getvalue())


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir",  type=Path, help="CMake build directory")
    ap.add_argument("--target",                help="CMake target to build")
    ap.add_argument("--normalize", action="store_true",
                    help="No .s: align the requests the assembler filled in "
                         "(INST_PREFETCH_AHEAD) to cache lines and cut them at the end of "
                         "their function")
    ap.add_argument("--file", action="append", default=[], type=Path,
                    help="With --normalize: an object file or linked executable to work on, "
                         "in place of the object files of --target (repeatable)")
    ap.add_argument("--object-target", action="append", default=[],
                    help="OBJECT library the target links; its object files are patched too "
                         "(repeatable)")
    ap.add_argument("--objdump-path", default=None,
                    help="Path to llvm-objdump (auto-detected from PATH / /opt/rocm if omitted)")
    ap.add_argument("--objdump-mcpu", default="",
                    help="--mcpu value for llvm-objdump/llvm-mc (auto-detected from .s if omitted)")
    ap.add_argument("--dry-run",    action="store_true",
                    help="Parse and print the koffset but do not write the file or rebuild")
    ap.add_argument("--skip-build-round1", action="store_true",
                    help="Skip the round-1 cmake build (use when called from a CMake POST_BUILD "
                         "command where round 1 was already performed by the normal build)")
    ap.add_argument("--jobs", type=int, default=None,
                    help="Parallel jobs for cmake builds and for the object files "
                         "(default: all logical CPUs)")
    ap.add_argument("--log-file", type=Path, default=None,
                    help="Tee all script output to this file (default: "
                         "<build-dir>/prefetch_patch_<target>.log; pass empty string to disable)")
    ap.add_argument("--label", default=None,
                    help="Process only this label name (default: all labels discovered from .s)")
    ap.add_argument("--dump-intermediates", action="store_true",
                    help="Write intermediate files (merged tables, objdump text) to the build dir")
    # Legacy: --source and --bundler-path are accepted but ignored.
    ap.add_argument("--source", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--bundler-path", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.file and not args.normalize:
        ap.error("--file needs --normalize")
    if not args.file and (args.build_dir is None or args.target is None):
        ap.error("--build-dir and --target are required")
    if args.normalize and args.file:
        normalize_main(args.file, args.jobs or multiprocessing.cpu_count(), args.dry_run)
        return

    # Auto-detect llvm-objdump if not provided.
    if args.objdump_path is None and not args.normalize:
        _candidates = [
            shutil.which("llvm-objdump"),
            "/opt/rocm/llvm/bin/llvm-objdump",
        ]
        for _c in _candidates:
            if _c and Path(_c).is_file():
                args.objdump_path = _c
                break
        if args.objdump_path is None and not args.normalize:
            sys.exit(
                "Cannot find llvm-objdump. Pass --objdump-path explicitly or "
                "ensure llvm-objdump is on PATH or installed at /opt/rocm/llvm/bin/."
            )
        print(f"[auto] Using llvm-objdump: {args.objdump_path}")

    # Log setup.
    log_path: Path | None
    if args.log_file is None:
        log_path = args.build_dir.resolve() / f"prefetch_patch_{args.target}.log"
    elif str(args.log_file) == "":
        log_path = None
    else:
        log_path = args.log_file

    tee: _Tee | None = None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tee = _Tee(log_path)
        sys.stdout = tee  # type: ignore[assignment]
        print(f"[log] Output mirrored to {log_path}")

    build_dir = args.build_dir.resolve()
    jobs = args.jobs if args.jobs is not None else multiprocessing.cpu_count()

    # ── Round 1 ───────────────────────────────────────────────────────────────
    if args.skip_build_round1:
        print("=== Round 1: skipped (--skip-build-round1) ===")
    else:
        print("=== Round 1: building with koffset=0 ===")
        cmake_build(build_dir, args.target, jobs)

    obj_files = find_obj_files(build_dir, [args.target, *args.object_target])
    if args.normalize:
        normalize_main(obj_files, jobs, args.dry_run)
        if not args.skip_build_round1 and not args.dry_run:
            cmake_build(build_dir, args.target, jobs)
        if tee is not None:
            tee.close()
        return

    # -- Locate the .s of the .o files ----------------------------------------
    asm_index = index_gpu_asm_files(
        sorted({o.parent.parent.parent for o in obj_files}), build_dir)
    dump_dir = build_dir if args.dump_intermediates else None

    jobs_list = []
    results: list[tuple[Path, str, str]] = []
    for obj_file in obj_files:
        asm_file = asm_index.get(Path(obj_file.stem).stem)
        if asm_file is None:
            results.append((obj_file, ST_NO_ASM, ""))
        else:
            jobs_list.append((obj_file, asm_file, args.objdump_path, args.objdump_mcpu,
                              args.label, args.dry_run, True, dump_dir))
    if len(results) == len(obj_files):
        sys.exit(
            f"No GPU .s file found for any of the {len(obj_files)} object file(s).\n"
            "Make sure --save-temps is in the target's compile options."
        )

    if len(jobs_list) > 1 and jobs > 1:
        with multiprocessing.Pool(min(jobs, len(jobs_list))) as pool:
            results.extend(pool.imap_unordered(_patch_object_job, jobs_list))
    else:
        results.extend(_patch_object_job(j) for j in jobs_list)
    results.sort()

    # The details of every object go to the log alone; with one object, to stdout too.
    detail = sys.stdout if tee is None or len(obj_files) == 1 else tee._file
    counts: dict[str, int] = {}
    for obj_file, status, text in results:
        counts[status] = counts.get(status, 0) + 1
        if text:
            detail.write(f"\n=== {obj_file} ===\n{text}")
        if status in (ST_PATCHED, ST_DRY_RUN, ST_ERROR):
            print(f"[{status}] {obj_file.name}")
        if status == ST_ERROR and detail is not sys.stdout:
            sys.stdout.write(text)
    print(f"[summary] {len(obj_files)} object file(s): "
          + ", ".join(f"{n} {st}" for st, n in sorted(counts.items())))
    if counts.get(ST_ERROR):
        sys.exit("[error] prefetch patching failed.")

    patched_objs = [o for o, st, _ in results if st == ST_PATCHED]
    if not patched_objs:
        print("=== Done (nothing patched) ===")
    elif args.skip_build_round1:
        # Invoked from PRE_LINK: do NOT call cmake_build again - the linker is about
        # to run and will consume the patched .o files.
        print("=== Done (PRE_LINK mode) ===")
    else:
        # Standalone mode: we need to relink so the final executable picks up
        # the patched .o files.
        import hashlib as _hashlib
        before = {o: _hashlib.md5(o.read_bytes()).hexdigest() for o in patched_objs}
        cmake_build(build_dir, args.target, jobs)
        recompiled = [o for o in patched_objs
                      if _hashlib.md5(o.read_bytes()).hexdigest() != before[o]]
        for o in recompiled:
            print(f"[diag] WARNING: {o.name} was RECOMPILED by cmake_build - binary patches lost!")
        if not recompiled:
            print("[diag] .o unchanged — binary patches preserved.")
        print("=== Done ===")

    if tee is not None:
        tee.close()


if __name__ == "__main__":
    main()
