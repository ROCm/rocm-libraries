#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU checks of the language features std builds on: stable LDS names, device
functions, schedule regions, notes, hook introspection, uniform / range / num_groups, autovectorize, the std import
and pin, the embedded std, jitkc key / bir. usage: check_lang.py BUILD_DIR (ctest jitkc_check_lang).
"""
import json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
import jitkc_ctypes  # noqa: E402

build = sys.argv[1]
JITKC = jitkc_ctypes.jitkc_path(build)
DESC = os.path.join(HERE, "lang.jitkcd.json")
tmp = tempfile.mkdtemp(prefix="jitkc-lang-")
fails = []


def check(name, ok, detail=""):
    print("%-48s %s" % (name, "PASS" if ok else "FAIL  " + str(detail)[:400]))
    if not ok:
        fails.append(name)


def jitkc(*args):
    r = subprocess.run([JITKC] + list(args), capture_output=True, text=True)
    try:
        return json.loads(r.stdout), r
    except Exception:
        return {"ok": False, "raw": r.stdout[:300] + r.stderr[:300]}, r


def case(c, target="gfx1151", emit="bir,llvm,isa", extra=()):
    o = os.path.join(tmp, c + "." + target)
    j, _ = jitkc(
        "compile",
        DESC,
        "--target",
        target,
        "--knob",
        "case=" + c,
        "-o",
        o,
        "--emit",
        emit,
        *extra
    )
    files = {}
    for ext in ("bir", "ll", "s", "json"):
        p = o + "." + ext
        files[ext] = open(p).read() if os.path.exists(p) else ""
    files["co"] = open(o + ".co", "rb").read() if os.path.exists(o + ".co") else b""
    return j, files


def fails_with(name, c, *subs):
    j, _ = case(c)
    d = j.get("diagnostic", "")
    check(name, j.get("ok") is False and all(s in d for s in subs), d or j)


# --- ok case: names, functions, schedule ids, notes, num_groups, std metadata
j, f = case("ok")
check("ok compiles", j.get("ok") is True, j)
ll, bir, isa = f["ll"], f["bir"], f["s"]
check(
    "lds: unnamed by allocation order",
    "@__jitkc_lds_0 " in ll and "@__jitkc_lds_named " in ll,
    [l for l in ll.splitlines() if "__jitkc_lds" in l][:4],
)
check("lds: BIR prints the explicit name", "@named" in bir)
check(
    "func: internal noinline function",
    "define internal" in ll and "__jitkc_fn_sq" in ll and "noinline" in ll,
)
check("func: called, not inlined (s_swappc)", "s_swappc" in isa)
check("func: BIR prints the function", "func @sq(" in bir and "call @sq" in bir)
syncs = [l for l in bir.splitlines() if "sched.group.barrier" in l]
check("schedule: one group barrier per group", len(syncs) == 3, syncs)
md = json.loads(f["json"]) if f["json"] else {}
check(
    "note: in metadata",
    md.get("notes", {}).get("layout") == {"rows": 4, "lanes": [0, 1, 2, 3]},
    md.get("notes"),
)
check(
    "num_groups: hidden_block_count_x in kernargs",
    any(
        a.get(".value_kind") == "hidden_block_count_x"
        for a in md.get("amdhsa", {}).get(".args", [])
    ),
)
# the kernel file names jitkc.import("std") (in another case): modules are a superset, so std is "used"
check(
    "std_version = std/VERSION",
    md.get("std_version") == open(os.path.join(B, "std", "VERSION")).read().strip(),
    md.get("std_version"),
)
# the region sync ids: two regions -> sync 1 then sync 2 (third operand)
lines = [
    l
    for l in ll.splitlines()
    if "llvm.amdgcn.sched.group.barrier(" in l and "call" in l
]
check(
    "schedule: sync ids 1, 1, 2",
    [l.split(",")[-1].strip().rstrip(")") for l in lines]
    == ["i32 1", "i32 1", "i32 2"],
    lines,
)

# --- diagnostics
fails_with("lds: duplicate name", "lds_dup", "already has an LDS array named 'x'")
fails_with(
    "func: kernel value inside",
    "func_kernel_value",
    "belongs to the kernel",
    "device function 'g'",
    "pass it as a parameter",
)
fails_with("func: jitkc.ret inside", "func_ret", "jitkc.ret ends the kernel")
fails_with("func: hook inside", "func_hook", "fusion hooks are kernel-level")
fails_with("schedule: loop inside", "sched_loop", "must be straight-line")
fails_with("note: duplicate key", "note_dup", "already has a note 'k'")
fails_with("note: bad JSON", "note_bad", "not valid JSON")

j, f = case("func_inline")
check(
    "func: inline = true leaves no call",
    j.get("ok") is True and "s_swappc" not in f["s"],
    j,
)

# --- LDS placement does not reach the code object
ja, fa = case("lds_moved_a")
jb, fb = case("lds_moved_b")
check(
    "lds: moved allocation -> same code object",
    ja.get("ok") and jb.get("ok") and fa["co"] == fb["co"],
)

# --- uniform, range, hooks, std import
j, f = case("uniform")
check("uniform: readfirstlane", j.get("ok") is True and "readfirstlane" in f["ll"], j)
j, f = case("range", emit="llvm")
check("range: !range on the load", j.get("ok") is True and "!range" in f["ll"], j)
j, f = case("hooks")
check("hooks: unfused (requested false)", j.get("ok") is True, j)
j, f = case("hooks", extra=("--fusion", os.path.join(HERE, "relu.fusion.json")))
check("hooks: fused request compiles", j.get("ok") is True, j)
# The epilogue chain contracts (as the HIP kernels it replaces are compiled): scale * x + bias is one
# fused multiply-add; the kernel's own float operations outside the chain keep the kernel's flags.
j, f = case(
    "hooks",
    "gfx942",
    emit="llvm,isa",
    extra=("--fusion", os.path.join(HERE, "scale_bias.fusion.json")),
)
isa_ops = [l.split()[0] for l in f["s"].splitlines() if l.strip().startswith("v_")]
check(
    "hooks: the chain's scale and bias are one fma",
    j.get("ok") is True
    and "fmul contract" in f["ll"]
    and "fadd contract" in f["ll"]
    and "v_fma_f32" in isa_ops
    and "v_mul_f32_e32" not in isa_ops,
    isa_ops,
)
check(
    "hooks: the kernel's own add carries the default contract flag",
    re.search(r"fadd contract float [^\n]*1\.000000e\+00", f["ll"]) is not None,
    [l for l in f["ll"].splitlines() if "fadd" in l],
)
# Contraction is the default; a nocontract scope keeps its multiplies and adds separate.
j, f = case("nocontract", "gfx942", emit="llvm,isa")
check(
    "nocontract: the scope's multiply and add round on their own",
    j.get("ok") is True
    and any(
        "fadd" in l and "1.000000e+00" in l and "contract" not in l
        for l in f["ll"].splitlines()
    )
    and any(
        "fadd" in l and "2.000000e+00" in l and "contract" in l
        for l in f["ll"].splitlines()
    ),
    [l for l in f["ll"].splitlines() if "fadd" in l or "fmul" in l] or j,
)
isa_ops = [l.split()[0] for l in f["s"].splitlines() if l.strip().startswith("v_")]
check(
    "nocontract: one fused multiply-add outside the scope, a multiply and an add inside it",
    any(o.startswith(("v_fma", "v_fmac", "v_fmaak", "v_fmamk")) for o in isa_ops)
    and any(o.startswith("v_add_f32") for o in isa_ops)
    and any(o.startswith("v_mul_f32") for o in isa_ops),
    isa_ops,
)
j, _ = case("nocontract", extra=())
check("nocontract: compiles for gfx1151", j.get("ok") is True, j)
# The activations are built from the hardware exp2 / log2 / reciprocal with correction terms: no IEEE
# division sequence and no denormal scaling of exp2 (llvm.exp, fdiv), on CDNA and RDNA.
for act in (
    "erf",
    "sigmoid",
    "tanh",
    "silu",
    "swish",
    "gelu_tanh",
    "gelu_erf",
    "elu",
    "softplus",
):
    req = os.path.join(tmp, act + ".fusion.json")
    with open(req, "w", newline="\n") as out:
        json.dump(
            {"schema": "jitkc.fusion/v0", "params": [], "hooks": {"o": [{"op": act}]}},
            out,
        )
    for target in ("gfx942", "gfx1151"):
        j, f = case("hooks", target, emit="isa", extra=("--fusion", req))
        isa_ops = [
            l.split()[0] for l in f["s"].splitlines() if l.strip().startswith("v_")
        ]
        check(
            "hooks: %s on %s uses the hardware exp2 and reciprocal" % (act, target),
            j.get("ok") is True
            # elu's exponential is for v <= -0.5: this kernel's value (a thread id) never is
            and (act == "elu" or any(o.startswith("v_exp_f32") for o in isa_ops))
            and not any(
                o.startswith(("v_div_scale", "v_div_fixup", "v_ldexp")) for o in isa_ops
            ),
            j if j.get("ok") is not True else sorted(set(isa_ops)),
        )
# relu, relu with hi and clamp propagate NaN (PyTorch, the unfused pointwise kernels): ordered compares and
# selects, never minnum / maxnum, which return the non-NaN operand. The rownorm test kernel's output can be NaN
# (the lang kernel's hook value is a thread id, so LLVM folds the compares away).
ROWNORM = os.path.join(B, "tests", "kernels", "rownorm", "rownorm.jitkcd.json")
for name, hook, preds in (
    ("relu", {"op": "relu"}, {"ole"}),
    ("relu6", {"op": "relu", "hi": 6.0}, {"ole", "oge"}),
    ("clamp", {"op": "clamp", "lo": -1.0, "hi": 1.0}, {"olt", "ogt"}),
):
    req = os.path.join(tmp, "nan_" + name + ".fusion.json")
    with open(req, "w", newline="\n") as out:
        json.dump({"schema": "jitkc.fusion/v0", "hooks": {"y": [hook]}}, out)
    o = os.path.join(tmp, "nan_" + name)
    j, _ = jitkc(
        "compile",
        ROWNORM,
        "--target",
        "gfx942",
        "--fusion",
        req,
        "-o",
        o,
        "--emit",
        "llvm",
    )
    ll = open(o + ".ll").read() if os.path.exists(o + ".ll") else ""
    found = set(re.findall(r"fcmp (?:contract )?(\w+) (?:<\d+ x )?float", ll))
    check(
        "hooks: %s propagates NaN (compares, no minnum/maxnum)" % name,
        j.get("ok") is True
        and "llvm.maxnum" not in ll
        and "llvm.minnum" not in ll
        and preds <= found,
        j if j.get("ok") is not True else sorted(found),
    )

j, f = case("std_import")
md = json.loads(f["json"]) if f["json"] else {}
check(
    'std import: jitkc.import("std") is std.version',
    j.get("ok") is True and md.get("std_version"),
    j,
)
check(
    "std: embedded modules",
    all(m["path"].startswith("embedded:") for m in md.get("modules", [])),
    md.get("modules"),
)
check(
    "std: pinned descriptor has no warning", not md.get("warnings"), md.get("warnings")
)

# --- descriptor pin syntax
bad = os.path.join(tmp, "badpin")
os.makedirs(bad)
dj = json.load(open(DESC))
dj["std"] = "v1"
json.dump(dj, open(os.path.join(bad, "lang.jitkcd.json"), "w", newline="\n"))
open(os.path.join(bad, "lang.jitkc"), "w", newline="\n").write(
    open(os.path.join(HERE, "lang.jitkc")).read()
)
j, _ = jitkc(
    "compile",
    os.path.join(bad, "lang.jitkcd.json"),
    "--target",
    "gfx1151",
    "-o",
    os.path.join(tmp, "bp"),
)
check(
    "std pin: bad value is a descriptor error",
    j.get("ok") is False and '"std" must be' in j.get("diagnostic", ""),
    j,
)

# --- jitkc key == compile key; jitkc bir
jk, _ = jitkc("key", DESC, "--target", "gfx942", "--knob", "case=ok")
jc, _ = case("ok", "gfx942", emit="")
check(
    "key: jitkc key equals the compile's key",
    jk.get("key") and jk.get("key") == jc.get("key"),
    (jk, jc.get("key")),
)


# --- target ID: the features reach the code object (e_flags xnack / sramecc fields), and a featured compile
# prints nothing on stderr. e_flags: machine in bits 0-7, xnack in bits 8-9 and sramecc in bits 10-11 (1 any,
# 2 off, 3 on).
def e_flags(co):
    return int.from_bytes(co[48:52], "little") if len(co) >= 52 else -1


for t, mach, xnack, sramecc in (
    ("gfx942", 0x4C, 1, 1),
    ("gfx942:sramecc+:xnack-", 0x4C, 2, 3),
    ("gfx90a", 0x3F, 1, 1),
    ("gfx90a:sramecc+:xnack-", 0x3F, 2, 3),
    ("gfx90a:xnack+", 0x3F, 3, 1),
):
    o = os.path.join(tmp, "tid-" + t.replace(":", "_"))
    j, r = jitkc("compile", DESC, "--target", t, "--knob", "case=ok", "-o", o)
    co = open(o + ".co", "rb").read() if os.path.exists(o + ".co") else b""
    fl = e_flags(co)
    check(
        "target id: %s e_flags and a quiet stderr" % t,
        j.get("ok") is True
        and (fl & 0xFF, (fl >> 8) & 3, (fl >> 10) & 3) == (mach, xnack, sramecc)
        and r.stderr == "",
        (hex(fl), r.stderr[:200], j if j.get("ok") is not True else ""),
    )


# --- std.math.fma2: one v_pk_fma_f32 where the target has packed f32 (gfx90a, gfx942, gfx950), two f32 fmas
# elsewhere
for t, pk in (
    ("gfx90a", True),
    ("gfx942", True),
    ("gfx950", True),
    ("gfx1151", False),
    ("gfx908", False),
):
    j, f = case("fma2", t, emit="isa")
    isa_ops = [
        l.split()[0] for l in f.get("s", "").splitlines() if l.strip().startswith("v_")
    ]
    n_pk = isa_ops.count("v_pk_fma_f32")
    n_fma = sum(o.startswith(("v_fma_f32", "v_fmac_f32")) for o in isa_ops)
    check(
        "std.math.fma2: %s %s" % (t, "one v_pk_fma_f32" if pk else "two f32 fmas"),
        j.get("ok") is True and ((n_pk, n_fma) == ((1, 0) if pk else (0, 2))),
        (n_pk, n_fma, j if j.get("ok") is not True else ""),
    )

# --- jitkc.autovectorize(false): two adjacent scalar f32 multiply-adds stay two f32 fmas where the SLP vectorizer
# would otherwise pack them into one v_pk_fma_f32 (gfx942 has packed f32; gfx1151 does not, so both stay scalar)
for c, t, pk in (
    ("autovec_on", "gfx942", True),
    ("autovec_off", "gfx942", False),
    ("autovec_off", "gfx1151", False),
):
    j, f = case(c, t, emit="isa")
    isa_ops = [
        l.split()[0] for l in f.get("s", "").splitlines() if l.strip().startswith("v_")
    ]
    n_pk = isa_ops.count("v_pk_fma_f32")
    n_fma = sum(
        o.startswith(("v_fma_f32", "v_fmac_f32", "v_fmaak_f32", "v_fmamk_f32"))
        for o in isa_ops
    )
    check(
        "autovectorize: %s %s %s"
        % (c, t, "one v_pk_fma_f32" if pk else "two f32 fmas"),
        j.get("ok") is True and ((n_pk, n_fma) == ((1, 0) if pk else (0, 2))),
        (n_pk, n_fma, j if j.get("ok") is not True else ""),
    )

# --- std.lds.read_shifted: 3 dwords and 2 v_alignbyte; at 4-byte alignment ds_read2_b32 + ds_read_b32, at 8
# ds_read_b64 + ds_read_b32 (the caller's alignment sets the width)
for c, want in (
    ("lds_shift4", {"ds_read2_b32": 1, "ds_read_b32": 1}),
    ("lds_shift8", {"ds_read_b64": 1, "ds_read_b32": 1}),
):
    j, f = case(c, "gfx942", emit="isa")
    ops = [
        l.split()[0]
        for l in f.get("s", "").splitlines()
        if l.strip().startswith(("ds_read", "v_alignbyte"))
    ]
    got = {o: ops.count(o) for o in set(ops) if o.startswith("ds_read")}
    check(
        "std.lds.read_shifted: %s reads %s" % (c, ", ".join(sorted(want))),
        j.get("ok") is True and got == want and ops.count("v_alignbyte_b32") == 2,
        (ops, j if j.get("ok") is not True else ""),
    )


# --- kernarg loads: every argument is fetched in the entry block, ahead of a single wait (codegen
# fetchKernargsAtEntry), even when the first use of some is behind a branch
def scalar_mem(isa):
    ops = []
    for line in isa.splitlines():
        w = line.split()
        if w and (
            w[0].startswith("s_load") or (w[0] == "s_waitcnt" and "lgkmcnt" in line)
        ):
            ops.append(w[0])
    return ops


_, f = case("kernarg_late", "gfx942", emit="isa")
ops = scalar_mem(f["s"])
check(
    "kernarg: loads issue together, one wait",
    ops.count("s_waitcnt") == 1 and ops[-1] == "s_waitcnt" and len(ops) > 1,
    ops,
)


# --- std.view:window: in-window offsets are i32 nsw, so each of the 8 column stores adds one 64-bit offset to a
# base formed once; through the whole view each store rebuilds a 64-bit sum (two 64-bit adds a store on gfx942).
# (i32 arithmetic is nsw by default, so the IR of both forms carries nsw; the address count tells them apart.)
addr = {}
for c in ("view_full", "view_window"):
    j, f = case(c, "gfx942", emit="isa")
    ops = [
        l.split()[0] for l in f.get("s", "").splitlines() if l.strip().startswith("v_")
    ]
    addr[c] = (j.get("ok") is True, ops.count("v_lshl_add_u64"))
check(
    "std.view:window: one 64-bit address add per store",
    addr["view_full"][0]
    and addr["view_window"][0]
    and addr["view_window"][1] <= 8 + 2
    and addr["view_window"][1] < addr["view_full"][1],
    addr,
)


# --- float to i1 is `fcmp une v, 0` (v != 0), never fptosi/fptoui: 1.0 would be poison, 0.5 false, and bf16
# would not select
j, f = case("cast_i1", "gfx942", emit="llvm,isa")
ll = f["ll"]
check(
    "cast: float and bf16 to i1 compare une 0",
    j.get("ok") is True
    and re.search(r"fcmp (?:contract )?une float %\w+, 0\.0", ll)
    and re.search(r"fcmp (?:contract )?une bfloat %\w+, 0\.0", ll)
    and "fptosi" not in ll
    and "fptoui" not in ll,
    [l for l in ll.splitlines() if "fcmp" in l or "fpto" in l] or j,
)
check(
    "cast: a constant to i1 folds to no poison",
    "store i32" in ll and "poison" not in ll,
    [l for l in ll.splitlines() if "store" in l or "poison" in l] or ll[-600:],
)

# --- the default nsw (C's signed int): i32 add / mul / neg and the for_ step carry it, shl does not, a wrap
# scope removes it and a nuw scope replaces it; "wrap" with "nsw" is an error
j, f = case("nsw_flags", "gfx942", emit="llvm")
ll = f["ll"]
check(
    "nsw: i32 add, mul and neg carry nsw by default",
    j.get("ok") is True
    and re.search(r"= add nsw i32 %\w+, 7\b", ll)
    and re.search(r"= mul nsw i32 %\w+, 5\b", ll)
    and re.search(r"= sub nsw i32 0, %", ll),
    [l for l in ll.splitlines() if re.search(r"= (add|sub|mul|shl) ", l)] or j,
)
check(
    "nsw: the for_ induction step carries nsw",
    re.search(r"%iv\.next = add (?:nuw )?nsw i32", ll) is not None,
    [l for l in ll.splitlines() if "iv.next" in l],
)
check(
    "nsw: shl, a wrap scope and a nuw scope carry no nsw",
    re.search(r"= shl i32 %\w+, 3\b", ll)
    and re.search(r"= mul i32 %\w+, 1103515245\b", ll)
    and re.search(r"= add nuw i32 %\w+, 9\b", ll),
    [l for l in ll.splitlines() if re.search(r"= (add|sub|mul|shl) ", l)],
)
fails_with(
    "nsw: 'wrap' with 'nsw' is an error", "wrap_nsw", "'wrap' and 'nsw' contradict"
)
# p[base + lane + const] with a runtime i32 base (pitfalls row 39): under the default nsw the four stores share
# one address and the constants become immediate offsets; in a wrap scope each store rebuilds a 64-bit address
probe = {}
for c in ("nsw_offset", "nsw_offset_wrap"):
    j, f = case(c, "gfx942", emit="isa")
    ops = [
        l.split()[0]
        for l in f["s"].splitlines()
        if l.strip().startswith(("v_", "global_"))
    ]
    offs = len(re.findall(r"global_store_dword [^\n]*offset:(?:256|512|768)", f["s"]))
    probe[c] = (
        j.get("ok") is True,
        ops.count("v_ashrrev_i32_e32"),
        ops.count("v_lshl_add_u64"),
        offs,
    )
check(
    "nsw: constant index terms fold into the store offsets",
    probe["nsw_offset"] == (True, 1, 1, 3)
    and probe["nsw_offset_wrap"][0]
    and probe["nsw_offset_wrap"][1:] == (4, 4, 0),
    probe,
)


# --- jitkc.for_'s unroll option (clang's #pragma unroll n / nounroll / unroll): BIR prints it, the back edge carries
# llvm.loop metadata, and the ISA has one store per kept iteration: a 16-trip loop is unrolled in full by default,
# kept rolled with unroll = 1, four stores a trip with unroll = 4; "full" also unrolls a 96-trip loop LLVM keeps
# partly rolled (12 copies a trip by default)
unr = {}
for c in ("unroll_default", "unroll_never", "unroll_4", "unroll_full"):
    j, f = case(c, "gfx942", emit="bir,llvm,isa")
    unr[c] = (
        j.get("ok") is True,
        len(re.findall(r"^\s*global_store_dword\b", f["s"], re.M)),
        len(re.findall(r"^\s*s_cbranch", f["s"], re.M)),
    )
    unr[c + ".bir"] = re.findall(r"for [^\n]*?(unroll\(\w+\))", f["bir"])
    unr[c + ".ll"] = sorted(set(re.findall(r'"(llvm\.loop\.unroll\.\w+)"', f["ll"])))
check(
    "unroll: BIR prints the option",
    unr["unroll_default.bir"] == []
    and unr["unroll_never.bir"] == ["unroll(1)"]
    and unr["unroll_4.bir"] == ["unroll(4)"]
    and unr["unroll_full.bir"] == ["unroll(full)", "unroll(full)"],
    unr,
)
check(
    "unroll: unroll = 1 keeps llvm.loop.unroll.disable",
    unr["unroll_never.ll"] == ["llvm.loop.unroll.disable"]
    and unr["unroll_default.ll"] == [],
    unr,
)
check(
    "unroll: stores and loops in the ISA",
    unr["unroll_default"] == (True, 16 + 12, 1)
    and unr["unroll_never"] == (True, 1 + 12, 2)
    and unr["unroll_4"] == (True, 4 + 12, 2)
    and unr["unroll_full"] == (True, 16 + 96, 0),
    unr,
)
j, f = case("unroll_carried", "gfx942", emit="bir,isa")
check(
    "unroll: after iter_args, false, a runtime trip count",
    j.get("ok") is True
    and re.findall(r"for [^\n]*?(unroll\(\w+\))", f["bir"])
    == ["unroll(1)", "unroll(2)"]
    and len(re.findall(r"^\s*global_load_dword\b", f["s"], re.M)) == 1,
    j if j.get("ok") is not True else f["bir"][:400],
)
fails_with(
    "unroll: a count of 0 is an error", "unroll_zero", "unroll must be a count 1..1024"
)
fails_with("unroll: an unknown option is an error", "unroll_bad_key", "unknown option")
fails_with(
    "unroll: an unknown value is an error", "unroll_bad_value", "unroll must be a count"
)


# --- kernarg preloading (JITKC_KERNARG_PRELOAD=1): gfx942 / gfx950 only, and part of the content key
def with_env(var, val, fn):
    old = os.environ.get(var)
    os.environ[var] = val
    try:
        return fn()
    finally:
        if old is None:
            del os.environ[var]
        else:
            os.environ[var] = old


def key_of(target):
    return jitkc("key", DESC, "--target", target, "--knob", "case=kernarg_late")[0].get(
        "key"
    )


k942, k1151 = key_of("gfx942"), key_of("gfx1151")
p942, p1151 = with_env(
    "JITKC_KERNARG_PRELOAD", "1", lambda: (key_of("gfx942"), key_of("gfx1151"))
)
check(
    "kernarg preload: in the key on gfx942 only",
    k942 and p942 and k942 != p942 and k1151 == p1151,
    (k942, p942, k1151, p1151),
)
_, f = with_env(
    "JITKC_KERNARG_PRELOAD", "1", lambda: case("kernarg_late", "gfx942", emit="isa")
)
m = re.search(r"\.amdhsa_user_sgpr_kernarg_preload_length\s+(\d+)", f["s"])
check(
    "kernarg preload: arguments preloaded on gfx942",
    m is not None and int(m.group(1)) == 5,
    m and m.group(0),
)
_, f = case("kernarg_late", "gfx942", emit="isa")
m = re.search(r"\.amdhsa_user_sgpr_kernarg_preload_length\s+(\d+)", f["s"])
check(
    "kernarg preload: off by default",
    m is None or int(m.group(1)) == 0,
    m and m.group(0),
)

# --- kernel arguments above the entry fetch's cap: the arguments a loop uses are read before the loop, so no scalar
# load is in flight at its top and the loop counts its LDS reads down (kb/language/pitfalls.md row 45). gfx12 keeps
# scalar loads in their own counter: no statement there.
KL = os.path.join(B, "tests", "kernels", "load_order", "kernarg_loop.jitkcd.json")
for t in ("gfx942", "gfx1151"):
    o = os.path.join(tmp, "kernarg_loop." + t)
    jitkc("compile", KL, "--target", t, "-o", o, "--emit", "isa,llvm")
    s = open(o + ".s").read() if os.path.exists(o + ".s") else ""
    loops = re.split(r"Loop Header", s)[1:]
    first = [re.search(r"s_waitcnt[^\n]*lgkmcnt\((\d+)\)", body) for body in loops]
    check(
        "kernarg loop: first LDS wait counted (" + t + ")",
        len(loops) > 0 and all(m and int(m.group(1)) > 0 for m in first),
        [m and m.group(0) for m in first],
    )
o = os.path.join(tmp, "kernarg_loop.gfx1201")
jitkc("compile", KL, "--target", "gfx1201", "-o", o, "--emit", "llvm")
ll = open(o + ".ll").read() if os.path.exists(o + ".ll") else ""
check(
    "kernarg loop: no statement on gfx12",
    "define" in ll and 'asm sideeffect "", "s' not in ll,
    [l for l in ll.splitlines() if "asm sideeffect" in l][:2],
)

# --- the arguments the code after an LDS loop uses up to the next loop are read before it: a prologue split by a
# zeroing loop makes one scalar-load round trip (an lgkmcnt(0) with scalar loads issued since the last), not one
# before the zeroing loop and one after it.
KP = os.path.join(B, "tests", "kernels", "load_order", "kernarg_prologue.jitkcd.json")


def smem_round_trips(s):
    n = pend = 0
    for l in s.splitlines():
        t = l.strip()
        if t.startswith(("s_load", "s_buffer_load")):
            pend += 1
        elif t.startswith("s_waitcnt") and "lgkmcnt(0)" in t:
            n += 1 if pend else 0
            pend = 0
    return n


trips = {}
for t in ("gfx950", "gfx942", "gfx1151"):
    o = os.path.join(tmp, "kernarg_prologue." + t)
    jitkc("compile", KP, "--target", t, "-o", o, "--emit", "isa")
    trips[t] = (
        smem_round_trips(open(o + ".s").read()) if os.path.exists(o + ".s") else -1
    )
check(
    "kernarg prologue: one scalar-load round trip",
    all(v == 1 for v in trips.values()),
    trips,
)

# --- ... but not the arguments of code after the loop whose next loop has no LDS operations (a fix-up pass under a
# branch): the statement before the main LDS loop takes only the two arguments the loop uses (out, n), not flag, m
# and fix, which held across the main loop would take its SGPRs (lane spills at the SGPR cap).
KE = os.path.join(B, "tests", "kernels", "load_order", "kernarg_epilogue.jitkcd.json")
stmts = {}
for t in ("gfx950", "gfx942", "gfx1151"):
    o = os.path.join(tmp, "kernarg_epilogue." + t)
    jitkc("compile", KE, "--target", t, "-o", o, "--emit", "llvm")
    ll = open(o + ".ll").read() if os.path.exists(o + ".ll") else ""
    stmts[t] = re.findall(r'asm sideeffect "", "([s,]*)"\((.*)\)', ll)
check(
    "kernarg epilogue: the main loop's statement takes only out and n",
    all(
        len(v) == 1 and v[0][0] == "s,s" and "%out" in v[0][1] and "%n" in v[0][1]
        for v in stmts.values()
    ),
    stmts,
)

# --- a load whose result is used only under a branch: LLVM sinks it into the branch behind later loads, and the
# branch waits vmcnt(0), unless an asm statement that takes the load's base and clobbers memory follows it. A bare
# memory clobber does not hold the load (the base is a noalias parameter), nor does std.sched.fence()
# (kb/language/pitfalls.md row 46).
LI = os.path.join(B, "tests", "kernels", "load_order", "load_issue.jitkcd.json")


def vm0(*knobs):
    o = os.path.join(tmp, "load_issue." + "_".join(knobs))
    args = []
    for k in knobs:
        args += ["--knob", k]
    jitkc("compile", LI, "--target", "gfx942", "-o", o, "--emit", "isa", *args)
    s = open(o + ".s").read() if os.path.exists(o + ".s") else ""
    return len(re.findall(r"s_waitcnt[^\n]*vmcnt\(0\)", s)) if s else -1


li = {
    k: vm0(*k.split())
    for k in (
        "pin=2 buf=1",
        "pin=2 buf=0",
        "pin=0 buf=1",
        "pin=1 buf=1",
        "pin=0 fence=1",
        "pin=0 buf=0",
    )
}
check(
    "load issue: base operand holds the load",
    li["pin=2 buf=1"] == 1 and li["pin=2 buf=0"] == 1,
    li,
)
check(
    "load issue: sinks without it",
    all(
        li[k] == 2
        for k in ("pin=0 buf=1", "pin=1 buf=1", "pin=0 fence=1", "pin=0 buf=0")
    ),
    li,
)

r = subprocess.run(
    [JITKC, "bir", DESC, "--target", "gfx942", "--knob", "case=ok"],
    capture_output=True,
    text=True,
)
check(
    "bir: front end only prints BIR",
    r.returncode == 0 and r.stdout.startswith("bir.v0 kernel @lang"),
    r.stdout[:200] + r.stderr[:200],
)
r = subprocess.run(
    [JITKC, "bir", DESC, "--target", "gfx942", "--batch"],
    input='{"case": "ok"}\n{"case": "lds_dup"}\n',
    capture_output=True,
    text=True,
)
out = r.stdout.splitlines()
check(
    "bir --batch: hash and FAIL lines",
    len(out) == 2 and len(out[0]) == 16 and out[1].startswith("FAIL"),
    out,
)

_re_bid = re.compile(r"jitkc-\d+\.\d+\.\d+\+[A-Za-z0-9._+-]+")
# --- the build id: a git commit (+ -dirty), a packager's id, or unknown; never a placeholder
bid = md.get("compiler", {}).get("jitkc", "")
check(
    "build id: jitkc-<version>+<commit>",
    _re_bid.fullmatch(bid) is not None and not bid.endswith("+dev"),
    bid,
)

# --- jitkc finds jitkc-worker beside the resolved jitkc executable, whatever the working directory and
# however jitkc was named (a bare name found on PATH, a symlink elsewhere)
link = os.path.join(tmp, "bin", "jitkc-link")
os.makedirs(os.path.dirname(link), exist_ok=True)
env = dict(
    os.environ,
    PATH=os.path.dirname(os.path.abspath(JITKC))
    + os.pathsep
    + os.environ.get("PATH", ""),
)
env.pop("JITKC_WORKER_PATH", None)
if os.name == "nt":
    # CreateProcess searches the parent's PATH, not env's: resolve the bare name the way a shell would. Symlinks
    # need Developer Mode or elevation on Windows, so that case is Linux-only.
    import shutil

    print(
        "SKIP jitkc from another directory (symlink): Linux-only (symlinks need privileges on Windows)"
    )
    launches = (
        ("bare name on PATH", shutil.which("jitkc", path=env["PATH"]) or "jitkc"),
    )
else:
    os.symlink(os.path.abspath(JITKC), link)
    launches = (("bare name on PATH", "jitkc"), ("symlink", link))
for name, argv0 in launches:
    r = subprocess.run(
        [
            argv0,
            "compile",
            DESC,
            "--target",
            "gfx1151",
            "--knob",
            "case=ok",
            "-o",
            os.path.join(tmp, "wk"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp,
        env=env,
    )
    try:
        jw = json.loads(r.stdout)
    except Exception:
        jw = {"raw": r.stdout[:200] + r.stderr[:200]}
    check("jitkc from another directory (%s)" % name, jw.get("ok") is True, jw)

# --- alias scopes in an inlined device function: one set of scope nodes, not one per call site
import re as _re

for c, attach in (("alias_inline", 6), ("alias_noinline", 2)):
    j, f = case(c, "gfx942", "llvm")
    ll = f["ll"]
    dist = _re.findall(r"^!\d+ = distinct !\{", ll, _re.M)
    check(
        "alias: %s keeps the kernel's 3 scope nodes" % c,
        j.get("ok") is True
        and len(dist) == 3
        and ll.count("!alias.scope") == attach
        and "jitkc.alias" not in ll,
        (len(dist), ll.count("!alias.scope")),
    )

# --- the op cap: 262,144 for every compile (all run in the compile worker, whose deadline and memory cap
# bound the rest) and for the front end alone (jitkc bir)
fails_with("op cap: compile", "opcap", "kernel too large: more than 262144 BIR ops")
r = subprocess.run(
    [JITKC, "bir", DESC, "--target", "gfx1151", "--knob", "case=opcap"],
    capture_output=True,
    text=True,
)
check(
    "op cap: bir (front end only)",
    r.returncode != 0 and "kernel too large: more than 262144 BIR ops" in r.stdout,
    r.stdout[:300],
)

# --- float constants in BIR text: the same text on every platform (src/core/float_text.h), glibc's forms
r = subprocess.run(
    [JITKC, "bir", DESC, "--target", "gfx1151", "--knob", "case=floats", "--locations"],
    capture_output=True,
    text=True,
)
consts = [
    l.split(" = ", 1)[1].split(" ;")[0]
    for l in r.stdout.splitlines()
    if ": f32 = const " in l
]
check(
    "bir: float constants (decimal and exact)",
    consts
    == [
        "const 0.1 (0x1.999999999999ap-4)",
        "const 1e-07 (0x1.ad7f29abcaf48p-24)",
        "const 2.5 (0x1.4p+1)",
        "const 1.4013e-45 (0x1p-149)",
        "const inf (inf)",
        "const -nan (-nan)",
        "const nan (nan)",
    ],
    consts or r.stdout[:300] + r.stderr[:300],
)

# --- --emit isa is a side output (src/codegen/isa_text.h): the same code object, key and cache with and without
# it. The .s is LLVM's listing when that is the code object's code instruction for instruction, else the code
# object disassembled (JITKC_ISA_DISASSEMBLE=1 asks for the disassembly)
sys.path.insert(0, os.path.join(B, "kb", "tools"))
import isa_stats  # noqa: E402


def cache_state(d):
    return sorted((n, open(os.path.join(d, n), "rb").read()) for n in os.listdir(d))


for c, t, disasm in (
    ("ok", "gfx942", False),
    ("ok", "gfx1151", False),
    ("std_import", "gfx942", False),
    ("ok", "gfx942", True),
    ("ok", "gfx1151", True),
):
    tag = "%s-%s-%d" % (c, t, disasm)
    cache, empty = (
        os.path.join(tmp, "isa-%s-%s" % (w, tag)) for w in ("cache", "empty")
    )
    os.makedirs(cache)
    os.makedirs(empty)
    got = []
    for name, extra in (
        ("plain", ("--cache", cache)),
        ("emit", ("--emit", "isa", "--cache", cache)),
        ("fresh", ("--emit", "isa", "--cache", empty)),
    ):
        o = os.path.join(tmp, "isa-%s-%s" % (name, tag))
        before = cache_state(cache)
        r = subprocess.run(
            [JITKC, "compile", DESC, "--target", t, "--knob", "case=" + c, "-o", o]
            + list(extra),
            capture_output=True,
            text=True,
            env=dict(os.environ, JITKC_ISA_DISASSEMBLE="1" if disasm else "0"),
        )
        try:
            j = json.loads(r.stdout)
        except ValueError:
            j = {"ok": False, "raw": r.stdout[:300] + r.stderr[:300]}
        co = open(o + ".co", "rb").read() if os.path.exists(o + ".co") else b""
        got.append((j, co, o + ".s", before, cache_state(cache)))
    (jp, cop, _, _, after_plain), (je, coe, s_path, before_emit, after_emit) = got[:2]
    jf, cof = got[2][:2]
    what = "%s %s%s" % (c, t, " disassembly" if disasm else "")
    check(
        "isa side output: %s: same code object, key and cache" % what,
        jp.get("ok") is True
        and je.get("ok") is True
        and jf.get("ok") is True
        and len(cop) > 0
        and cop == coe == cof
        and jp.get("key") == je.get("key") == jf.get("key")
        and after_plain == before_emit == after_emit
        and cache_state(empty) == [],
        (jp.get("key"), je.get("key"), len(cop), len(coe), len(cof)),
    )
    text = open(s_path).read() if os.path.exists(s_path) else ""
    first = text.split("\n", 1)[0]
    k = (isa_stats.parse(s_path) if text else {}).get("lang", {})
    vgpr = je.get("resources", {}).get("vgpr")
    if disasm:
        ok = (
            first.startswith("; jitkc: the shipped code object, disassembled")
            and "\nlang:\n" in text
            and ("; NumVgprs: %s" % vgpr) in text
            and k.get("resources", {}).get("vgpr") == vgpr
            and (c != "ok" or ("\n__jitkc_fn_sq:\n" in text and "s_swappc" in text))
        )
    else:
        ok = first.startswith("; jitkc: LLVM's listing") and "checked against" in first
    check(
        "isa side output: %s: the %s"
        % (what, "disassembly" if disasm else "checked listing"),
        ok and k.get("totals", {}).get("instructions", 0) > 0,
        first[:300],
    )

print("%d failure(s)" % len(fails))
sys.exit(1 if fails else 0)
