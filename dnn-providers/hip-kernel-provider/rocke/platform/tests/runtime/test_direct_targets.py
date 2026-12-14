# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The direct code-object backend compiles for the targets its library reports,
refuses the others and the operations it does not lower as DirectUnsupported,
and compile_kernel then builds the kernel with COMGR."""

from __future__ import annotations

import struct

import pytest
from rocke.core.ir import F32, IRBuilder, PtrType
from rocke.helpers.compile import compile_kernel
from rocke.runtime import code_object
from rocke.runtime.code_object import CodeObjectError, DirectUnsupported
from rocke.runtime.direct_session import DirectSession

GFX950 = "amdgcn-amd-amdhsa--gfx950:sramecc+:xnack-"

_PROBE = """ckdsl.ir v1
kernel @target_probe {
  attrs { max_workgroup_size = i:64 }
  params {
    %Y : ptr<f32,global>
  }
  region @entry {
    %tid : i32 = gpu.thread_id (  ) { axis = s:"x" }
BODY    memref.global_store_typed ( %Y, %tid, %e ) { align = i:4 }
    cf.return (  )
  }
}
"""
_SUPPORTED = _PROBE.replace("BODY", "    %e : f32 = arith.bitcast ( %tid )\n")
_PERMLANE = _PROBE.replace(
    "BODY",
    "    %p : i32 = tile.permlane64 ( %tid )\n    %e : f32 = arith.bitcast ( %p )\n",
)


def _require_direct_library() -> None:
    if code_object._direct_library_path() is None:
        pytest.skip("build the Rust cdylib or set ROCKE_CODEOBJ_DIRECT_LIB")
    if "gfx950" not in code_object.direct_supported_targets():
        pytest.skip("the direct library predates gfx950")


def _e_flags(hsaco: bytes) -> int:
    assert hsaco.startswith(b"\x7fELF")
    return struct.unpack_from("<I", hsaco, 48)[0]


def _text(hsaco: bytes) -> bytes:
    """The bytes of the ``.text`` section."""
    shoff, shentsize, shnum, shstrndx = struct.unpack_from("<Q", hsaco, 0x28) + struct.unpack_from("<HHH", hsaco, 0x3A)
    sections = [struct.unpack_from("<IIQQQQ", hsaco, shoff + i * shentsize) for i in range(shnum)]
    names = sections[shstrndx]
    for name, _kind, _flags, _addr, offset, size in sections:
        end = hsaco.index(b"\0", names[4] + name)
        if hsaco[names[4] + name : end] == b".text":
            return hsaco[offset : offset + size]
    raise AssertionError("no .text section")


_TARGETS = ["gfx1151", "gfx950", "gfx1201", "gfx12-generic"]


def test_the_library_reports_its_targets() -> None:
    _require_direct_library()
    assert code_object.direct_supported_targets() == _TARGETS
    isas = code_object.supported_isas("direct")
    assert isas == [f"amdgcn-amd-amdhsa--{target}" for target in _TARGETS]
    info = code_object.loaded_compiler_info("direct")
    assert info is not None and info.details["supported_targets"] == _TARGETS


def test_gfx950_compiles_through_the_target_entry() -> None:
    _require_direct_library()
    hsaco, _timings, _info, diagnostics = code_object.build_direct_rocke_ir_hsaco(
        _SUPPORTED, isa=GFX950
    )
    assert _e_flags(hsaco) == 0x54F
    assert diagnostics.startswith("instructions=")
    gfx1151, _timings, _info, _diagnostics = code_object.build_direct_rocke_ir_hsaco(
        _SUPPORTED
    )
    assert _e_flags(gfx1151) != 0x54F


def test_gfx12_targets_compile_through_the_target_entry() -> None:
    _require_direct_library()
    gfx1201, _timings, _info, diagnostics = code_object.build_direct_rocke_ir_hsaco(
        _SUPPORTED, isa="amdgcn-amd-amdhsa--gfx1201"
    )
    # EF_AMDGPU_MACH_AMDGCN_GFX1201.
    assert _e_flags(gfx1201) == 0x4E
    assert diagnostics.startswith("instructions=")
    generic, _timings, _info, diagnostics = code_object.build_direct_rocke_ir_hsaco(
        _SUPPORTED, isa="amdgcn-amd-amdhsa--gfx12-generic"
    )
    # EF_AMDGPU_MACH_AMDGCN_GFX12_GENERIC with generic version 1, in a code
    # object of version 6 (ELF ABI version 4), as the generic processor needs.
    assert _e_flags(generic) == 0x0100_0059
    assert generic[8] == 4 and gfx1201[8] == 4
    assert b"amdgcn-amd-amdhsa--gfx12-generic" in generic
    assert diagnostics.startswith("instructions=")
    # The same code under either processor.
    assert _text(generic) == _text(gfx1201)
    with DirectSession(worker_threads=1, isa="amdgcn-amd-amdhsa--gfx12-generic") as session:
        assert session.compile(_SUPPORTED)[0] == generic


def test_gfx1200_is_refused() -> None:
    """No direct code object has run on a gfx1200: the name is no target."""
    _require_direct_library()
    with pytest.raises(DirectUnsupported, match="gfx1200"):
        code_object.build_direct_rocke_ir_hsaco(_SUPPORTED, isa="amdgcn-amd-amdhsa--gfx1200")
    with pytest.raises(DirectUnsupported):
        DirectSession(isa="amdgcn-amd-amdhsa--gfx1200")


def test_unsupported_targets_and_operations_are_direct_unsupported() -> None:
    _require_direct_library()
    with pytest.raises(DirectUnsupported, match="gfx942"):
        code_object.build_direct_rocke_ir_hsaco(
            _SUPPORTED, isa="amdgcn-amd-amdhsa--gfx942"
        )
    with pytest.raises(DirectUnsupported, match="ROCKE_DIRECT_UNSUPPORTED"):
        code_object.build_direct_rocke_ir_hsaco(_PERMLANE, isa=GFX950)
    # gfx1151 lowers the same operation.
    code_object.build_direct_rocke_ir_hsaco(_PERMLANE)
    # Broken IR is an error, not an unsupported kernel.
    broken = _SUPPORTED.replace("( %tid )\n", "( %nope )\n")
    with pytest.raises(CodeObjectError) as raised:
        code_object.build_direct_rocke_ir_hsaco(broken, isa=GFX950)
    assert not isinstance(raised.value, DirectUnsupported)


def test_sessions_compile_for_their_target() -> None:
    _require_direct_library()
    plain = code_object.build_direct_rocke_ir_hsaco(_SUPPORTED, isa=GFX950)[0]
    with DirectSession(worker_threads=1, isa=GFX950) as session:
        assert session.compile(_SUPPORTED)[0] == plain
        with pytest.raises(DirectUnsupported):
            session.compile(_PERMLANE)
    with pytest.raises(DirectUnsupported):
        DirectSession(isa="amdgcn-amd-amdhsa--gfx942")


def _scale_kernel():
    b = IRBuilder("direct_target_scale")
    b.kernel.attrs["max_workgroup_size"] = 64
    x = b.param("X", PtrType(F32, "global"), noalias=True, readonly=True, align=16)
    y = b.param("Y", PtrType(F32, "global"), noalias=True, writeonly=True, align=16)
    tid = b.thread_id_x()
    b.global_store(y, tid, b.fmul(b.global_load_f32(x, tid), b.const_f32(2.0)), align=4)
    return b.kernel


def _asm_kernel():
    # tile.inline_asm with an instruction of its own syntax (SDWA): COMGR
    # assembles it; the direct compiler's assembler refuses it.
    b = IRBuilder("direct_target_asm")
    b.kernel.attrs["max_workgroup_size"] = 64
    x = b.param("X", PtrType(F32, "global"), noalias=True, readonly=True, align=16)
    y = b.param("Y", PtrType(F32, "global"), noalias=True, writeonly=True, align=16)
    tid = b.thread_id_x()
    moved = b.inline_asm(
        "v_mov_b32_sdwa $0, $1 dst_sel:WORD_1", "=v,v", [b.global_load_f32(x, tid)], F32
    )
    b.global_store(y, tid, moved, align=4)
    return b.kernel


def test_compile_kernel_falls_back_to_comgr_for_what_direct_refuses() -> None:
    _require_direct_library()
    if code_object.loaded_compiler_info("comgr") is None:
        pytest.skip("COMGR is not available")
    direct = compile_kernel(
        _scale_kernel(), arch="gfx950", code_object_backend="direct"
    )
    assert (direct.code_object_backend, direct.direct_fallback) == ("direct", "")
    assert _e_flags(direct.hsaco) == 0x54F
    fallback = compile_kernel(
        _asm_kernel(), arch="gfx950", code_object_backend="direct"
    )
    assert fallback.code_object_backend == "comgr"
    assert "ROCKE_DIRECT_UNSUPPORTED" in fallback.direct_fallback
    assert fallback.llvm_text and b"direct_target_asm" in fallback.hsaco
    assert _e_flags(fallback.hsaco) & 0xFF == 0x4F
    # A target the library does not compile for goes to COMGR too.
    other = compile_kernel(_scale_kernel(), arch="gfx942", code_object_backend="direct")
    assert other.code_object_backend == "comgr" and "gfx942" in other.direct_fallback


def test_a_kernels_direct_levers_apply_to_its_compile_only(monkeypatch) -> None:
    """``attrs["direct_levers"]`` turns its levers on for that one compile, as ROCKE_DIRECT_LEVERS would,
    and leaves the environment alone."""
    import os

    _require_direct_library()
    monkeypatch.delenv("ROCKE_DIRECT_LEVERS", raising=False)
    tagged = _scale_kernel()
    tagged.attrs["direct_levers"] = "litreuse+litshare"
    via_attr = compile_kernel(tagged, arch="gfx950", code_object_backend="direct")
    assert via_attr.code_object_backend == "direct", via_attr.direct_fallback
    assert "ROCKE_DIRECT_LEVERS" not in os.environ
    monkeypatch.setenv("ROCKE_DIRECT_LEVERS", "litreuse,litshare")
    via_env = compile_kernel(
        _scale_kernel(), arch="gfx950", code_object_backend="direct"
    )
    assert via_attr.hsaco == via_env.hsaco
    # The environment's levers stay when the kernel names its own.
    tagged = _scale_kernel()
    tagged.attrs["direct_levers"] = ["minmax"]
    compile_kernel(tagged, arch="gfx950", code_object_backend="direct")
    assert os.environ["ROCKE_DIRECT_LEVERS"] == "litreuse,litshare"


def test_direct_levers_become_the_kernels_dlevers_on_a_copy() -> None:
    """The compiler reads a kernel's levers from its ``dlevers`` attribute, never from a mutated environment."""
    from rocke.core.ir import LEVER_SCOPE_ATTR
    from rocke.core.ir_serialize import serialize
    from rocke.helpers.compile import with_direct_levers

    kernel = _scale_kernel()
    assert with_direct_levers(kernel, []) is kernel
    tagged = with_direct_levers(kernel, ["acqfence", "litreuse"])
    assert LEVER_SCOPE_ATTR not in kernel.attrs
    assert tagged.attrs[LEVER_SCOPE_ATTR] == "acqfence,litreuse"
    assert f'{LEVER_SCOPE_ATTR}=s:"acqfence,litreuse"' in serialize(tagged).replace(
        " = ", "="
    )
    # The kernel's own dlevers stay first, so its `-name` still turns that lever off.
    kernel.attrs[LEVER_SCOPE_ATTR] = "-litreuse"
    merged = with_direct_levers(kernel, ["litreuse", "litshare"])
    assert merged.attrs[LEVER_SCOPE_ATTR] == "-litreuse,litreuse,litshare"
    assert kernel.attrs[LEVER_SCOPE_ATTR] == "-litreuse"
    # A malformed dlevers is passed through for the compiler to refuse.
    kernel.attrs[LEVER_SCOPE_ATTR] = 1
    assert with_direct_levers(kernel, ["litreuse"]) is kernel


def test_a_malformed_kernel_dlevers_is_an_error_not_a_fallback() -> None:
    """A non-string ``dlevers`` would drop the levers silently under COMGR, so the direct compiler refuses it."""
    from rocke.core.ir import LEVER_SCOPE_ATTR

    _require_direct_library()
    kernel = _scale_kernel()
    kernel.attrs[LEVER_SCOPE_ATTR] = 1
    with pytest.raises(CodeObjectError, match="dlevers must be a string"):
        compile_kernel(kernel, arch="gfx950", code_object_backend="direct")


def test_an_unknown_environment_lever_is_an_error(monkeypatch) -> None:
    """A misspelled ROCKE_DIRECT_LEVERS name is refused rather than building the lever-off code."""
    _require_direct_library()
    monkeypatch.setenv("ROCKE_DIRECT_LEVERS", "litreuse,nosuchlever")
    with pytest.raises(CodeObjectError, match="nosuchlever"):
        compile_kernel(_scale_kernel(), arch="gfx950", code_object_backend="direct")


def test_strict_mode_turns_a_refusal_into_an_error(monkeypatch) -> None:
    """``ROCKE_DIRECT_STRICT=1``: a kernel the direct compiler refuses raises instead of falling back."""
    _require_direct_library()
    monkeypatch.setenv("ROCKE_DIRECT_STRICT", "1")
    with pytest.raises(DirectUnsupported):
        compile_kernel(_asm_kernel(), arch="gfx950", code_object_backend="direct")


def _scoped_scale_kernel(levers):
    b = IRBuilder("direct_target_scale")
    b.kernel.attrs["max_workgroup_size"] = 64
    x = b.param("X", PtrType(F32, "global"), noalias=True, readonly=True, align=16)
    y = b.param("Y", PtrType(F32, "global"), noalias=True, writeonly=True, align=16)
    with b.lever_scope(levers):
        tid = b.thread_id_x()
        b.global_store(
            y, tid, b.fmul(b.global_load_f32(x, tid), b.const_f32(2.0)), align=4
        )
    return b.kernel


def test_lever_scopes_mark_their_ops_and_nothing_else() -> None:
    """``IRBuilder.lever_scope`` puts ``dlevers`` on the ops emitted inside only; an empty scope adds nothing."""
    from rocke.core.ir_serialize import serialize

    kernel = _scoped_scale_kernel(["nofence", "-loadorder"])
    scoped = [op for op in kernel.body.ops if "dlevers" in op.attrs]
    assert scoped and all(op.attrs["dlevers"] == "nofence,-loadorder" for op in scoped)
    assert all("dlevers" not in op.attrs for op in kernel.body.ops if op not in scoped)
    assert 'dlevers = s:"nofence,-loadorder"' in serialize(kernel)
    assert serialize(_scoped_scale_kernel(None)) == serialize(_scale_kernel())
    assert serialize(_scoped_scale_kernel("")) == serialize(_scale_kernel())
    # Nested scopes: the inner one wins inside, the outer one is back after it.
    b = IRBuilder("nested")
    with b.lever_scope("a"):
        b.thread_id_x()
        with b.lever_scope("b+c"):
            b.thread_id_x()
        b.thread_id_x()
    assert [op.attrs.get("dlevers") for op in b.kernel.body.ops] == ["a", "b,c", "a"]


def test_lever_scopes_leave_the_llvm_lowering_alone() -> None:
    """COMGR builds ignore the scopes: the same LLVM text with and without."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    plain = lower_kernel_to_llvm(_scale_kernel(), arch="gfx950", llvm_flavor="llvm22")
    scoped = lower_kernel_to_llvm(
        _scoped_scale_kernel("nofence,litreuse"), arch="gfx950", llvm_flavor="llvm22"
    )
    assert plain == scoped


def test_a_scope_over_every_op_is_the_kernels_levers(monkeypatch) -> None:
    """Scoping every op with levers L builds what ``ROCKE_DIRECT_LEVERS=L`` does; ``-L`` scopes undo L."""
    _require_direct_library()
    monkeypatch.delenv("ROCKE_DIRECT_LEVERS", raising=False)
    levers = "litreuse,litshare,minmax,vmemfirst"
    scoped = compile_kernel(
        _scoped_scale_kernel(levers), arch="gfx950", code_object_backend="direct"
    )
    assert scoped.code_object_backend == "direct", scoped.direct_fallback
    monkeypatch.setenv("ROCKE_DIRECT_LEVERS", levers)
    via_env = compile_kernel(
        _scale_kernel(), arch="gfx950", code_object_backend="direct"
    )
    assert scoped.hsaco == via_env.hsaco
    off = ",".join("-" + x for x in levers.split(","))
    undone = compile_kernel(
        _scoped_scale_kernel(off), arch="gfx950", code_object_backend="direct"
    )
    monkeypatch.delenv("ROCKE_DIRECT_LEVERS")
    plain = compile_kernel(_scale_kernel(), arch="gfx950", code_object_backend="direct")
    assert undone.hsaco == plain.hsaco
