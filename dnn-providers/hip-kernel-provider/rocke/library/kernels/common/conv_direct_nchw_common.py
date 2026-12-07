# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the native-NCHW direct conv families share.

The forward (:mod:`kernels.common.conv_direct_nchw_fwd`) and backward-data
(:mod:`kernels.common.conv_direct_nchw_dgrad`) families use the same MFMA
tiling -- one atom from the non-grouped family's table, ``waves_m x waves_n``
waves, a ``ck``-deep channel chunk staged in LDS -- and the same problem and
arch checks; the backward-weight family
(:mod:`kernels.common.conv_direct_nchw_wgrad`) shares the problem guards and
the masked-access offset. The C++ twin is
``rocke/instance_conv_direct_nchw_common_internal.hpp``.

Everything here is host-side (spec validation and derived geometry); nothing
emits IR.
"""

from __future__ import annotations

from typing import Optional, Tuple

from kernels.common.conv_direct_nongrouped import _ATOMS as ATOMS
from kernels.common.conv_direct_nongrouped import _I32_MAX as I32_MAX
from kernels.common.conv_direct_nongrouped import _OOB_BASE as OOB_BASE

__all__ = [
    "ALIGN",
    "ATOMS",
    "DTYPES",
    "I32_MAX",
    "OOB_BASE",
    "NchwMfmaTiling",
    "check_nchw_problem",
    "check_positive",
    "halo_vec",
    "max_operand_bytes",
    "is_valid_nchw_mfma_spec",
    "mfma_arch_reason",
]

#: Storage dtypes every native-NCHW family builds.
DTYPES = ("fp16", "bf16")
#: Elements in 16 bytes of a 16-bit dtype: one aligned run along ``w``.
ALIGN = 8


def halo_vec(h: int) -> int:
    """Width (elements) of the one aligned load that covers an ``h``-wide halo:
    the smallest power of two >= ``h``, at least one dword."""
    v = 2
    while v < h:
        v *= 2
    return v


def check_positive(**knobs) -> None:
    """``ValueError`` naming the first knob that is not an integer >= 1.

    Every tile, wave and chunk knob is a divisor somewhere in the derived
    geometry, so a validator calls this before computing any of it: a zero or
    negative knob is refused with a reason instead of dividing by zero (and
    in the C++ twin, instead of a SIGFPE)."""
    for name, v in knobs.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be a positive integer (got {v!r})")


def check_nchw_problem(p) -> None:
    """The problem guards of the native-NCHW forward and dgrad families:
    16-bit storage, one group, no dilation, stride 1 or 2."""
    if p.dtype not in DTYPES:
        raise ValueError(f"unsupported dtype {p.dtype!r} (16-bit storage only)")
    if p.groups != 1:
        raise ValueError("groups==1 only")
    if p.is_dilated:
        raise ValueError("dilation is not supported")
    if p.stride not in (1, 2):
        raise ValueError(f"stride {p.stride} not supported (1 or 2)")


def max_operand_bytes(p, eb: int = 2) -> int:
    """Bytes of the largest operand tensor (activations, weights, output) of
    the dense problem ``p``: each must end below :data:`OOB_BASE`."""
    return max(
        eb * p.N * p.total_c * p.H * p.W,
        eb * p.total_c * p.total_k * p.KH * p.KW,
        eb * p.N * p.total_k * p.Ho * p.Wo,
    )


def mfma_arch_reason(spec, arch: str) -> Optional[str]:
    """Why ``arch`` cannot run the already-validated :class:`NchwMfmaTiling`
    spec ``spec`` (its atom, wave size, block size or LDS), or ``None``."""
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    t, k = spec.atom_tile, spec.atom_k
    ab = "bf16" if spec.problem.dtype == "bf16" else "f16"
    if not target.mma.has_shape(a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=t, n=t, k=k):
        return f"missing mfma {spec.atom} {ab} on {arch}"
    if spec.wave_size != target.wave_size:
        return "wave size mismatch"
    if spec.threads_per_block > target.max_threads_per_block:
        return "too many threads for arch"
    if not target.fits_lds(spec.lds_bytes):
        return f"LDS {spec.lds_bytes} B exceeds {target.lds_capacity_bytes} B"
    return None


def is_valid_nchw_mfma_spec(spec, arch: str) -> Tuple[bool, str]:
    """``(ok, reason)`` of a forward or dgrad spec on ``arch``: the arch is
    known, ``spec.validate()`` passes, then :func:`mfma_arch_reason`."""
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
        spec.validate()
        why = mfma_arch_reason(spec, arch)
    except (ValueError, KeyError) as e:
        return False, str(e)
    return (False, why) if why else (True, "ok")


class NchwMfmaTiling:
    """Derived MFMA tiling of the forward and dgrad specs (a mixin for their
    frozen dataclasses). A subclass names its output-channel tile through
    :attr:`m_tiles_total` and carries ``atom``, ``wave_size``, ``tile_i``,
    ``tile_j``, ``ck``, ``waves_m``, ``waves_n`` and ``lds_pad``."""

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def atom_tile(self) -> int:
        return ATOMS[self.atom][0]

    @property
    def atom_k(self) -> int:
        return ATOMS[self.atom][1]

    @property
    def frag(self) -> int:
        return ATOMS[self.atom][2]

    @property
    def acc_per_lane(self) -> int:
        return self.atom_tile * self.atom_tile // self.wave_size

    @property
    def n_col_blocks(self) -> int:
        return self.tile_j // self.atom_tile

    @property
    def m_tiles_total(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def m_tiles_per_wave(self) -> int:
        return self.m_tiles_total // self.waves_m

    @property
    def rows_per_wave(self) -> int:
        return self.tile_i // self.waves_n

    @property
    def k_atoms(self) -> int:
        return self.ck // self.atom_k

    @property
    def threads_per_block(self) -> int:
        return self.waves_m * self.waves_n * self.wave_size

    @property
    def c_stride(self) -> int:
        return self.ck + self.lds_pad

    @staticmethod
    def _halo_vec(h: int) -> int:
        return halo_vec(h)

    def check_tiling(self, m_name: str, m_tile: int) -> Tuple[int, int]:
        """The tile / wave / chunk checks both families run once the problem
        guards pass, in their shared order; ``m_name`` / ``m_tile`` is the
        output-channel tile (``tile_k`` forward, ``tile_c`` dgrad). Returns
        ``(atom_tile, atom_k)``."""
        check_positive(
            tile_i=self.tile_i,
            tile_j=self.tile_j,
            **{m_name: m_tile},
            ck=self.ck,
            waves_m=self.waves_m,
            waves_n=self.waves_n,
            wave_size=self.wave_size,
        )
        if self.atom not in ATOMS:
            raise ValueError(f"unknown atom {self.atom!r}")
        t = self.atom_tile
        if self.tile_j % t or self.tile_j % ALIGN:
            raise ValueError(f"tile_j must be a multiple of {t} and {ALIGN}")
        if m_tile % t:
            raise ValueError(f"{m_name} must be a multiple of {t}")
        if self.m_tiles_total % self.waves_m:
            raise ValueError(f"{m_name} / atom not divisible by waves_m")
        if self.tile_i % self.waves_n:
            raise ValueError("tile_i not divisible by waves_n")
        if self.ck % self.atom_k or self.ck % ALIGN:
            raise ValueError(f"ck must be a multiple of {self.atom_k} and {ALIGN}")
        if self.stage_group not in (1, 2, 4, 8) or self.ck % self.stage_group:
            raise ValueError("stage_group must be 1/2/4/8 and divide ck")
        if self.lds_pad < 0 or self.lds_pad % ALIGN:
            raise ValueError(f"lds_pad must be a non-negative multiple of {ALIGN}")
        return t, self.atom_k
