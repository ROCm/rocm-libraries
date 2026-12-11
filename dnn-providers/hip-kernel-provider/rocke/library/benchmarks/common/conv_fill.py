"""Input data of the forward conv benchmarks (``--fill``).

``uniform`` (the default): x and w ~ U(-1, 1).

``miopen``: MIOpenDriver's forward data (``driver/conv_driver.hpp``):
- x ~ U(0, 0.01);
- w ~ 0.01 * U(-1/3, 1/2) for fp16 (``conv::RanGenWeights<float16>`` shifts it positive), and
  0.01 * U(-1/2, 1/2) otherwise.

This lets rocke be timed on the same data distribution as MIOpenDriver; the time of a
power-bound loop can depend on the magnitude of its data.

The verify error is peak-normalised: max|out - ref| / max|ref|. The default floors the
denominator at 1, which is what makes it a relative error on U(-1, 1) data. Small-magnitude data
needs a floor near zero, or every output would pass; ``ref_floor`` gives the floor for the mode.
"""

import os

# DIRECTIONS: the directions a kernel label starts with (KernelIdentity.label()).
from kernels.conv.kernel_identity import DIRECTIONS

FILL_CHOICES = ("uniform", "miopen")

# ROCKE_FILL_NORMAL=<sigma>: every U(-1, 1) data draw of the conv benchmarks becomes N(0, sigma) instead
# (the reference library's --input-init/--delta-init normal(0,sigma); sigma 0.577 has U(-1, 1)'s variance). Set by
# environment so the sub-sweeps benchmark_conv_compare.py spawns inherit it.
_NORMAL_SIGMA = os.environ.get("ROCKE_FILL_NORMAL")
if _NORMAL_SIGMA:
    import torch as _torch

    _uniform = _torch.Tensor.uniform_

    def _uniform_or_normal(self, a=0.0, b=1.0, *, generator=None):
        if (float(a), float(b)) == (-1.0, 1.0):
            return self.normal_(0.0, float(_NORMAL_SIGMA), generator=generator)
        return _uniform(self, a, b, generator=generator)

    _torch.Tensor.uniform_ = _uniform_or_normal

_MODE = "uniform"


def set_mode(mode: str) -> None:
    global _MODE
    if mode not in FILL_CHOICES:
        raise ValueError(f"--fill {mode!r} not in {FILL_CHOICES}")
    _MODE = mode


def mode() -> str:
    return _MODE


def fill_x(t, generator=None):
    """Fill the input activations ``t`` in place; returns ``t``."""
    if _MODE == "miopen":
        return t.uniform_(0.0, 0.01, generator=generator)
    return t.uniform_(-1.0, 1.0, generator=generator)


def fill_w(t, dtype: str, generator=None):
    """Fill the weights ``t`` (of io dtype ``dtype``) in place; returns ``t``."""
    if _MODE == "miopen":
        lo, hi = (-1.0 / 3.0, 0.5) if dtype == "fp16" else (-0.5, 0.5)
        return t.uniform_(0.01 * lo, 0.01 * hi, generator=generator)
    return t.uniform_(-1.0, 1.0, generator=generator)


def fwd_operands(x_shape, w_shape, dtype: str, torch_dtype=None):
    """``(x, w)`` of a forward benchmark: new tensors of ``torch_dtype``
    (default fp32) of the given shapes, filled per the mode, x first (the
    draw order of the seeded RNG)."""
    import torch

    kw = {} if torch_dtype is None else {"dtype": torch_dtype}
    x = fill_x(torch.empty(*x_shape, **kw))
    return x, fill_w(torch.empty(*w_shape, **kw), dtype)


def ref_floor(direction: str = "fwd") -> float:
    """Floor of the reference peak in the peak-normalised verify error.

    ``--fill`` only sets the forward inputs; dgrad / wgrad stay on U(-1, 1),
    so their verify keeps the floor of 1."""
    return 1e-30 if _MODE == "miopen" and direction == "fwd" else 1.0


def add_argument(parser) -> None:
    parser.add_argument(
        "--fill",
        choices=FILL_CHOICES,
        default="uniform",
        help="forward input data: uniform = U(-1,1) (default); miopen = MIOpenDriver's "
        "x ~ U(0,0.01), w ~ 0.01*U(-1/3,1/2) (fp16) / 0.01*U(-1/2,1/2)",
    )


def _labels(label: str) -> tuple:
    """The full labels a ``--kernels-file`` entry names: a direction-prefixed
    label is itself only; a bare one (the label without its direction) is the
    label in every direction, since the runners match ``identity.label()``."""
    if label.startswith(tuple(f"{d}-" for d in DIRECTIONS)):
        return (label,)
    return tuple(f"{d}-{label}" for d in DIRECTIONS)


def load_kernels_file(path):
    """``--kernels-file``: ``None`` (no restriction) or ``{case key or "*": labels}``.
    A line is a kernel label (allowed for every case) or ``case_key<TAB>label``;
    a label may leave out its direction prefix (``fwd-`` ...) to name the
    kernel in every direction."""
    if not path:
        return None
    out: dict = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, _, label = line.rpartition("\t")
            key = key or "*"
            out.setdefault(key, set()).update(_labels(label))
    return out


def kernels_for(kernel_map, key: str) -> set:
    """The labels ``--kernels-file`` allows for case ``key``."""
    return kernel_map.get(key, set()) | kernel_map.get("*", set())
