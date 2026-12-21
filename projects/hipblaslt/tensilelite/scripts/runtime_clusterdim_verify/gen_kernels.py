#!/usr/bin/env python3
"""Generate the static and runtime ClusterDim kernels of one base yaml.

For a base config this emits, from the runtime_clusterdim worktree:
  static_cd{X}x{Y}.s  one kernel per fixed ClusterDim [X, Y] the Solution accepts
  runtime.s           one kernel with ClusterDim [-1, -1]
plus meta.json (kernel names, MT, threads, GSU support, rejected shapes).

Every fork parameter is pinned to its first value, so all kernels of a base
yaml share every parameter except ClusterDim. The overrides below apply to
every kernel alike:
  ClusterAIDMapping = -1     (AID remap is not runtime-aware yet)
  PrefetchGL2       = 0      (runtime ClusterDim rejects GL2 prefetch)
  TileProcessingStrategy = None  (runtime ClusterDim needs a non-persistent kernel)

The assembly is the emitter's raw output (canonical=False): nothing is renamed
or stripped, so it is exactly what goes onto the GPU.
"""
import argparse
import copy
import json
import os
import sys

WORKTREE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if "--worktree" in sys.argv:
    WORKTREE = os.path.abspath(sys.argv[sys.argv.index("--worktree") + 1])
for p in ("", "/tensilelite/Tests", "/tensilelite/Tests/unit",
          "/tensilelite/Tests/unit/characterization/_codegen"):
    sys.path.insert(0, WORKTREE + p)

RUNTIME = [-1, -1]
SHAPES = [[x, y] for x in range(1, 17) for y in range(1, 17)
          if 2 <= x * y <= 16 and (x, y) not in ((16, 1), (1, 16))]
OVERRIDES = {"ClusterAIDMapping": -1, "PrefetchGL2": 0, "TileProcessingStrategy": "None"}
# State keys allowed to differ between a static kernel and the runtime kernel.
SHAPE_KEYS = {"ClusterDim", "SolutionNameMin", "KernelNameMin", "SolutionIndex",
              "SolutionName", "KernelName", "codeObjectFile", "BaseName"}


def _pin(cfg, clusterDim, extra):
    """Pin every fork parameter to one value and apply ClusterDim + OVERRIDES + extra."""
    overrides = dict(OVERRIDES, **extra)
    cfg = copy.deepcopy(cfg)
    if os.environ.get("RCD_REJECT_REASON"):
        cfg.setdefault("GlobalParameters", {})["PrintSolutionRejectionReason"] = True
    problem = cfg["BenchmarkProblems"][0][1]
    seen = set()
    for section in ("BenchmarkCommonParameters", "ForkParameters"):
        for entry in problem.get(section) or []:
            for key, values in entry.items():
                if key == "ClusterDim":
                    entry[key] = [clusterDim]
                elif key in overrides:
                    entry[key] = [overrides[key]]
                elif isinstance(values, list) and values:
                    entry[key] = [values[0]]
                seen.add(key)
    fork = problem.setdefault("ForkParameters", [])
    if "ClusterDim" not in seen:
        fork.append({"ClusterDim": [clusterDim]})
    for key, value in overrides.items():
        if key not in seen:
            fork.append({key: [value]})
    return cfg


def _setup():
    from tensilelite.Common import GlobalParameters
    for gp in (GlobalParameters.globalParameters, GlobalParameters.defaultGlobalParameters):
        gp["CpuThreads"] = 1


def _generate(cfg, path):
    """Same path as config_harness.emit_kernels_from_config, keeping the kernel state."""
    import yaml
    import codegen_harness
    import config_harness as ch
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.Common.Types import DebugConfig

    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=None)
    assembler, iim = ch._toolchain_for("gfx1250")
    with ch._isolated_globals_with_isa(iim):
        sols = ch._solutions_from_config_unguarded(path, assembler, iim, limit_solutions=1)
        kernels = generateKernelObjectsFromSolutions(sols)
        if not kernels:
            return None, None
        if len(kernels) != 1:
            raise RuntimeError("%s: expected 1 kernel, got %d" % (path, len(kernels)))
        kernel = kernels[0]
        state = {k: copy.deepcopy(kernel[k]) for k in kernel.keys()}
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        base, src, err = codegen_harness.emit_prepared_kernels(kwa, [kernel], canonical=False)[0]
    if err != 0:
        raise RuntimeError("emit failed for %s (err %s)" % (path, err))
    state["BaseName"] = base
    return state, src.decode() if isinstance(src, (bytes, bytearray)) else src


def _summary(state):
    wg = state["WorkGroup"]
    return {
        "MT0": state["MacroTile0"], "MT1": state["MacroTile1"], "DepthU": state["DepthU"],
        "threads": wg[0] * wg[1] * wg[2], "wavefront": state["WavefrontSize"],
        "Multicast": bool(state.get("Multicast")), "GlobalSplitU": state["GlobalSplitU"],
        "ProblemType": str(state["ProblemType"].get("OperationType", "")),
        "Sparse": int(state["ProblemType"].get("Sparse", 0)),
    }


def _plain(state):
    def conv(v):
        try:
            json.dumps(v)
            return v
        except TypeError:
            return repr(v)
    return {k: conv(v) for k, v in state.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("yaml")
    ap.add_argument("out")
    ap.add_argument("--probe", action="store_true", help="only derive the runtime kernel state")
    ap.add_argument("--shapes", default="", help="comma list like 2x8,4x4 (default: all)")
    ap.add_argument("--worktree", default=WORKTREE, help="tensilelite dir whose codegen is used")
    ap.add_argument("--static-only", action="store_true", help="no [-1,-1] kernel (e.g. develop)")
    ap.add_argument("--problem", type=int, default=0,
                    help="index of the BenchmarkProblems entry to use (default: the first)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=YAML",
                    help="extra parameter for every kernel, e.g. 'MatrixInstruction=[16,16,128,1,1,8,4,2,2]'")
    args = ap.parse_args()

    import yaml
    extra = {}
    for item in args.set:
        key, value = item.split("=", 1)
        extra[key] = yaml.safe_load(value)

    _setup()
    from tensilelite import LibraryIO
    base = LibraryIO.read(args.yaml)
    base["BenchmarkProblems"] = [base["BenchmarkProblems"][args.problem]]
    os.makedirs(args.out, exist_ok=True)
    cfgDir = os.path.join(args.out, "cfg")
    os.makedirs(cfgDir, exist_ok=True)

    shapes = SHAPES
    if args.shapes:
        shapes = [list(map(int, s.split("x"))) for s in args.shapes.split(",")]
    meta = {"yaml": os.path.abspath(args.yaml), "worktree": args.worktree,
            "overrides": dict(OVERRIDES, **extra), "summary": None, "runtime": None,
            "static": {}, "rejected": [], "stateMismatch": {}}
    states = {}

    runtimePlain = None
    if not args.static_only:
        runtimeState, runtimeSrc = _generate(_pin(base, RUNTIME, extra), os.path.join(cfgDir, "runtime.yaml"))
        if runtimeState is None:
            sys.exit("%s: the runtime ClusterDim kernel was rejected" % args.yaml)
        meta["summary"] = _summary(runtimeState)
        if args.probe:
            print(json.dumps(meta["summary"]))
            return
        if not meta["summary"]["Multicast"]:
            sys.exit("%s: Multicast is off for this config, nothing to verify" % args.yaml)
        with open(os.path.join(args.out, "runtime.s"), "w") as f:
            f.write(runtimeSrc)
        meta["runtime"] = {"kernel": runtimeState["BaseName"]}
        runtimePlain = _plain(runtimeState)
        states["runtime"] = runtimePlain

    for x, y in shapes:
        name = "cd%dx%d" % (x, y)
        state, src = _generate(_pin(base, [x, y], extra), os.path.join(cfgDir, name + ".yaml"))
        if state is None:
            meta["rejected"].append(name)
            print("%-7s rejected by Solution" % name, flush=True)
            continue
        plain = _plain(state)
        states[name] = plain
        if meta["summary"] is None:
            meta["summary"] = _summary(state)
        diff = []
        if runtimePlain is not None:
            diff = sorted(k for k in set(plain) | set(runtimePlain)
                          if k not in SHAPE_KEYS and plain.get(k) != runtimePlain.get(k))
        if diff:
            meta["stateMismatch"][name] = diff
        with open(os.path.join(args.out, "static_%s.s" % name), "w") as f:
            f.write(src)
        meta["static"][name] = {"shape": [x, y], "kernel": state["BaseName"]}
        print("%-7s ok%s" % (name, ("  state differs: %s" % diff) if diff else ""), flush=True)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(args.out, "states.json"), "w") as f:
        json.dump(states, f, indent=1, sort_keys=True)
    print("generated %d static + %d runtime kernel, %d rejected" % (
        len(meta["static"]), 0 if args.static_only else 1, len(meta["rejected"])))


if __name__ == "__main__":
    main()
