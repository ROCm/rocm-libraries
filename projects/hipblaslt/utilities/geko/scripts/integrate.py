# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Deploy tuned library logic as hipBLASLt local kernels.

Takes a directory of Equality library logic YAMLs, such as a geko workdir's
final_libs/ or full_libs/, builds it with TensileCreateLibrary, registers the
kernels with hipBLASLt and maps every ExactLogic size to its kernel. All of
it is saved in --deploy-dir, which is then the directory to name in
HIPBLASLT_LOCAL_KERNEL_LIBRARY.

Delegates to geko.pipeline.run_deploy; `geko --tune --deploy` and
`geko --search --deploy` run the same step on their own final_libs/.
"""

import argparse
import sys

from geko.paths import resolve_hipblaslt_path
from geko.pipeline import run_deploy


def main() -> None:
    """Parse CLI flags, then call run_deploy; exits 1 if the deployment failed."""
    parser = argparse.ArgumentParser(
        description=(
            "Build Equality library logic and deploy it as hipBLASLt local kernels, "
            "used on top of the shipped library without rebuilding hipBLASLt"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--hipblaslt",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "hipBLASLt checkout root, built with HIPBLASLT_ENABLE_LOCAL_KERNELS=ON "
            "(overrides auto-detection and $GEKO_HIPBLASLT_PATH). "
            "Auto-detected from this script's location when omitted."
        ),
    )
    parser.add_argument(
        "--lib-logic",
        dest="lib_logic",
        type=str,
        required=True,
        metavar="PATH",
        help=(
            "Directory of Equality library logic YAMLs to deploy, as written to "
            "final_libs/ or full_libs/ by geko. Each size in a file's ExactLogic "
            "is mapped to the kernel it names."
        ),
    )
    parser.add_argument(
        "--deploy-dir",
        dest="deploy_dir",
        type=str,
        required=True,
        metavar="PATH",
        help=(
            "Local kernel library directory, to name in HIPBLASLT_LOCAL_KERNEL_LIBRARY. "
            "Created if missing. Must be owned by the user running this and not be "
            "group- or world-writable. The built .dat and .co files are kept in its "
            "geko_build/ subdirectory."
        ),
    )
    parser.add_argument(
        "--device",
        "-d",
        type=int,
        default=0,
        help=(
            "GPU device ID to register the kernels through. They are saved for that "
            "kind of device (architecture, compute unit count and chip ID)."
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Logging verbosity: 0=WARNING, 1=INFO, 2=DEBUG",
    )

    args = parser.parse_args()

    hipblaslt_path = resolve_hipblaslt_path(
        explicit=args.hipblaslt, anchor=__file__, require_built=True
    )

    sys.exit(
        run_deploy(
            hipblaslt_path,
            args.lib_logic,
            args.deploy_dir,
            device=args.device,
            verbose=args.verbose,
        )
    )


if __name__ == "__main__":
    main()
