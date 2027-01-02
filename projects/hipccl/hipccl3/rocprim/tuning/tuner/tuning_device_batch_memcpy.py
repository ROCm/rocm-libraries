#!/usr/bin/env python3

# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

from typing import Any, Callable, Dict, OrderedDict
import sys

sys.path.append("../")

from tuner.base_tuner import BaseTuner, TunerArgs


class BatchMemcpyTuner(BaseTuner):
    @classmethod
    def _get_default_args(cls) -> TunerArgs:
        # The search space is too large to enumerate.
        return TunerArgs(
            algo_full_name="device_batch_memcpy",
            strategy="dual_annealing",
            max_fevals=300,
        )

    def __init__(self, args: TunerArgs):
        super().__init__(args)

    def _get_tune_params(self, types: Dict[str, Any]) -> OrderedDict:
        """Returns tuning parameters and their possible values as an OrderedDict.
        Each parameter maps to a list of valid values to explore during tuning.
        The order matches the constructor of batch_memcpy_config_params."""
        params = OrderedDict()
        # Thread- and warp-level kernel: block size and buffers per thread.
        params["block_size_x"] = [64, 128, 256, 512, 1024]
        params["ipt"] = [1, 2, 4, 8]
        # Items (bytes for memcpy) per thread of the thread-level copy.
        params["tlev_ipt"] = [1, 2, 4, 8, 16, 32]
        # Block-level kernel: block size and items (bytes for memcpy) per thread.
        params["blev_block_size"] = [64, 128, 256, 512, 1024]
        params["blev_ipt"] = [8, 16, 32, 64, 128]
        # Buffers larger than these sizes use the warp-level and block-level copy.
        params["wlev_size_threshold"] = [32, 64, 128, 256, 512]
        params["blev_size_threshold"] = [512, 1024, 2048, 4096]
        return params

    def _get_restrictions(self, types: Dict[str, Any]) -> Callable[[dict], bool]:
        """Constraints for what parameter combinations are valid during tuning"""

        def validate(params):
            block_size = params["block_size_x"]
            # Shared memory of the thread- and warp-level kernel, roughly: the buffers
            # sorted by size class (8 bytes each), and the larger of the buffer load and
            # the thread-level run-length decode and exchange (8 bytes per item).
            # shortcut: estimate without padding, configs over the limit fail to compile.
            shared_bytes = 8 * block_size * params["ipt"] + max(
                4 * block_size * params["ipt"],
                8 * block_size * (params["ipt"] + params["tlev_ipt"]),
            )
            return (
                shared_bytes <= 64 * 1024
                and params["wlev_size_threshold"] < params["blev_size_threshold"]
            )

        return validate

    def tune_all(self) -> None:
        """batch_memcpy picks its config with unsigned char, so only one type is tuned."""
        self.tune_type({"value_type": "int8_t"})


class Tuner(BatchMemcpyTuner):
    pass


if __name__ == "__main__":
    Tuner.cli()
