# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import itertools
import subprocess
import sys

import numpy as np


def numpy_results(strides):
    storage = np.arange(-32, 32, dtype=np.int32)
    for row, column in strides:
        source = np.ndarray(
            shape=(2, 3),
            dtype=storage.dtype,
            buffer=storage,
            offset=32 * storage.itemsize,
            strides=(row * storage.itemsize, column * storage.itemsize),
        )
        for operation, expected in (
            ("convert", source.astype(np.float32)),
            ("expand_dims", np.expand_dims(source, 1)),
            ("broadcast", np.broadcast_to(source, (2, 2, 3))),
            ("pad", np.pad(source, ((0, 1), (0, 2)))),
            ("permute", source.transpose(1, 0)),
        ):
            yield f"{operation}, strides {(row, column)}", expected


def main(probe):
    strides = list(itertools.product(range(-8, 9, 2), repeat=2))
    output = subprocess.run(
        [probe],
        input="".join(f"{row} {column}\n" for row, column in strides),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    for line, (case, expected) in zip(
        output.stdout.splitlines(), numpy_results(strides), strict=True
    ):
        dtype, rank, *data = line.split()
        rank = int(rank)
        shape = tuple(map(int, data[:rank]))
        dtype = {"f32": np.dtype(np.float32), "i32": np.dtype(np.int32)}[dtype]
        assert dtype == expected.dtype, case
        assert shape == expected.shape, case
        result = np.array(data[rank:], dtype=dtype).reshape(shape)
        np.testing.assert_array_equal(result, expected, err_msg=case)
    print(f"Five operations matched NumPy on all {len(strides)} signed-stride layouts.")


if __name__ == "__main__":
    main(sys.argv[1])
