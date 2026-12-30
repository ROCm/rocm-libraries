# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from _hostnumerics_test_support import *  # noqa: F403


class StructuredSparsityTests(unittest.TestCase):  # noqa: F405
    def test_oversized_empty_shapes_do_no_sparsity_or_metadata_work(self):
        maximum = int(np.iinfo(np.intp).max)
        for shape in ([maximum, 3, 0], [3, maximum, 0]):
            with self.subTest(shape=shape):
                # Excluding the zero axis would overflow even though no work exists.
                tensor = hv.Tensor.from_storage(
                    hv.ScalarType.Float32, hv.Layout(hv.Shape(shape), [0, 0, 0], 0), b""
                )
                pattern = hv.StructuredSparsityPattern(
                    axis=2,
                    group_size=4,
                    retained_elements=2,
                    selection=hv.FixedStructuredSparsitySelection([1, 3]),
                )
                result = hv.apply_structured_sparsity(
                    tensor, pattern, hv.LastDimensionFastest(), True
                )
                for output in (
                    result.pruned,
                    result.compressed,
                    result.retained_indices,
                    result.two_of_four_metadata,
                    hv.encode_two_of_four_metadata(result.retained_indices, 2),
                ):
                    self.assertEqual(output.shape, shape)
                    self.assertEqual(output.size, 0)
                    self.assertEqual(output.storage, b"")
                pattern.selection = hv.FixedStructuredSparsitySelection([1, 4])
                with self.assertRaisesRegex(RuntimeError, "fixed position"):
                    hv.apply_structured_sparsity(
                        tensor, pattern, hv.LastDimensionFastest(), True
                    )
                with self.assertRaisesRegex(RuntimeError, "input type must be UInt8"):
                    hv.encode_two_of_four_metadata(tensor, 2)

    def test_structured_sparsity_all_fixed_two_of_four_patterns(self):
        self.assertIsNone(hv.StructuredSparsitySliceRange().slice_count)
        values = np.arange(1, 17, dtype=np.float32).reshape(2, 8)
        retained_position_sets = (
            (0, 1),
            (0, 2),
            (1, 2),
            (0, 3),
            (1, 3),
            (2, 3),
        )

        for retained_positions in retained_position_sets:
            with self.subTest(retained_positions=retained_positions):
                pattern = hv.StructuredSparsityPattern(
                    axis=1,
                    group_size=4,
                    retained_elements=2,
                    selection=hv.FixedStructuredSparsitySelection(
                        list(retained_positions)
                    ),
                )
                result = hv.apply_structured_sparsity(
                    hv.copy_from_numpy(values, layout="compact"),
                    pattern,
                    hv.LastDimensionFastest(),
                    True,
                )

                expected_pruned = np.zeros_like(values)
                expected_compressed = np.empty((2, 4), dtype=np.float32)
                expected_indices = np.empty((2, 4), dtype=np.uint8)
                for row in range(values.shape[0]):
                    for group in range(2):
                        source = values[row, group * 4 : (group + 1) * 4]
                        for retained_index, position in enumerate(retained_positions):
                            expected_pruned[row, group * 4 + position] = source[
                                position
                            ]
                            expected_compressed[row, group * 2 + retained_index] = (
                                source[position]
                            )
                            expected_indices[row, group * 2 + retained_index] = position

                np.testing.assert_array_equal(
                    hv.decode_to_numpy(result.pruned), expected_pruned
                )
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(result.compressed), expected_compressed
                )
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(result.retained_indices), expected_indices
                )
                metadata = hv.encode_two_of_four_metadata(result.retained_indices, 1)
                nibble = retained_positions[0] | (retained_positions[1] << 2)
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(metadata),
                    np.full(
                        (2, 1),
                        nibble | (nibble << 4),
                        dtype=np.uint8,
                    ),
                )
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(result.two_of_four_metadata),
                    hv.decode_to_numpy(metadata),
                )

    def test_random_groups_follow_the_seed_and_slice_order(self):
        from itertools import combinations

        for width, keep, dtype, bits in (
            (4, 2, hv.ScalarType.UInt8, 8),
            (4, 2, hv.ScalarType.UInt4, 4),
            (7, 3, hv.ScalarType.Float6E3M2, 6),
        ):
            with self.subTest(width=width, dtype=dtype):
                # Axis 0 varies fastest across slices. The last group has no
                # partner for its high metadata nibble.
                groups = 19
                shape = (2, groups * width, 3)
                codes = np.arange(math.prod(shape)) % (1 << bits)
                tensor = hv.Tensor.from_storage(
                    dtype,
                    hv.Layout(hv.Shape(list(shape)), [3 * groups * width, 3, 1], 0),
                    pack_little_endian(codes.tolist(), bits),
                )
                seed = 0x5350415253453234
                pattern = hv.StructuredSparsityPattern(
                    axis=1,
                    group_size=width,
                    retained_elements=keep,
                    selection=hv.RandomStructuredSparsitySelection(seed),
                )
                result = hv.apply_structured_sparsity(
                    tensor, pattern, hv.Permutation([2, 1, 0]), width == 4
                )
                repeat = hv.apply_structured_sparsity(
                    tensor, pattern, hv.Permutation([2, 1, 0]), width == 4
                )
                self.assertEqual(repeat.pruned.storage, result.pruned.storage)
                self.assertEqual(repeat.compressed.storage, result.compressed.storage)
                self.assertEqual(
                    repeat.retained_indices.storage, result.retained_indices.storage
                )
                # Increasing bit masks independently define the position-set order.
                sets = sorted(
                    combinations(range(width), keep),
                    key=lambda positions: sum(1 << i for i in positions),
                )
                values = codes.reshape(shape)
                pruned = np.zeros_like(values)
                indices = np.empty((2, keep * groups, 3), dtype=np.uint8)
                compressed = np.empty_like(indices)
                metadata = np.zeros((2, (groups + 1) // 2, 3), dtype=np.uint8)
                for batch, row, group in np.ndindex(3, 2, groups):
                    index = (2 * batch + row) * groups + group
                    positions = sets[counter_random(seed, 0, index) % len(sets)]
                    source = group * width + np.array(positions)
                    dest = slice(group * keep, (group + 1) * keep)
                    indices[row, dest, batch] = positions
                    compressed[row, dest, batch] = values[row, source, batch]
                    pruned[row, source, batch] = values[row, source, batch]
                    if width == 4:
                        nibble = positions[0] | (positions[1] << 2)
                        metadata[row, group // 2, batch] |= nibble << (4 * (group % 2))
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(result.retained_indices), indices
                )
                for output, expected in (
                    (result.pruned, pruned),
                    (result.compressed, compressed),
                ):
                    self.assertEqual(
                        output.storage,
                        pack_little_endian(expected.ravel().tolist(), bits),
                    )
                if width == 4:
                    self.assertEqual(
                        result.two_of_four_metadata.storage, metadata.tobytes()
                    )
                else:
                    self.assertIsNone(result.two_of_four_metadata)

    def test_random_selection_with_over_a_billion_possible_sets(self):
        # The rank can be reconstructed without materializing all C(33,16) sets.
        values = np.arange(33, dtype=np.uint8)
        pattern = hv.StructuredSparsityPattern(
            axis=0,
            group_size=33,
            retained_elements=16,
            selection=hv.RandomStructuredSparsitySelection(0),
        )
        result = hv.apply_structured_sparsity(
            hv.copy_from_numpy(values, layout="compact"),
            pattern,
            hv.LastDimensionFastest(),
            False,
        )
        positions = hv.decode_to_numpy(result.retained_indices).tolist()
        self.assertEqual(positions, sorted(set(positions)))
        rank = sum(math.comb(p, i + 1) for i, p in enumerate(positions))
        self.assertEqual(rank, counter_random(0, 0, 0) % math.comb(33, 16))
        np.testing.assert_array_equal(hv.decode_to_numpy(result.compressed), positions)
        pattern.group_size = 34
        pattern.retained_elements = 17
        with self.assertRaisesRegex(RuntimeError, "too many retained-position sets"):
            hv.apply_structured_sparsity(
                hv.copy_from_numpy(np.arange(34, dtype=np.uint8), layout="compact"),
                pattern,
                hv.LastDimensionFastest(),
                False,
            )

    def test_structured_sparsity_handles_strided_input_and_packed_values(self):
        storage = np.full(20, -99.0, dtype=np.float32)
        logical = np.arange(1, 17, dtype=np.float32).reshape(2, 8)
        storage[0:8] = logical[0]
        storage[10:18] = logical[1]
        strided = hv.Tensor.from_storage(
            hv.ScalarType.Float32,
            hv.Layout(hv.Shape([2, 8]), [10, 1], 0),
            storage.tobytes(),
        )
        pattern = hv.StructuredSparsityPattern(
            axis=1,
            group_size=4,
            retained_elements=2,
            selection=hv.FixedStructuredSparsitySelection([1, 3]),
        )
        observed = hv.apply_structured_sparsity(
            strided, pattern, hv.LastDimensionFastest(), emit_two_of_four_metadata=False
        )
        expected = np.zeros_like(logical)
        expected[:, 1::4] = logical[:, 1::4]
        expected[:, 3::4] = logical[:, 3::4]
        np.testing.assert_array_equal(hv.decode_to_numpy(observed.pruned), expected)
        self.assertEqual(observed.pruned.strides, [8, 1])
        self.assertEqual(observed.compressed.strides, [4, 1])
        self.assertEqual(observed.retained_indices.strides, [4, 1])

        fp4_values = np.asarray(
            [[-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.5]],
            dtype=np.float32,
        )
        fp4 = hv.apply_structured_sparsity(
            hv.copy_from_numpy_converted(fp4_values, hv.ScalarType.Float4E2M1, CAST),
            pattern,
            hv.LastDimensionFastest(),
            emit_two_of_four_metadata=False,
        )
        expected_fp4 = np.zeros_like(fp4_values)
        expected_fp4[:, 1::4] = fp4_values[:, 1::4]
        expected_fp4[:, 3::4] = fp4_values[:, 3::4]
        np.testing.assert_array_equal(hv.decode_to_numpy(fp4.pruned), expected_fp4)
