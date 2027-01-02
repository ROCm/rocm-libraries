// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef DATA_SET_H
#define DATA_SET_H

#include "rocfft/rocfft.h"

#include <array>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

// Label distinguishing between input and output data sets where or
// when such distinction may be relevant.
enum class io_data_label
{
    INPUT,
    OUTPUT
};

// Part of a data set's stored data: all of it for non-planar array types, or
// either plane for planar ones.
enum class data_part
{
    ALL,
    REAL,
    IMAGINARY
};

enum class axis_scope
{
    length_only,
    batch_only,
};

/**
 * @return `io_data_label::OUTPUT` for the argument value `io_data_label::INPUT` and vice versa.
 * @throw An `std::invalid_argument` is thrown if `io` is not `io_data_label::INPUT`
 * nor `io_data_label::OUTPUT`.
 */
io_data_label other(io_data_label io);

/**
 * @return An `std::string` of value "input" (resp. "output") if `io` is
 * `io_data_label::INPUT` (resp. `io_data_label::OUTPUT`).
 * 
 * @throw An `std::invalid_argument` is thrown if `io` is not `io_data_label::INPUT`
 * nor `io_data_label::OUTPUT`.
 */
std::string to_str(io_data_label io);

constexpr bool is_real_domain(rocfft_transform_type fft_type, io_data_label io)
{
    return (fft_type == rocfft_transform_type_real_forward && io == io_data_label::INPUT)
           || (fft_type == rocfft_transform_type_real_inverse && io == io_data_label::OUTPUT);
}

constexpr bool is_hermitian_domain(rocfft_transform_type fft_type, io_data_label io)
{
    return (fft_type == rocfft_transform_type_real_forward && io == io_data_label::OUTPUT)
           || (fft_type == rocfft_transform_type_real_inverse && io == io_data_label::INPUT);
}

struct NodeMetaData;
class CC1DNode;

/**
 * @brief Describes a data set in a buffer: a hyper-rectangular logical index range
 * (full or partial) and the locations ("offsets") of its elements within the data
 * allocation. A `data_set_t` describes in-buffer data (including in-buffer
 * offset(s)) without holding any.
 *
 * The set of all logical coordinates in the data set is defined as the
 * Cartesian product between
 * - the set of logical "length" coordinates;
 * - the set of logical "batch" coordinates.
 * Elements having different batch coordinates are considered strictly independent
 * of one another.
 */
struct data_set_t
{
    /**
     * @brief Constructs a new `data_set_t` object with explicit member values.
     * 
     * @param[in] lower lower bounds along all axes of the logical index range
     * (lower bounds are included).
     * @param[in] upper upper bounds along all axes of the logical index range
     * (upper bounds are excluded).
     * @param[in] strides in-buffer strides associated with all axes of the
     * logical index range.
     * @param[in] batch_rank number of batch axes in the logical index range.
     * Default value is `1`.
     * 
     * @note All vector arguments implicitly consider that length axes are listed
     * first followed by `batch_rank` batch axes.
     * 
     * @throw An `std::invalid_argument` is thrown if any of the following is detected:
     * 
     * - the number of batch axes, i.e., `batch_rank`, or the (deduced) number of
     * length axes is `0`;
     * 
     * - `lower`, `upper`, and/or `strides` do not have the same size;
     * 
     * - any element of `lower` is found strictly larger than the corresponding
     *   element of `upper`.
     * 
     */
    data_set_t(const std::vector<size_t>& lower,
               const std::vector<size_t>& upper,
               const std::vector<size_t>& strides,
               size_t                     batch_rank = 1);

    /**
     * @brief Constructs a new `data_set_t` object capturing a full range of logical
     * indices with one batch axis.
     * 
     * @param[in] lengths spans of the logical index range along all length axes.
     * @param[in] strides in-buffer strides associated with all length axes.
     * @param[in] batch span of the logical index range along its batch axis.
     * @param[in] distance in-buffer stride associated with the batch axis.
     * @param[in] batch_rank total batch rank, including any trailing axes in
     * `lengths`/`strides` and the final `batch`/`distance` axis.
     * 
     * @throw An `std::invalid_argument` is thrown if `lengths` or `strides`
     * are empty or have different sizes.
     */
    static data_set_t full_range(const std::vector<size_t>& lengths,
                                 const std::vector<size_t>& strides,
                                 size_t                     batch,
                                 size_t                     distance,
                                 size_t                     batch_rank = 1);

    /**
     * @return The number of length axes.
     */
    size_t get_len_rank() const;
    /**
     * @return The number of batch axes.
     */
    size_t get_batch_rank() const;
    /**
     * @return The total number of axes (length and batch axes).
     */
    size_t get_full_rank() const;
    /**
     * @return The array type of the data set.
     * @throw std::logic_error if no array type was provided (see `has_array_type`).
     */
    rocfft_array_type get_array_type() const;
    /**
     * @return Whether an array type was provided for the data set.
     */
    bool has_array_type() const;
    /**
     * @return The precision of the data set.
     * @throw std::logic_error if no precision was provided (see `has_precision`).
     */
    rocfft_precision get_precision() const;
    /**
     * @return Whether a precision was provided for the data set.
     */
    bool has_precision() const;
    /**
     * @return The number of planes of the data set: `2` for planar array types,
     * `1` otherwise.
     * @throw std::logic_error if the array type is unset.
     */
    size_t num_planes() const;
    /**
     * @param[in] part part of the stored data: `data_part::ALL` (default) for non-planar
     * data sets, `data_part::REAL` or `data_part::IMAGINARY` for planar ones.
     * @return The in-buffer offset of `part` in the buffer holding it. Offsets are counted
     * in elements of the data set's array type and precision (see `element_byte_size`),
     * not in bytes.
     * @throw std::logic_error if the array type is unset.
     * @throw std::invalid_argument if `part` does not suit the array type.
     */
    size_t get_offset(data_part part = data_part::ALL) const;

    // Axis indices are flattened: length axes first, then batch axes.
    size_t axis_span(size_t axis) const;
    size_t axis_stride(size_t axis) const;
    bool   same_logical_range(const data_set_t& other) const;
    bool   same_batch_range(const data_set_t& other) const;

    // Set in-buffer properties without changing logical ranges or the embedding.
    void set_strides_and_distances(std::span<const size_t> values);
    void set_axis_stride(size_t axis, size_t stride);
    void reset_inbuffer(const data_set_t& other);

    // Derive a new stage range or give a new stage its element type.
    data_set_t with_axis_span(size_t axis, size_t span) const;
    data_set_t with_element_type(rocfft_array_type            type,
                                 rocfft_precision             precision,
                                 const std::array<size_t, 2>& offsets = {0, 0}) const;

    // Orders are relative to scope, and move spans, strides and embedding axes together.
    std::vector<size_t> axes_by_increasing_inbuffer_strides(axis_scope scope) const;
    void                reorder_axes(std::span<const size_t> order, axis_scope scope);
    /**
     * @return The in-buffer offsets of both planes (second entry is `0` for non-planar
     * array types). Offsets are counted in elements of the data set's array type and
     * precision (see `element_byte_size`), not in bytes.
     * @throw std::logic_error if the array type is unset.
     */
    std::array<size_t, 2> get_offsets() const;
    /**
     * @return The spans of the logical index range along all its axes (length followed by batch axes).
     */
    std::vector<size_t> lengths_and_batches() const;
    /**
     * @return The in-buffer strides associated with all axes (length followed by batch axes).
     */
    std::vector<size_t> strides_and_distances() const;
    /**
     * @return The upper bounds of the logical index range along all its axes (length and batch).
     */
    std::vector<size_t> upper() const;
    /**
     * @return The lower bounds of the logical index range along all its axes (length and batch).
     */
    std::vector<size_t> lower() const;
    /**
     * @return The spans of the logical index range along its length axes.
     */
    std::vector<size_t> lengths() const;
    /**
     * @return The in-buffer strides associated with length axes.
     */
    std::vector<size_t> strides() const;
    /**
     * @return The spans of the logical index range along its batch axes.
     */
    std::vector<size_t> batches() const;
    /**
     * @return The in-buffer strides associated with batch axes.
     */
    std::vector<size_t> distances() const;

    /**
     * @return The span of the logical index range along its (lone) batch axis.
     * 
     * @throw An `std::logic_error` is thrown if the object's number of batch axes is not 1.
     */
    size_t batch() const;

    /**
     * @return The in-buffer stride associated with the (lone) batch axis.
     * 
     * @throw An `std::logic_error` is thrown if the object's number of batch axes is not 1.
     */
    size_t distance() const;

    /**
     * @return `true` iff the logical index range is empty.
     */
    bool is_empty() const;

    /**
     * @return A vector of in-buffer strides that would make the data layout contiguous
     * in memory. If the current data set is found to be contiguous, this object's in-buffer
     * strides are returned unchanged. Otherwise, the returned values are such that the
     * innermost axis is given a unit in-buffer stride.
     */
    std::vector<size_t> contiguous_strides_and_distances() const;

    /**
     * @param[in] other data set which must be dimensionally consistent with this one
     * (same number of length and batch axes), must logically contain this data set's
     * very first element, and must have the same precision and array type (an unset
     * value only matches an unset value).
     * @param[in] part part of the stored data: `data_part::ALL` (default) for non-planar
     * data sets, `data_part::REAL` or `data_part::IMAGINARY` for planar ones.
     * 
     * @return The in-buffer offset (in elements of the data set's array type and
     * precision) for this data set's very first element in a buffer that observes the
     * `other` data set, i.e., `other.get_offset(part)` plus the relative offset from
     * `other`'s first element.
     * 
     * @throw An `std::logic_error` is thrown if `other`'s array type is unset.
     * @throw An `std::invalid_argument` is thrown if `other` is not dimensionally consistent
     * with this object, does not contain its very first element, has a different
     * precision or array type, or if `part` does not suit `other`'s array type.
     */
    size_t offset_in(const data_set_t& other, data_part part = data_part::ALL) const;

    /**
     * @param[in] other data set which must be dimensionally consistent with this one
     * (same number of length and batch axes) and must have the same precision and array
     * type (an unset value only matches an unset value).
     * 
     * @return `true` iff this data set represents a continuous chunk of `other`, i.e., iff
     * - both data sets have identical strides along all axes that have non-unit logical spans;
     * - both data sets have identical logical index ranges along all axes except
     *   for the `other`'s slowest-varying one;
     * - this data set's logical range is contained by the `other` along its slowest-varying axis.
     * 
     * @throw An `std::invalid_argument` is thrown if `other` is not dimensionally consistent
     * with this object or has a different precision or array type.
     */
    bool is_continuous_in(const data_set_t& other) const;

    /**
     * @return A string reporting this object's state, including its precision
     * ("unset" if not provided), array type (as `PrintArrayType` prints it), and the
     * offsets of its plane(s).
     */
    std::string str() const;

    /**
     * @return The volume of this object's hyper-rectangular logical index range.
     */
    size_t logical_count() const;

    /**
     * @return The offset-free span of in-buffer positions (in elements) covered by
     * this data set's elements (`0` if empty).
     */
    size_t inbuffer_span() const;

    /**
     * @param[in] part part of the stored data: `data_part::ALL` (default) for non-planar
     * data sets, `data_part::REAL` or `data_part::IMAGINARY` for planar ones.
     * @return The (minimum) number of elements the buffer holding `part` must hold to
     * store it, its offset included (see `get_offset` and `inbuffer_span`).
     * @throw An `std::logic_error` is thrown if the array type is unset, and an
     * `std::invalid_argument` if `part` does not suit the array type.
     */
    size_t buffer_element_count(data_part part = data_part::ALL) const;

    /**
     * @return The size in bytes of one element of the data set: 2, 4 or 8 bytes per real
     * component for half, single or double precision, doubled for interleaved complex
     * array types. For planar array types, this is the size of one real component
     * (elements are split across two planes).
     * @throw An `std::logic_error` is thrown if the precision or the array type
     * is unset or out of range.
     */
    size_t element_byte_size() const;

    /**
     * @param[in] part see `buffer_element_count`.
     * @return The (minimum) number of bytes required in the buffer holding `part`, i.e.,
     * `buffer_element_count(part) * element_byte_size()`.
     * @throw An `std::logic_error` is thrown if the precision or the array type
     * is unset, and an `std::invalid_argument` if `part` does not suit the array type.
     */
    size_t buffer_size_bytes(data_part part = data_part::ALL) const;

    /**
     * @return `true` iff the size in bytes of the buffer(s) holding this data set, i.e.,
     * `buffer_size_bytes(part)` for any `part` suiting the array type, can be represented
     * as a `size_t` value. No such buffer can exist otherwise, and members returning
     * in-buffer counts or sizes may overflow.
     * @throw An `std::logic_error` is thrown if this data set is not empty and its
     * precision or array type is unset.
     */
    bool has_representable_buffer_size() const;

    /**
     * @return The largest in-buffer position (in elements, relative to the start of the
     * buffer holding it, offsets included) of an element of the data set, over all its
     * parts (see `data_part`), i.e., the maximum over all parts of
     * `get_offset(part) + sum_d (span_d - 1) * stride_d` (equivalently, the maximum over
     * parts of `buffer_element_count(part) - 1`). Lower bounds do not contribute: as for
     * `buffer_element_count`, the logical range's first element sits at
     * `get_offset(part)`. `max_offset() - get_offset(part)` is thus the largest index
     * reached relative to the start of part `part`, for any part.
     * @note Computed in `size_t`, so values above 32-bit limits are represented exactly
     * (wrap-around beyond `size_t` is not detected).
     * @throw An `std::logic_error` is thrown if the logical index range is empty
     * (see `is_empty`) or if the array type is unset.
     */
    size_t max_offset() const;

    /**
     * @return The largest in-buffer stride (in elements) over all axes, length and batch
     * axes alike, including axes of unit or zero logical span (their strides are still
     * well-defined values a kernel may be given). `0` if the object has no axis.
     * @note Not bounded by `max_offset`: the stride of a unit-span axis may be arbitrarily
     * large without contributing to any position.
     */
    size_t max_stride() const;

    /**
     * @param[in] new_array_type array type to be given to the returned object.
     * @return A copy of this object reinterpreted as `new_array_type`, describing
     * the very same buffer bytes. The precision is never changed.
     * - Between non-real array types of the same format (interleaved or planar), or
     *   from real to real, this is a relabel: axes and offsets are kept.
     * - From real to interleaved complex/Hermitian: the bounds of length axis 0 are
     *   halved (its stride stays 1), all other strides and distances and the offset
     *   are halved, i.e., real element `2k` (resp. `2k + 1`) is the real (resp.
     *   imaginary) part of complex element `k`.
     * - From interleaved complex/Hermitian to real: the reverse, i.e., the bounds
     *   of length axis 0, all other strides and distances and the offset are doubled.
     * - From real to planar complex/Hermitian: with stride `s` along length axis 0
     *   and offset `o`, the bounds of length axis 0 are halved, its stride becomes
     *   `2s` and the offsets become `{o, o + s}`; nothing else changes, i.e., real
     *   element `2k` (resp. `2k + 1`) is element `k` of the real (resp. imaginary) part.
     * - From planar complex/Hermitian to real: the reverse, i.e., the bounds of
     *   length axis 0 are doubled, its stride is halved and the offset becomes
     *   `get_offset(data_part::REAL)`.
     *
     * @note A planar object obtained from real data describes two planes within
     * the real data's buffer: callers must give both planes that same buffer.
     * Likewise, reinterpreting planar data as real data is only meaningful if both
     * planes lie in the same buffer, which this function cannot verify.
     *
     * Embedded objects are supported iff their length axis 0 is the embedding data
     * set's length axis 0: the embedding map is kept and `get_embedding_data_set()`
     * of the result is the reinterpreted `get_embedding_data_set()` of this object
     * (up to the complex counterpart of a Hermitian array type, see
     * `get_embedding_data_set`).
     * @note Reinterpreting complex (or real) data as Hermitian asserts that the stored
     * data is the non-redundant part of a Hermitian-symmetric whole (the data set this
     * object describes or is part of), the rest being implied by the symmetry (e.g.,
     * after the last complex transform of a multi-dimensional real forward transform).
     * This structure cannot verify it: that is the caller's responsibility.
     * @throw An `std::invalid_argument` is thrown if this object's array type or
     * `new_array_type` is unset, if the request switches between interleaved and
     * planar formats, or, for requests between real and complex/Hermitian array
     * types, if this object is embedded with a length axis 0 that is not the
     * embedding's, or if:
     * - (real to complex/Hermitian) any bound of length axis 0 is odd;
     * - (real and interleaved) the stride of length axis 0 is not 1, or (from
     *   real only) any other stride or distance, or the offset is odd;
     * - (planar to real) the stride of length axis 0 is odd or
     *   `get_offset(data_part::IMAGINARY) != get_offset(data_part::REAL) + stride / 2`
     *   for that stride.
     */
    data_set_t reinterpret_as(rocfft_array_type new_array_type) const;

    /**
     * @param[in] real_inplace_padding flag setting the in-buffer stride of the first
     * non-contiguous axis to the value required in real domain for real, in-place
     * Discrete Fourier Transforms (see `full_range_reset`).
     * @return A data set with this object's logical range, precision and array type,
     * default contiguous in-buffer strides (possibly padded), zero offsets, and no
     * embedding.
     */
    data_set_t get_packed_data_set(bool real_inplace_padding = false) const;

    /**
     * @return `true` iff this object describes a contiguous data set, i.e., iff all
     * in-buffer elements between `get_offset(part)` and `buffer_element_count(part)`
     * (excluded) correspond to a distinct element in logical range (for all values of
     * `part` relevant to this object).
     */
    bool is_contiguous() const;

    /**
     * @param[in] other data set to be compared to this one.
     * @return `true` iff this object and `other` are strictly identical, including
     * their precisions, array types (an unset value only equals an unset value) and
     * offsets.
     */
    bool operator==(const data_set_t& other) const;

    /**
     * @param[in] other data set which must be dimensionally consistent with this one
     * (same number of length and batch axes).
     * @return `true` iff all axes of either data set cover the same logical index range.
     * 
     * @throw An `std::invalid_argument` is thrown if `other` has a different number of
     * batch axes, or a different number of length axes while having the same batch range.
     */
    bool has_same_logical_range_as(const data_set_t& other) const;

    /**
     * @param[in] other data set with as many length axes as this one.
     * @return `true` iff all length axes of either layout cover the same logical index range.
     *
     * @throw An `std::invalid_argument` is thrown if `other` has a different number of
     * length axes.
     */
    bool has_same_length_range_as(const data_set_t& other) const;

    /**
     * @param[in] other data set with as many batch axes as this one.
     * @return `true` iff all batch axes of either layout cover the same logical index range.
     *
     * @throw An `std::invalid_argument` is thrown if `other` has a different number of
     * batch axes.
     */
    bool has_same_batch_range_as(const data_set_t& other) const;

    /**
     * @param[in] first a data_set_t object
     * @param[in] second a data_set_t object that's dimensionally consistent with `first`
     * @return A data_set_t object capturing the intersection of the logical ranges
     * between `first` and `second`. The in-buffer strides of the constructed intersection
     * are set to their default contiguous values and its offsets are zero: it describes
     * a fresh contiguous buffer, regardless of where `first` and `second` start in theirs.
     * The returned object has the common precision and array type.
     * 
     * @throw An `std::invalid_argument` is thrown if `first` and `second` are not
     * dimensionally consistent, have different embeddings (if any), or have different
     * precisions or array types (an unset value only matches an unset value). Both
     * describe the same data: reinterpret either one (see `reinterpret_as`) beforehand
     * if needed.
     */
    static data_set_t make_contiguous_intersection_of(const data_set_t& first,
                                                      const data_set_t& second);

    /**
     * @brief Merges batch axes of all `data_sets` simultaneously, as long as some
     * pair of batch axes can be merged into one in every data set.
     *
     * Any pair of batch axes `(a, b)` is considered, regardless of their positions.
     * In a given data set, `a` may be merged as the outer axis over the inner axis
     * `b` iff `stride(a) == stride(b) * span(b)` or `a` is trivial (unit span and
     * zero lower bound). The merge is done iff it is valid with the same outer/inner
     * roles in every data set and neither axis is a length axis of the embedding
     * data set of any (embedded) data set. The merged axis has `b`'s stride, the
     * span `span(a) * span(b)` and the lower bound `lower(b) + span(b) * lower(a)`,
     * which keeps the in-buffer location of every logical element unchanged (partial
     * ranges included). It takes the position of the higher-indexed axis of the pair
     * and the other one is erased (embedding maps are updated accordingly). Merging
     * is repeated until no pair can be merged. Length axes are never modified.
     *
     * @param[in] data_sets data sets that must all be dimensionally consistent
     * with one another and have the same spans along all batch axes.
     * @return The compressed data sets, in the order of `data_sets` (empty if
     * `data_sets` is empty).
     *
     * @throw An `std::invalid_argument` is thrown if `data_sets` are not dimensionally
     * consistent with one another or have different spans along any batch axis.
     */
    static std::vector<data_set_t>
        compress_batch_axes_consistently_in(std::vector<data_set_t> data_sets);

    /**
     * @brief Merges length axes of all `data_sets` simultaneously, as long as some
     * pair of length axes can be merged into one in every data set.
     *
     * Same as `compress_batch_axes_consistently_in` with the roles of length and
     * batch axes swapped: only length axes are merged (with the same rules) and
     * batch axes are never modified. Unlike batch axes, length axes may have
     * different spans across `data_sets` (e.g., real vs. complex data): a pair of
     * length axes is merged only if both have the same spans in every data set.
     * Length axes of an embedded data set are length axes of its embedding data
     * set, so they are never merged.
     *
     * @param[in] data_sets data sets that must all be dimensionally consistent
     * with one another.
     * @return The compressed data sets, in the order of `data_sets` (empty if
     * `data_sets` is empty).
     *
     * @throw An `std::invalid_argument` is thrown if `data_sets` are not dimensionally
     * consistent with one another.
     */
    static std::vector<data_set_t>
        compress_length_axes_consistently_in(std::vector<data_set_t> data_sets);

    /**
     * @param[in] other data set against which ranks are to be compared
     * @return `true` if this data set is dimensionally consistent with `other` 
     */
    bool is_dimensionally_consistent_with(const data_set_t& other) const;

    /**
     * @return A permutation of the length axis indices sorted by increasing
     * in-buffer stride. For real and Hermitian data, axis 0 stays first regardless
     * of its stride, and the remaining axes are sorted by stride.
     * @throw std::logic_error if the array type is unset.
     */
    std::vector<size_t> length_axes_by_increasing_strides() const;

    /**
     * @brief Returns the corresponding input or output layout for an in-place
     * Fourier transform, inferred from this object's array type. All length axes
     * must have zero lower bounds.
     *
     * @param[in] other_innermost_length_is_odd Whether the returned layout's
     * innermost length is odd. Only used when converting Hermitian interleaved
     * to real.
     * @return The counterpart layout, or `std::nullopt` if the array type
     * (Hermitian planar), strides, or offset prevent an in-place transform.
     * Complex layouts are copied unchanged (same offsets in all planes). Real
     * and Hermitian interleaved layouts convert to each other, retain precision,
     * and scale the offset so that real offsets are twice the Hermitian ones
     * (returning `std::nullopt` if a real offset is odd).
     * 
     * @note This function does not verify if either data set is self-aliasing.
     * 
     * @warning Should not be used for distributed data sets, unless length axes are
     * all undistributed.
     * 
     * @throw std::logic_error if the data set is empty, has a nonzero length-axis
     * lower bound, or has an unset array type.
     * @throw std::invalid_argument if an even real innermost length is requested
     * for a Hermitian innermost length of 1 (which would give a real length of 0).
     */
    std::optional<data_set_t> get_other_inplace_data_set(bool other_innermost_length_is_odd
                                                         = false) const;

    /**
     * @return The data set corresponding to a (possibly) sub-dimensional data set
     * embedded in what the current object describes. 
     * 
     * @param[in] len_indices set of indices of the length axes of the current object
     * that define the length axes of the sub-dimensional data set of interest.
     * @note Relative ordering of length axes is unchanged in the returned object when
     * compared to this object's. Remaining length axes (of the current object) are
     * turned into batch axes (in the returned object).
     * @throw An `std::invalid_argument` exception is thrown if `len_indices` is empty,
     * or if any of the values in `len_indices` is out of bounds.
     * @note If `len_indices = {0, 1, ..., get_len_rank() - 1}`, this function is
     * equivalent to a simple copy of the current object.
     * @note The precision and offsets are passed through unchanged. So is the array type,
     * unless `len_indices` does not cover all length axes and the array type is Hermitian:
     * the result then gets the complex counterpart (`hermitian_*` -> `complex_*`), since
     * the Hermitian symmetry relates indices across all length axes jointly.
     */
    data_set_t get_data_set_for_len_axes(const std::set<size_t>& len_indices) const;

    /**
     * @return The data set in which the data set described by the current object is
     * embedded.
     * @note If this object is not representing the data layout of an embedded data set,
     * this function is equivalent to a simple copy of the current object.
     * @note The precision and offsets are passed through unchanged. So is the array type,
     * unless this object is embedded and its array type is Hermitian: the result then gets
     * the complex counterpart (`hermitian_*` -> `complex_*`), since a sub-data set's
     * symmetry does not carry over to its embedding.
     * @throw An `std::logic_error` exception is thrown if the object's embedding map is
     * found inconsistent.
     */
    data_set_t get_embedding_data_set() const;

    /**
     * @return An `std::vector<size_t>` of the length axis indices in the embedding data
     * set to which the current object's length axes correspond.
     * @note If this object is not representing the data layout of an embedded data set,
     * this function returns `{0, 1, ..., get_len_rank() - 1}`.
     * @throw An `std::logic_error` exception is thrown if the object's embedding map is
     * found inconsistent.
     */
    std::vector<size_t> corresponding_axes_in_embedding() const;

    /**
     * @return `true` iff the current object describes a data set embedded within
     * another, higher-dimensional one.
     */
    bool is_embedded() const;

    /**
     * @brief Splits a length axis into two length axes describing the same data.
     *
     * Length axis `dim`, of logical range [lower, upper) and in-buffer stride `s`, is
     * replaced by an inner length axis of full range [0, factor) and stride `s` (at
     * index `dim`) followed by an outer length axis of range [lower / factor,
     * upper / factor) and stride `factor * s` (at index `dim + 1`); former length axes
     * of index `> dim` are shifted by one. Logical coordinate `i` along `dim` maps to
     * `(i % factor, i / factor)` so every element keeps its in-buffer offset. Batch
     * axes are unchanged. If this object is embedded, the corresponding axis of the
     * embedding data set is split alike, i.e., the returned object's embedding layout
     * is the current embedding layout split along its corresponding axis.
     *
     * @param[in] dim index of the length axis to split.
     * @param[in] factor span of the inner axis. If omitted, the divisor of the logical
     * span `L = upper - lower` closest to `sqrt(L)` is used, ties going to the smaller
     * one (equivalently, the largest divisor `d` of `L` such that `d * d <= L`).
     * @return The split data set.
     *
     * @note A partial range along `dim` is representable after the split iff `lower`
     * and `upper` are both multiples of `factor`.
     *
     * @throw An `std::invalid_argument` is thrown if any of the following is detected:
     *
     * - `dim` is not smaller than `get_len_rank()`;
     *
     * - `factor` is omitted and `L` has no divisor other than 1 and `L` (`L` is 0, 1 or prime);
     *
     * - `factor` is 1, not smaller than `L`, or does not divide `L`;
     *
     * - `lower` (hence `upper`) is not a multiple of `factor`.
     */
    data_set_t split_length_axis(size_t dim, std::optional<size_t> factor = std::nullopt) const;

    //-------------------------------------------------------------------------
    //                        DEFAULT COPIES AND MOVES
    //-------------------------------------------------------------------------

    data_set_t(const data_set_t&) = default;
    data_set_t& operator=(const data_set_t&) = default;
    data_set_t(data_set_t&&)                 = default;
    data_set_t& operator=(data_set_t&&) = default;

    // Prevent ill-defined objects as much as possible by privatizing
    // content-modifying members and default constructor.
private:
    struct axis_t
    {
        size_t lower;
        size_t upper;
        size_t inbuffer_stride;

        inline bool has_same_logical_range_as(const axis_t& other) const
        {
            return lower == other.lower && upper == other.upper;
        }
        inline size_t logical_span() const
        {
            return upper - lower;
        }
        inline bool operator==(const axis_t& other) const
        {
            // stride is irrelevant when comparing two data sets' axes of unit logical range
            return has_same_logical_range_as(other)
                   && (logical_span() == 1 || inbuffer_stride == other.inbuffer_stride);
        }
        inline bool logically_contains(const size_t& coordinate) const
        {
            return lower <= coordinate && coordinate < upper;
        }

        inline bool logically_contains(const axis_t& other) const
        {
            return logically_contains(other.lower) && logically_contains(other.upper - 1);
        }
        inline bool empty() const
        {
            return lower == upper;
        }
    };

    data_set_t() = default;

    // Storing length and batch axes in two vectors is an internal representation
    // detail (hidden behind semantic accessors). It's preferred over a single flat
    // vector plus a batch_rank counter because the split *is* the rank bookkeeping.
    std::vector<axis_t> len_axes;
    std::vector<axis_t> batch_axes;

    // Array type and precision qualify the whole data set this object describes *or
    // is part of*: for a brick, that's its field. A Hermitian array type means that only
    // the non-redundant part is stored, the rest being implied by a symmetry defined with
    // respect to the whole (along each length axis, k mirrors to (L - k) mod L, L being
    // the whole data set's length), so it's only meaningful relative to the whole data
    // set. Therefore, for fields, only the owning field should set these, uniformly
    // across all its bricks (and its global data range), and possible reinterpretations
    // must always be field-wide.

    // Array type of the data set's elements; unset until provided.
    rocfft_array_type array_type = rocfft_array_type_unset;

    // In-buffer offsets of the data set's planes; offsets[1] == 0 unless planar.
    std::array<size_t, 2> offsets = {0, 0};

    // Marker for "no precision provided". Stored as the enum's underlying integer
    // type because rocfft_precision has no unset value and out-of-range enum
    // values are undefined behavior. Never exposed outside this struct.
    static constexpr std::underlying_type_t<rocfft_precision> precision_unset
        = std::numeric_limits<std::underlying_type_t<rocfft_precision>>::max();

    // Precision of the data set's elements; precision_unset until provided.
    std::underlying_type_t<rocfft_precision> precision = precision_unset;

    // If the current object captures the data layout for a sub-dimensional data set
    // embedded within another, an embedding map is required to keep track of which of
    // the current object's axes correspond to the embedding set's length axes. If
    // `embedding` has a value set, the current object captures the layout for data
    // embedded within a higher dimensional data set of rank `embedding->size()`, for
    // which the `j`-th length axis (`0 <= j < embedding->size()`) is the current
    // object's axis of (flattened) index `(*embedding)[j]`.
    std::optional<std::vector<size_t>> embedding;

    inline bool has_consistent_embedding() const;

    // Stores the underlying value of `p`; used by friends.
    void set_precision(rocfft_precision p);

    // The legacy kernel ABI used packed output spans to test collapse, permitting
    // unequal spans only when the merge did not change the shared final batch count.
    static void compress_batch_axes_consistently_in(std::span<data_set_t> data_sets,
                                                    bool                  legacy_packed_spans);
    static void compress_axes_consistently_in(std::span<data_set_t> data_sets,
                                              bool                  length_axes,
                                              bool                  legacy_packed_spans = false);

    /**
     * @brief Sets the array type of the data set.
     * @throw An `std::invalid_argument` is thrown (and nothing is modified) if
     * `offsets[1]` is not `0` while `new_array_type` is not planar.
     */
    void set_array_type(rocfft_array_type new_array_type);

    /**
     * @brief Sets the per-plane offsets of the data set.
     * @throw An `std::invalid_argument` is thrown (and nothing is modified) if
     * `new_offsets[1]` is not `0` while the current array type is not planar.
     */
    void set_offsets(std::array<size_t, 2> new_offsets);

    /**
     * @brief Sets the single in-buffer offset of a non-planar data set (second
     * entry remains `0`).
     * @throw An `std::invalid_argument` is thrown (and nothing is modified) if
     * the current array type is planar.
     */
    void set_offset(size_t new_offset);

    /**
     * @brief Implementation-simplifying helper accessor for the length and batch
     * axes of the data set.
     * 
     * @param[in] axis_idx flattened axis index in [0, get_full_rank() [
     * @return `len_axes[axis_idx]` if `axis_idx < get_len_rank()`,
     * `batch_axes[axis_idx - get_len_rank()]` otherwise.
     */
    const axis_t& operator[](size_t axis_idx) const;
    axis_t&       operator[](size_t axis_idx);

    /**
     * @return Flattened index of the data set's axis of largest in-buffer
     * stride (and non-trivial logical range)
     */
    size_t slowest_varying_axis() const;

    /**
     * @brief Resets the data set back to its default-constructed state (empty axes,
     * no embedding, zero offsets, unset array type and precision).
     */
    void clear();

    /**
     * @brief Shuffles the length axes of this data set such that, upon
     * return, `len_axes[dim]` is the former `len_axes[len_axis_order[dim]]`
     * 
     * @param[in] len_axis_order a vector that is a permutation of
     * `{0, 1, ..., get_len_rank() - 1}`
     *
     * @warning Unless trivial, this operation breaks consistency between this
     * object and (previously-created) embedded ones obtained from the current
     * object, if any. If this object is embedded itself, consistency with its
     * embedding data set is maintained under this re-ordering operation.
     * 
     * @throw An `std::invalid_argument` is thrown if `len_axis_order`
     * is not a permutation of `{0, 1, ..., get_len_rank() - 1}` or if it moves
     * axis 0 of real or Hermitian data.
     * An `std::logic_error` is thrown if the array type is unset.
     */
    void reorder_length_axes(const std::vector<size_t>& len_axis_order);

    /**
     * @brief Resets the object's layout (logical range, strides, offsets, and
     * embedding) to capture a full range of logical indices with either prescribed
     * or default strides and/or distance. Precision and array type are left untouched.
     * 
     * @param[in] lengths spans of the logical index range along all length axes.
     * @param[in] strides in-buffer strides associated with all length axes.
     * If empty, default in-buffer strides (enforcing in-buffer contiguity for
     * the innermost length axis) are set.
     * @param[in] batches spans of the logical index range along all batch axes.
     * @param[in] distances in-buffer strides associated with all batch axes.
     * If empty, default in-buffer strides deduced from the last length axis are
     * set.
     * @param[in] real_case_with_padding flag setting the in-buffer stride of the
     * data set's first non-contiguous axis to the value that is required in real
     * domain for real, in-place Discrete Fourier Transforms, if a default value
     * must be set. This flag is this irrelevant if `strides.size() > 1` or if
     * `lengths.size() == 1 && !distances.empty()`.
     * @param[in] new_offsets per-plane in-buffer offsets (defaults to `{0, 0}`).
     * 
     * @throw An `std::invalid_argument` is thrown if any of the following is detected:
     * 
     * - `lengths` or `batches` is empty;
     * 
     * - `strides` (resp. `distances`) is not empty and does not have the same
     * size as `lengths` (resp. `batches`);
     * 
     * - `new_offsets[1]` is non-zero while the current array type is not planar.
     */
    void full_range_reset(const std::vector<size_t>& lengths,
                          const std::vector<size_t>& strides,
                          const std::vector<size_t>& batches,
                          const std::vector<size_t>& distances,
                          bool                       real_case_with_padding,
                          std::array<size_t, 2>      new_offsets = {0, 0});

    /**
     * @return `true` iff length axis 0 must stay in place (real and Hermitian data).
     * @throw std::logic_error if the array type is unset.
     */
    bool must_pin_innermost_length_axis() const;

    // Friends that need access to private members and/or default constructor below.
    // -----------------------------------------------------------------------------
    // Strides/distances are set by users via descriptions before even knowing the
    // lengths/ranges
    friend rocfft_status rocfft_plan_description_set_data_layout(rocfft_plan_description,
                                                                 const rocfft_array_type,
                                                                 const rocfft_array_type,
                                                                 const size_t*,
                                                                 const size_t*,
                                                                 const size_t,
                                                                 const size_t*,
                                                                 const size_t,
                                                                 const size_t,
                                                                 const size_t*,
                                                                 const size_t);
    // Descriptions need access to private members to
    // - remove trivial axes (of unit logical range) from full and partial layouts upon finalization;
    // - possibly re-order relevant layouts' length axes by increasing in-buffer strides.
    friend struct rocfft_plan_description_t;
    // Fields need access to private members to erase or reorder length axes in their bricks'
    // layouts and to compare individual axes for undistributed-dimension detection.
    friend struct rocfft_field_t;
    // Node metadata supplies the array type and precision of its I/O layouts.
    friend struct NodeMetaData;
    // Temporary friend so Bluestein convolution-buffer layouts are typed.
    friend class CC1DNode;
    friend class TreeNode;
    // Kernel geometry uses an independent descriptor with ABI-specific ranks.
    friend class LeafNode;
    // rocfft-internal-test drives private members directly (see tests/data_set_test_access.h),
    // e.g., reorder_length_axes, or setting array types and precisions as friends do.
    friend struct data_set_test_access;
};

#endif // DATA_SET_H
