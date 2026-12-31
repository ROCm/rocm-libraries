# Changelog for RPP

Full documentation for RPP is available at [https://rocm.docs.amd.com/projects/rpp/en/latest](https://rocm.docs.amd.com/projects/rpp/en/latest)

## (Unreleased) RPP 3.3.0

### Added

- rocFFT acceleration for the HIP audio spectrogram, with plan caching. rocFFT is loaded at runtime with `dlopen` and is not a build dependency. It is packaged as a soft dependency (`Recommends` on Debian, `Suggests` on RPM). If `librocfft.so.0` cannot be loaded, the HIP spectrogram returns `RPP_ERROR_NOT_IMPLEMENTED`. All other functions are unaffected.
- An in-house CPU FFT for the audio spectrogram. This replaces the FFTS dependency.
- Support for gfx1251
- Intra-image multithreading support for HOST backend geometric operators: Resize, Rotate, Warp Affine, Warp Perspective, Fisheye, Lens Correction, Remap, Resize Crop Mirror, Resize Mirror Normalize, and Crop Mirror Normalize.
- U8 to F32 and I8 to F32 support for `rppt_normalize`, on both backends.
- HIP support for writing a 3D NHWC source of `rppt_normalize` as NCHW.
- HIP support for `rppt_bayer_to_rgb`. It previously returned `RPP_ERROR_NOT_IMPLEMENTED` on the HIP backend.
- HIP support for `rppt_color_jitter`. It previously returned `RPP_ERROR_NOT_IMPLEMENTED` on the HIP backend.
- Every `RpptInterpolationType` for `rppt_resize_crop_mirror` and `rppt_resize_mirror_normalize` on both backends. They previously returned `RPP_ERROR_NOT_IMPLEMENTED` for anything but bilinear.
- F16 and I8 support for `rppt_flip_voxel`, on both backends.
- F16 support for `rppt_tensor_add_tensor`, `rppt_tensor_subtract_tensor`, `rppt_tensor_multiply_tensor` and `rppt_tensor_divide_tensor`, on both backends.

### Changed

- Audio augmentations are now always enabled. The `RPP_AUDIO_SUPPORT` CMake option has been removed.
- `rppt_spectrogram` returns `RPP_ERROR_INVALID_ARGUMENTS` when `power` is not 1 or 2, when `windowLength` or `windowStep` is not positive, or when `nfft` is nonzero and smaller than `windowLength`.
- `rppt_bitwise_and`, `rppt_bitwise_not`, `rppt_bitwise_or`, `rppt_bitwise_xor`, `rppt_blend`, `rppt_brightness`, `rppt_color_jitter`, `rppt_contrast`, `rppt_copy`, `rppt_exposure`, `rppt_gamma_correction`, `rppt_lut`, `rppt_magnitude`, `rppt_phase`, `rppt_posterize`, `rppt_solarize` and `rppt_threshold` return `RPP_ERROR_INVALID_SRC_CHANNELS` when the channel count is not 1 or 3, and `rppt_channel_permute`, `rppt_color_cast`, `rppt_color_temperature`, `rppt_color_twist`, `rppt_hue` and `rppt_saturation` return it when the channel count is not 3. Previously these ops returned `RPP_ERROR_INVALID_CHANNELS` or did not check the channel count. `rppt_channel_permute` and `rppt_color_jitter` now also return `RPP_ERROR_INVALID_SRC_LAYOUT` or `RPP_ERROR_INVALID_DST_LAYOUT` for layouts other than NCHW and NHWC. These twenty-three ops return `RPP_ERROR_INVALID_ARGUMENTS` when the batch size is 0 or larger than the handle's batch size. Unsupported data types return `RPP_ERROR_INVALID_SRC_DATATYPE` or `RPP_ERROR_INVALID_DST_DATATYPE` instead of `RPP_ERROR_NOT_IMPLEMENTED` or `RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE`. When several descriptor fields are invalid, the data type is reported first, then the layout, then the channel count.
- `rppt_posterize` and `rppt_solarize` now check `posterizeLevelBits` and `thresholdTensor` after the descriptors and batch size, so an invalid descriptor is reported ahead of an out-of-range parameter.
- `rppt_posterize` with F32 data now rounds each value to the nearest 8-bit level before masking, like F16 and the integer types. Previously it truncated, so values within half a level below a posterize boundary dropped to the level below.
- HIP `rppt_bitwise_and`, `rppt_bitwise_or`, `rppt_blend`, `rppt_brightness`, `rppt_channel_permute`, `rppt_color_cast`, `rppt_copy`, `rppt_color_temperature`, `rppt_color_twist`, `rppt_contrast`, `rppt_exposure`, `rppt_gamma_correction`, `rppt_hue`, `rppt_lut`, `rppt_magnitude`, `rppt_phase` and `rppt_saturation` now process exactly `n` images. Previously, it launched work for the handle's full batch size, so a call with fewer images read parameters and ROIs past `n` and wrote images past `n`. HOST already processed exactly `n` images.
- HOST `rppt_lut` now runs on the handle's threads. Previously it ran on a single thread.
- HIP `rppt_copy` now copies on the handle's stream with `hipMemcpyAsync`, like every other op. Previously it called the synchronous `hipMemcpy` on the default stream.
- HOST `rppt_tensor_sum`, `rppt_tensor_min`, `rppt_tensor_max`, `rppt_tensor_mean` and `rppt_tensor_stddev` now run on the handle's threads and split a single image's rows across them. Previously they started one thread per image, whatever the handle's thread count.
- HIP `rppt_tensor_sum`, `rppt_tensor_min` and `rppt_tensor_max` no longer block the host between their two kernels.
- `rppt_tensor_sum`, `rppt_tensor_mean` and `rppt_tensor_stddev` return `RPP_ERROR_INSUFFICIENT_DST_BUFFER_LENGTH` when the output array is too short, like `rppt_tensor_min` and `rppt_tensor_max`. Previously they returned `RPP_ERROR_NOT_ENOUGH_MEMORY`. They also no longer limit the ROI to 3840x2160 or return `RPP_ERROR_HIGH_SRC_DIMENSION`.
- `rppt_tensor_stddev` with F16 or F32 data now returns the standard deviation in the data's own [0, 1] units, like `rppt_tensor_mean`. Previously both backends multiplied it by 255.
- `rppt_tensor_sum`, `rppt_tensor_mean` and `rppt_tensor_stddev` with F16 or F32 data now merge partial sums in double precision on both backends, so results on large images are more accurate.
- `rppt_crop_mirror_normalize` with F16 or F32 data now applies `offsetTensor` in [0, 255] units, like U8 and I8, so the same offset gives the same result for every data type. Previously F16 and F32 added it unscaled to values in [0, 1].
- `rppt_ricap` returns `RPP_ERROR_INVALID_ARGUMENTS` when a `permutationTensor` entry is not smaller than the batch size. HIP `rppt_ricap` copies the permutation on the handle's stream instead of calling the synchronous `hipMemcpy`.
- A null ROI tensor means the full image on both backends for the brightness, color, blend, bitwise, filter, morphological, reduction, warp, resize, crop, flip, box-erase, channel-dropout, vignette, non-linear blend and noise image functions. Previously many of them faulted on HIP. `rppt_crop_and_patch` returns `RPP_ERROR_INVALID_ARGUMENTS` for a null `patchRoi`, and `rppt_ricap` for null crop regions.
- HIP `rppt_crop`, `rppt_crop_and_patch`, `rppt_crop_mirror_normalize`, `rppt_flip` and `rppt_ricap` now process exactly `n` images. Previously they launched work for the handle's full batch size.
- HIP `rppt_erase` and `rppt_cutout_dropout` now find each image's boxes and colours at a stride of `max(numBoxesTensor)`, like HOST and the `rppt_cutout_dropout` documentation. Previously HIP used each image's own count as the stride, so batches with different counts per image read the wrong boxes.
- `rppt_grid_dropout` no longer uses `maxHoleW` and `maxHoleH`; each box is a whole hole on both backends. Previously HIP cut holes larger than `maxHoleW` x `maxHoleH`.
- HIP `rppt_erase`, `rppt_cutout_dropout`, `rppt_coarse_dropout`, `rppt_grid_dropout` and `rppt_random_erase` copy the source in the same kernel that writes the boxes, and no longer block the host. They copy their box, colour, count, noise and ROI tensors to the GPU on the handle's stream when these are in host memory. With `numBoxesTensor` in device memory, `rppt_erase` and `rppt_cutout_dropout` wait for the stream to read the counts.
- HIP `rppt_ricap` reads `permutationTensor` in place when it is in device memory.
- HIP `rppt_channel_dropout` now processes exactly `n` images. Previously it launched work for the handle's full batch size.
- HIP `rppt_resize`, `rppt_resize_crop_mirror`, `rppt_resize_mirror_normalize` and `rppt_pixelate` now process exactly `n` images. Previously they launched work for the handle's full batch size.
- `rppt_pixelate` no longer uses `intermediateScratchBufferPtr`, which may now be null, and no longer blocks the host on HIP.
- HOST `rppt_add_scalar`, `rppt_subtract_scalar`, `rppt_multiply_scalar`, `rppt_fused_multiply_add_scalar` and `rppt_flip_voxel` now split a single volume's rows across the handle's threads. Batches still run one volume per thread.
- The same five voxel ops clip their ROIs to the volume, and a null ROI tensor means the full volume. They return `RPP_ERROR_INVALID_ARGUMENTS` for a null parameter tensor. The scalar ops return `RPP_ERROR_INVALID_DST_CHANNELS` when source and destination channel counts differ. `rppt_flip_voxel` returns `RPP_ERROR_INVALID_SRC_CHANNELS` or `RPP_ERROR_INVALID_DST_CHANNELS` when the channel count is not 1 or 3, and `RPP_ERROR_LAYOUT_MISMATCH` when source and destination layouts differ.
- `rppt_tensor_add_tensor`, `rppt_tensor_subtract_tensor` and `rppt_tensor_multiply_tensor` now saturate integer results to the type's range. They previously wrapped.
- `rppt_tensor_divide_tensor` now gives 0 for a zero divisor on HIP, as HOST does.
- The ND arithmetic and bitwise operators return `RPP_ERROR_INVALID_DIM_LENGTHS` when broadcasting is disabled and the two ROI lengths differ. They previously used the second ROI's lengths.
- The ND arithmetic, bitwise, `rppt_log` and `rppt_log1p` operators accept a null ROI tensor, padded outer strides and HIP descriptors in pageable host memory.
- `rppt_gaussian_noise`, `rppt_gaussian_noise_voxel`, `rppt_shot_noise` and `rppt_salt_and_pepper_noise` use a new random generator (Philox4x32-7), so a given seed produces different noise than before. The noise now depends only on the seed, the image's index in the batch, the position within the ROI and the channel. It no longer depends on the layout, strides, ROI offset or thread count, and HOST and HIP draw the same values.
- `rppt_shot_noise` samples each value by inverting its Poisson distribution when the rate is below 4, and from a skew-corrected normal approximation above that, on both backends. A factor of 0 leaves pixels unchanged, except that F16 and F32 values outside [0, 1] are now clamped.
- `rppt_gaussian_noise` and `rppt_gaussian_noise_voxel` return `RPP_ERROR_INVALID_ARGUMENTS` for a negative mean or standard deviation, as their documented ranges require.
- HIP `rppt_gaussian_noise`, `rppt_shot_noise` and `rppt_salt_and_pepper_noise` now process exactly `n` images. Previously they launched work for the handle's full batch size.
- `rppt_resize_mirror_normalize` no longer clamps F16 and F32 output to [0,1] on HOST or HIP, so values outside that range are preserved. Callers that relied on the clamp now get negative values where they used to get 0. U8 and I8 output still saturates.
- `rppt_jitter` draws its offsets with Philox4x32-7, so a given seed produces different output than before. HOST and HIP draw the same values, whatever the layout, strides or thread count. It returns `RPP_ERROR_INVALID_ARGUMENTS` for a kernel size of 0.
- `rppt_rain` reads `slantAngle` in degrees, as documented. It was read in radians. It returns `RPP_ERROR_INVALID_ARGUMENTS` when `rainPercentage` is outside [0, 100] or an `alpha` is outside [0, 1].
- `rppt_fog` samples its masks directly and no longer resizes them into the handle's scratch buffer or changes the handle's batch size during the call, so output can differ slightly. It returns `RPP_ERROR_INVALID_ARGUMENTS` when an `intensityFactor` is outside [0, 0.5] or a `greyFactor` is outside [0, 1].
- `rppt_fog` and `rppt_spatter` upload their masks to the GPU once per handle. They previously copied them on every call, `rppt_spatter` with a blocking `hipMemcpy`.
- `rppt_gridmask` returns `RPP_ERROR_INVALID_ARGUMENTS` when `tileWidth` is 0 or `gridRatio` is outside [0, 1].
- `rppt_slice`, `rppt_concat` and `rppt_transpose` accept 2 to 5 dimensions in any layout and address every tensor through its strides. ROIs are read as begin then length and clipped to the source. They return `RPP_ERROR_INVALID_DIM_LENGTHS` for any other rank, or when the source and destination ranks differ.
- `rppt_slice` applies `anchorTensor` to every axis, including the channel axis. It previously applied it to the spatial axes only. With `enablePadding` false, only the part of the slice inside the ROI is written.
- `rppt_concat` returns `RPP_ERROR_INVALID_DIM_LENGTHS` when the two ROI lengths differ on an axis other than the concat axis.
- `rppt_transpose` returns `RPP_ERROR_INVALID_ARGUMENTS` when `permTensor` is not a permutation.
- `rppt_normalize` with U8 or I8 output now rounds to nearest and saturates, and computes I8 on the stored values. `stdDevTensor` receives the standard deviation on both backends; HOST previously left `scale / stddev` there. A zero standard deviation gives an output of `shift`.
- `rppt_normalize` returns `RPP_ERROR_INVALID_SRC_DIMS` or `RPP_ERROR_INVALID_DST_DIMS` unless both descriptors have 2 to 5 dimensions, the same rank and a unit innermost stride, and `RPP_ERROR_LAYOUT_MISMATCH` for differing layouts other than a 3D NHWC source written as NCHW.
- HIP `rppt_color_to_greyscale` now processes exactly `n` images. Previously it launched work for the handle's full batch size.
- HIP `rppt_jpeg_compression_distortion` processes exactly `n` images, clips ROIs to the image, accepts a null ROI tensor, writes only the ROI's pixels of each row, and no longer converts the caller's LTRB ROI buffer to XYWH in place.
- A 2D ROI that extends past the image is now clipped to its overlap with the image. Previously, many ops moved a negative origin to 0 and kept the width and height, so they processed pixels outside the requested region.

### Resolved issues

- HIP `rppt_histogram_equalize` now gives correct results for partial ROIs and for image widths that are not a multiple of 8, and no longer converts the caller's LTRB ROI buffer to XYWH in place or allocates GPU memory during the call.
- `rppt_normalize` computes correct results for every axis mask, data type and layout pair it accepts, on both backends.
- `rppt_concat` no longer rejects operands whose lengths differ along a concat axis other than the last.
- HOST `rppt_slice` no longer writes past the destination buffer for planar data, and HIP `rppt_slice` no longer writes past the end of rows in a dense destination.
- `rppt_*` functions return `RPP_ERROR_INVALID_ARGUMENTS` when the handle or a tensor descriptor is null. Previously a null handle threw a C++ exception and a null descriptor crashed.
- HIP `rppt_non_silent_region_detection` could return a wrong or all-silent begin/length, varying from run to run, because results were read before every wavefront in the block had finished its search.
- HIP `rppt_pre_emphasis_filter` no longer reads and writes up to 7 values past a sample's length when the length is not a multiple of 8.
- HIP `rppt_audio_tensor_add_tensor` no longer reads and writes up to 7 values past a sample's length when the length is not a multiple of 8.
- Fixed HOST backend I8 Resize Mirror Normalize scalar path to use proper rounding and avoid intermediate type conversions, ensuring consistency with SIMD path and reference implementation.
- HIP `rppt_bitwise_and`, `rppt_bitwise_not`, `rppt_bitwise_or`, `rppt_bitwise_xor`, `rppt_blend`, `rppt_brightness`, `rppt_color_cast`, `rppt_color_temperature`, `rppt_color_twist`, `rppt_contrast`, `rppt_exposure`, `rppt_gamma_correction`, `rppt_hue`, `rppt_lut`, `rppt_magnitude`, `rppt_phase`, `rppt_posterize`, `rppt_saturation`, `rppt_solarize` and `rppt_threshold` no longer convert the caller's LTRB ROI buffer to XYWH in place.
- HIP `rppt_hue` and `rppt_saturation` with I8 data no longer return wrong colors. They ran the HSV conversion on the signed values without shifting them into the 0-255 range first.
- `rppt_color_jitter` now applies the hue and saturation matrix the right way round, so saturation 0 gives the luma grey, and builds it from the exact luma weights. Brightness now takes effect; it was previously ignored. 1-channel input is now processed; it previously returned `RPP_SUCCESS` without writing the output.
- HOST `rppt_channel_permute` with I8 data in NHWC layout no longer reads uninitialized memory, which could give wrong values for a few pixels.
- `rppt_color_cast` now applies `rgbTensor.R` to the red channel and `rgbTensor.B` to the blue channel on both backends. Previously the two were swapped.
- HOST `rppt_brightness`, `rppt_color_cast`, `rppt_contrast` and `rppt_exposure` with I8 data now round the pixels at the end of each row like the rest of the row. Previously they were truncated and could differ by 1.
- HOST `rppt_phase` with I8 data, NCHW input and NHWC output now writes every pixel of the ROI. Previously most of each row was left unwritten.
- `rppt_phase` now rounds to the nearest value on both backends; it previously truncated U8 and I8 results. The HOST row ends no longer divide by zero when both inputs are 0.
- HIP `rppt_blend`, `rppt_brightness`, `rppt_color_cast`, `rppt_color_jitter`, `rppt_color_temperature`, `rppt_color_twist`, `rppt_contrast`, `rppt_exposure`, `rppt_hue`, `rppt_magnitude`, `rppt_phase` and `rppt_saturation` with I8 data now round results to the nearest value, like U8 and HOST. Previously they truncated toward zero and could differ by 1. HOST `rppt_blend` with I8 data also rounds every pixel now.
- `rppt_gamma_correction` with F16 or F32 data now applies the power curve to the exact value. Previously both backends looked it up in a 256-entry table, so every input was cut down to one of 256 levels first.
- HOST `rppt_threshold` with 3-channel images now applies each channel's cutoffs to that channel over a partial ROI in NHWC layout, gives the right mask over ROIs narrower than a vector in NCHW layout, and no longer writes past the end of the destination when converting NHWC to NCHW.
- HIP `rppt_fog`, `rppt_glitch`, `rppt_gridmask`, `rppt_jitter`, `rppt_rain`, `rppt_snow` and `rppt_spatter` no longer convert the caller's LTRB ROI buffer to XYWH in place.
- `rppt_snow` no longer turns dark pixels black on HOST in dark mode or loses a colour channel on pixels with a negative hue, and I8 results are rounded instead of truncated.
- HIP `rppt_gridmask` no longer zeroes the whole destination, including pixels outside the ROI, off the handle's stream.
- HIP `rppt_jitter` now clamps to the ROI's edges under a partial ROI, and HOST `rppt_jitter` now samples the last rows for kernel sizes of 5 and above.
- `rppt_glitch` now processes 1-channel images, shifting them by the R offset. Previously HOST wrote nothing and returned `RPP_SUCCESS`, and HIP wrote past the image. HOST now picks the unshifted pixel per pixel rather than per block of pixels.
- `rppt_fog` no longer reads the wrong mask rows on HIP with padded strides, and HOST F16 and F32 output is clamped to [0, 1].
- `rppt_rain` now spreads drops over the whole height, clips wide drops to the image, reads its drop layer at the same position on HOST and HIP, handles planar layouts on HOST, and uses -128 as the I8 background.
- `rppt_spatter` now applies `spatterColor.R` to the red channel and `.B` to the blue channel; they were swapped. It also places its masks correctly for LTRB ROIs, and HOST U8 and I8 planar inputs no longer crash on some widths.
- HOST `rppt_posterize` with F16 data no longer returns wrong values for the pixels at the end of a row when the row length is not a multiple of the vector width.
- HIP `rppt_tensor_sum`, `rppt_tensor_mean` and `rppt_tensor_stddev` no longer read the ROI tensor on the host while validating it, which crashed when the ROIs were in device memory as the API allows.
- HIP `rppt_tensor_min` and `rppt_tensor_max` no longer read before their scratch buffer on small images, which faulted or returned wrong values, for example on a 48x36 image.
- HIP `rppt_tensor_sum`, `rppt_tensor_min` and `rppt_tensor_max` now process exactly `n` images. Previously they read ROIs and wrote results for the handle's full batch size.
- HIP `rppt_tensor_sum`, `rppt_tensor_min`, `rppt_tensor_max`, `rppt_tensor_mean` and `rppt_tensor_stddev` no longer convert the caller's LTRB ROI buffer to XYWH in place, and no longer call `__syncthreads()` from threads that had already returned, which is undefined behaviour.
- HIP `rppt_flip` no longer faults on a vertical flip over a partial ROI. HOST `rppt_flip` no longer crashes on ROIs narrower than 16 pixels, and with I8 data no longer writes wrong pixels at the end of each row.
- HIP `rppt_crop_mirror_normalize` no longer returns wrong values on narrow rows, and no longer faults on a narrow partial ROI with U8 input and F16 output. HOST `rppt_crop_mirror_normalize` with I8 data now applies `multiplierTensor` to the pixels at the end of each row. 1-channel NHWC tensors are now processed correctly on both backends.
- HIP `rppt_crop_and_patch` now copies only `dstRoi` of the second image instead of the whole image, and writes patches narrower than 8 pixels correctly. HOST `rppt_crop_and_patch` no longer crashes when the patch overhangs the destination. Both backends now read all three ROIs as LTRB when `roiType` is LTRB.
- HIP `rppt_ricap` now splits the four regions at the exact pixel when a crop width is not a multiple of 8. HOST `rppt_ricap` no longer writes past the destination when the crops are larger than it.
- HIP `rppt_crop`, `rppt_crop_mirror_normalize` and `rppt_flip` no longer convert the caller's ROI buffer to LTRB in place, and no longer write past the ROI width at the end of each row.
- HOST ops that read 3-channel NHWC rows into vector registers no longer read up to 5 elements past the end of the source on the last row.
- `rppt_erase`, `rppt_cutout_dropout`, `rppt_coarse_dropout`, `rppt_grid_dropout` and `rppt_random_erase` now apply their boxes under a partial ROI. Previously HOST copied the ROI without the boxes, or put them in the wrong place, and HIP left the ROI unwritten. HIP no longer converts the caller's LTRB ROI buffer to XYWH in place.
- `rppt_resize`, `rppt_resize_crop_mirror` and `rppt_resize_mirror_normalize` with bilinear interpolation now reach the last row and column of the ROI. Previously they stopped one texel short, so pixels at the right and bottom edges were wrong.
- `rppt_resize` with nearest-neighbor interpolation now picks the exact texel at every resize ratio. Previously rounding error could pick its neighbour.
- HIP `rppt_resize`, `rppt_resize_crop_mirror`, `rppt_resize_mirror_normalize` and `rppt_pixelate` no longer convert the caller's ROI buffer in place, and HIP `rppt_resize` no longer reads outside a partial ROI with the bicubic, Lanczos, Gaussian and triangular filters.
- `rppt_lens_correction` no longer converts the caller's LTRB ROI buffer to XYWH in place on HIP, and HOST now computes its remap tables for the whole ROI when it is given as LTRB.
- `rppt_pixelate` now pixelates the ROI correctly when it is partial or given as LTRB.
- `rppt_flip_voxel` no longer ignores the ROI's depth offset on a HOST depth flip, and HIP no longer reads an `LTFRBB` ROI as `XYZWHD`.
- HIP `rppt_flip_voxel` and the voxel scalar ops no longer write past the ROI width at the end of each row, and handle 1-channel NDHWC tensors.
- HOST voxel scalar ops with NCDHW data now step destination channels by the destination's stride.
- `rppt_log` with I8 data now computes `log(|x|)`. It previously computed `log(x + 128)`.
- HOST `rppt_tensor_multiply_tensor` with I8 data no longer returns 127 for negative products.
- HIP ND arithmetic and bitwise operators no longer fault on descriptors in host memory, and apply each source's ROI begin with its stride.
- HOST noise functions no longer repeat the random values from the start of a row in the pixels at its end, and HIP noise functions no longer give every image in a batch the same noise.
- HOST `rppt_shot_noise` no longer effectively hangs for large rates (a pixel value in [0, 255] divided by the factor above about 100). HIP `rppt_shot_noise` no longer cuts off the upper tail of the distribution, and no longer reads uninitialized generator state.
- HOST `rppt_salt_and_pepper_noise` no longer truncates U8 salt and pepper values, and scales I8 values by 255 like HIP instead of by 127.
- HIP `rppt_gaussian_noise_voxel` no longer ignores `roiType`.
- HIP `rppt_gaussian_noise`, `rppt_shot_noise` and `rppt_salt_and_pepper_noise` no longer convert the caller's LTRB ROI buffer to XYWH in place.

### Removed

- The standalone handle and backend-macro tests under `test/` have been merged into the GoogleTest suite in `utilities/test/`, and the `test/` directory has been removed. The HIP allocation-failure fault-injection cases were not carried over.
- `rppGetKernelTime()` and `rppEnableProfiling()` have been removed from `rpp.h`. They were declared for HIP builds but never defined, so any caller that used them failed at link time. Use `rocprofv3` for kernel timing instead.

## RPP 3.2.0 for ROCm 10.2.0

### Added

- Support for building RPP on non-x86 architectures using the SIMDE (SIMD Everywhere) library for portable SIMD intrinsics; x86 builds are unchanged.
- `rppGetStatusString()` helper that maps an `RppStatus` code to its enumerator name string.
- Support for the `gfx1250-strict` GPU target in HIP builds.
- `RPP_RETURN_IF_ERROR` macro in `rppdefs.h` for propagating nested `RppStatus` failures from the enclosing function.

### Changed

- On non-x86 architectures, `simde` (found via `pkg-config`) is now a required RPP build dependency and is propagated to consumers of the `rpp` CMake package.

### Resolved issues

- Corrected `rppt_log` to return `RPP_ERROR_INVALID_SRC_DATATYPE` instead of the misleading `RPP_ERROR_INVALID_DST_DATATYPE` for unsupported source datatypes.
- Fixed error propagation through the HIP kernel dispatcher: kernel launch failures now return `RPP_ERROR_HIP_LAUNCH` instead of `RPP_SUCCESS`, which previously masked launch errors as pixel mismatches on GPUs with no matching kernel binary.
- Fixes Image tensor ops whose destination must have the same channel count as the source now return `RPP_ERROR_INVALID_DST_CHANNELS` when `srcDescPtr->c != dstDescPtr->c`.

## RPP 3.2.0 ROCm 10.1.0

### Added

- Single-image processing support for 8 kernels (Brightness, Blend, Box Filter, Crop, Flip, Gaussian Filter, Median Filter, Resize Nearest Neighbor) to match performance with OpenCV
- Runtime backend selection parameter (`RppBackend executionBackend`) for all RPP tensor API functions
- Backend tracking in `rppHandle_t` to store backend type (HOST or HIP)
- `RPP_ERROR_HIP_LAUNCH` error type for reporting HIP kernel launch errors
- `rppGetStatusString()` to convert an `RppStatus` value into its enumerator name
- `rpp_BACKEND_TYPE` and `rpp_AUDIO_AUGMENTATIONS_SUPPORT` variables to RPP CMake package config

### Changed

- All RPP tensor API functions now unified with a single function signature
- Updated all test suite calls to use unified API with backend parameter
- Enhanced layout validation for image augmentations within unified API
- Test suite dependency on TurboJPEG removed. Updated to use .rgb files as input.
- OpenCV and pandas are changed to optional dependency for the test suite
- CMakeLists.txt updated to remove batch PD references
- Updated test suite to use `rpp_BACKEND_TYPE` and `rpp_AUDIO_AUGMENTATIONS_SUPPORT` variables from RPP CMake package config instead of header parsing
- `find_package(rpp)` now automatically passes on public include directories to the target link interface

### Removed

- BatchPD legacy support completely removed
- LEGACY_SUPPORT compilation flag and all code enclosed within it
- OpenCL backend support
- Batch PD test suite and installation


## RPP 2.2.1 for ROCm 7.2.1

### Added

* Error-code capture in test scripts for all C++ tests.

### Optimized

* Optimized F16 variants by replacing scalar load/store operations with AVX2 intrinsics for spatter, log, blend, color_cast, flip, crop_mirror_normalize, and exposure kernels.


## RPP 2.2.0 for ROCm 7.2.0

### Added

* Pinned buffer API support for HOST and HIP

### Changed

* AMDClag++ compiler has moved to `${ROCM_PATH}/lib/llvm/bin`

### Removed

* The `copy_param_float()`  and `copy_param_uint()` mem copy helper functions have been removed as buffers now consistently use pinned/HIP memory

### Resolved issues

* Test Suite - Error Code Capture updates

## RPP 2.1.0 for ROCm 7.1.0

### Added

* Solarize augmentation for HOST and HIP
* Hue and Saturation adjustment augmentations for HOST and HIP
* Find RPP - cmake module
* Posterize augmentation for HOST and HIP

### Changed

* HALF - Fix half.hpp path updates
* Box filter - padding updates


### Removed

* Packaging - Remove Meta Package dependency for HIP
* SLES 15 SP6 support

### Resolved issues

* Test Suite - Fixes for accuracy
* HIP Backend - Check return status warning fixes
* Bugfix - HIP vector types init

## RPP 2.0.0 for ROCm 7.0.0

### Added
* Bitwise NOT, Bitwise AND, Bitwise OR augmentations on HOST (CPU) and HIP backends. (#520)
* Tensor Concat augmentation on HOST (CPU) and HIP backends. (#530)
* JPEG Compression Distortion augmentation on HIP backend. (#538)
* `log1p`, defined as `log (1 + x)`, tensor augmentation support on HOST (CPU) and HIP backends.
* JPEG Compression Distortion augmentation on HOST (CPU) backend. (#531)

### Changed

* All handle creation and destruction APIs have been consolidated to `rppCreate()`, for handle initialization, and `rppDestroy()`,  for handle destruction (#513)
* RPP function category "logical_operations" more appropriately renamed to "bitwise_operations". (#520)
* TurboJPEG package installation enabled for RPP Test Suite with `sudo apt-get install libturbojpeg0-dev`. Instructions updated in utilities/test_suite/README.md. (#518)
* Changed API of swap_channels augmentation to be called channel_permute, which now accepts one new argument, "permutationTensor" (pointer to a unsigned int tensor) that provides the permutation order to swap the RGB channels of each input image in the batch in any order. (#547)
  * Old API - `RppStatus rppt_swap_channels_host(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr, rppHandle_t rppHandle);`
  * New API - `RppStatus rppt_channel_permute_host(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr, Rpp32u *permutationTensor , rppHandle_t rppHandle);`

### Removed

* Older versions of RPP handle creation inlcuding `rppCreateWithBatchSize()`, `rppCreateWithStream()`, and `rppCreateWithStreamAndBatchSize()` are now removed and replaced with `rppCreate()`.
* Older versions of RPP handle destruction API including `rppDestroyGPU()` and `rppDestroyHost()` are now removed and replaced with `rppDestroy()`.

### Resolved issues

* Test package - debian packages will install required dependencies

## RPP 1.9.10 for ROCm 6.4.0

### Added

* RPP Tensor Gaussian Filter support on HOST (CPU) backend. (#478)
* RPP Fog augmentation on HOST (CPU) and HIP backends. (#446)
* RPP Rain augmentation on HOST(CPU) and HIP backends. (#463)
* RPP Warp Perspective on HOST (CPU) and HIP backends. (#451)
* RPP Tensor Bitwise-XOR support on HOST (CPU) and HIP backends. (#464)
* RPP Threshold on HOST (CPU) and HIP backends. (#456)
* RPP Tensor Box Filter support on HOST (CPU) backend.(#425)
* RPP Audio Support for Spectrogram on HIP backend. (#433)
* RPP Audio Support for Mel Filter Bank on HIP backend. (#421)

### Changed

* AMD Clang is now the default CXX and C compiler
* AMD RPP can now pass HOST (CPU) build with g++ (#517)
* Test Suite case numbers have been replaced with ENUMs for all augmentations to enhance test suite readability (#499)
* Test suite updated to return error codes from RPP API and display them (#483)
* Internal to RPP working - Restructure half.hpp and hip_fp16.h includes in one common header (#459)

### Resolved issues

* CXX Compiler: Fixed HOST (CPU) g++ issues. (#517)
* Deprecation warning fixed for the "'sprintf' is deprecated" warning. (#512)
* Test suite build fix - RPP Test Suite Pre-requisite instructions updated to lock to a specific 'nifti_clib' commit as stated in ReadME - https://github.com/ROCm/rpp/tree/develop/utilities/test_suite#prerequisites (#506)
* Fixed broken image links for pixelate and jitter (#461)
* Internal to RPP working - Bugfix for Log Tensor in stride updation in log_recursive function (#479)

## RPP 1.9.1 for ROCm 6.3.0

### Added

* RPP Glitch has been added to the HOST and HIP backend.
* RPP Pixelate has been added to the HOST and HIP backend.
* The following audio support was added to the HIP backend:
  * Resample
  * Pre emphasis filter
  * Down-mixing
  * To Decibels
  * Non silent region

### Changed

* Test prerequisites have been updated.

### Removed

* Older versions of TurboJPEG have been removed.

### Optimized

* Updated the test suite

### Resolved issues

* macOS build
* RPP Test Suite: augmentations fix
* Copy: bugfix for `NCDHW` layout
* MIVisionX compatibility fix: Resample and pre-emphasis filter

### Known issues

* Package installation only supports the HIP backend.

### Upcoming changes

* Optimized audio augmentations


## RPP 1.8.0 for ROCm 6.2.0

### Changes

* Prerequisites - ROCm install requires only --usecase=rocm
* Use pre-allocated common scratchBufferHip everywhere in Tensor code for scratch HIP memory
* Use CHECK_RETURN_STATUS everywhere to adhere to C++17 for hip
* RPP Tensor Audio support on HOST for Spectrogram
* RPP Tensor Audio support on HOST/HIP for Slice, by modifying voxel slice kernels to now accept anchor and shape params for a more generic version
* RPP Tensor Audio support on HOST for Mel Filter Bank
* RPP Tensor Normalize ND support on HOST and HIP

### Tested configurations

* Linux distribution
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`
  * RHEL - `8`/`9`
* ROCm: rocm-core - `6.1.0.60100`
* Clang - Version `5.0.1`
* CMake - Version `3.22.3`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

### RPP 1.5.0 for ROCm 6.1.1

### Changes

* Prerequisites

### Tested configurations

* Linux distribution
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`
  * RHEL - `8`/`9`
* ROCm: rocm-core - `5.5.0.50500-63`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

## RPP 1.4.0 for ROCm 6.0.0

### Additions

* Updated unit tests
* Component-based packaging enabled for dev/runtime/ASan
* ASas build install/package changes added
* License file added to package
* Jenkins Groovy CI scripts enhanced to support multi-component package testing

### Optimizations

* CMakeLists

### Changes

* Documentation
* Replaced boost functions with the standard C++ library to remove boost library dependency

### Fixes

* OCL backend

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`
  * RHEL - `8`/`9`
* ROCm: rocm-core - `5.5.0.50500-63`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

## RPP 1.3.0 for ROCm 5.7.1

### Additions

* Updated unit tests

### Optimizations

* CMakeLists

### Changes

* Documentation

### Fixes

* OCL backend

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`
  * RHEL - `8`/`9`
* ROCm: rocm-core - `5.5.0.50500-63`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

## RPP 1.2.0 for ROCm 5.7.1

### Additions

* Updated unit tests

### Optimizations

* CMakeLists

### Changes

* Documentation

### Fixes

* OCL backend
* Jenkins CI - OCL Build Test

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`
  * RHEL - `8`/`9`
* ROCm: rocm-core - `5.5.0.50500-63`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

## RPP 1.1.0 for ROCm 5.7.0

### Additions

* Parameter support for OpenMP numthreads

### Optimizations

* Readme updates

### Changes

* RPP API updates

### Fixes

* Minor bugs

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`
  * RHEL - `8`/`9`
* ROCm: rocm-core - `5.5.0.50500-63`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

### Known issues

* SLES - the Clang package is missing in the latest updates, which means Clang must be manually
  installed.

## RPP 1.0.0 for ROCm 5.7.0

### Additions

* Test Suite for all backends

### Optimizations

* Readme updates
* Tests
* Build and prerequisites

### Changes

* Our name has changed from *Radeon Performance Primitives* to *ROCm Performance Primitives*
* Lib name: `amd_rpp` to `rpp`

### Fixes

* Minor bugs
* Tests
* Readme

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`
  * RHEL - `8`/`9`
* ROCm: rocm-core - `5.4.0.50400-72`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

### Known issues

* SLES - the Clang package is missing in the latest updates, which means Clang must be manually
  installed.

## RPP 0.99 for ROCm 5.7.0

### Additions

* Linux dockers

### Optimizations

* Readme updates

### Changes

* CMakeList

### Fixes

* Minor bugs and warnings

### Tested configurations

* Linux distribution
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`/`8`
* ROCm: rocm-core - `5.4.0.50400-72`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

## RPP 0.98 for ROCm 5.7.0

### Additions
* Dockers


### Optimizations

* Readme updates

### Changes

* CMakeList

### Fixes

* Minor bugs and warnings

### Tested configurations

* Linux
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`/`8`
* ROCm: rocm-core - `5.3.0.50300-63`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

## RPP 0.97 for ROCm 5.7.0

### Additions

* Support for CentOS 7 & SLES 15 SP2
* Support for ROCm 5.3+
* Support for Ubuntu 22.04

### Optimizations

* Readme updates

### Changes

* CMakeList updates

### Fixes

* Minor bugs and warnings

### Tested configurations

* Linux distribution
  * Ubuntu - `20.04` / `22.04`
  * CentOS - `7`/`8`
* ROCm: rocm-core - `5.3.0.50300-36`
* Clang - Version `5.0.1` and above
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

## RPP 0.96 for ROCm 5.7.0

### Additions

* New tests

### Optimizations

* Readme updates

### Changes

* `CPU`/`HIP`/`OpenCL` backend updates

### Fixes

* Minor bugs and warnings

### Tested configurations

* Linux
  * Ubuntu - `18.04` / `20.04`
  * CentOS - `8`
* ROCm: rocm-core - `5.2.0.50200-65`
* Clang - Version `6.0+`
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

### Known issues

* RPP is not supported on CentOS 7 and SLES SP2

## RPP 0.95 for ROCm 5.7.0

### Additions

* New tests
* CPU backend support

### Optimizations

* Readme updates

### Changes

* `HIP` is now the default backend

### Fixes

* Minor bugs and warnings

### Tested configurations

* Linux
  * Ubuntu - `18.04` / `20.04`
  * CentOS - `8`
* ROCm: rocm-core - `5.2.0.50200-65`
* Clang - Version `6.0`
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

### Known issues

* ROCm reorganization: install updates no longer match ROCm specifications

## RPP 0.93 for ROCm 5.7.0

### Additions

* New tests

### Optimizations

* Readme updates

### Changes

* `HIP` is now the default backend

### Fixes

* Minor bugs and warnings

### Tested configurations

* Linux
  * Ubuntu - `18.04` / `20.04`
  * CentOS - `8`
* ROCm: rocm-core - `5.0.0.50000-49`
* Clang - Version `6.0`
* CMake - Version `3.22.3`
* Boost - Version `1.72`
* IEEE 754-based half-precision floating-point library - Version `1.12.0`

### Known issues

* `CPU` backend is not enabled
