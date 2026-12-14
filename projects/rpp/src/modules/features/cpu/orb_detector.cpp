/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <algorithm>
#include <cmath>
#include <vector>

#include "host_feature_executors.hpp"
#include "host_tensor_executors.hpp"
#include "rpp_orb_pattern.hpp"
#include "rppt_validate.hpp"

RppStatus orb_detector_host_tensor(Rpp8u* srcPtr, RpptDescPtr srcDescPtr,
                                   RpptKeypoint* keypointsPtr, Rpp8u* descriptorsPtr,
                                   Rpp32u* numKeypointsPtr, Rpp32u nFeatures, Rpp32f* fastThreshold,
                                   Rpp32u nLevels, Rpp32f scaleFactor, Rpp32u edgeThreshold,
                                   Rpp32u patchSize, RpptOrbScoreType scoreType,
                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                   rpp::Handle& handle) {
    Rpp32u batchSize = srcDescPtr->n;

    // Initialize ORB patterns for descriptor computation
    getOrbPatterns().initialize();

    // Step 1: Convert to grayscale if input is RGB
    std::vector<Rpp8u> grayBuffer;
    Rpp8u* grayPtr = srcPtr;
    RpptDesc grayDesc = *srcDescPtr;

    if (srcDescPtr->c == 3) {
        // Allocate grayscale buffer
        Rpp32u totalPixels = srcDescPtr->strides.nStride * batchSize / srcDescPtr->c;
        grayBuffer.resize(totalPixels);
        grayPtr = grayBuffer.data();

        // Setup grayscale descriptor
        grayDesc.c = 1;
        grayDesc.layout = RpptLayout::NCHW;

        // Get max dimensions from ROI
        Rpp32u maxWidth = 0, maxHeight = 0;
        for (Rpp32u i = 0; i < batchSize; i++) {
            Rpp32u w = (roiType == RpptRoiType::XYWH)
                           ? roiTensorPtrSrc[i].xywhROI.roiWidth
                           : roiTensorPtrSrc[i].ltrbROI.rb.x - roiTensorPtrSrc[i].ltrbROI.lt.x + 1;
            Rpp32u h = (roiType == RpptRoiType::XYWH)
                           ? roiTensorPtrSrc[i].xywhROI.roiHeight
                           : roiTensorPtrSrc[i].ltrbROI.rb.y - roiTensorPtrSrc[i].ltrbROI.lt.y + 1;
            maxWidth = std::max(maxWidth, w);
            maxHeight = std::max(maxHeight, h);
        }

        grayDesc.w = maxWidth;
        grayDesc.h = maxHeight;
        grayDesc.strides.hStride = maxWidth;
        grayDesc.strides.cStride = maxWidth * maxHeight;
        grayDesc.strides.nStride = maxWidth * maxHeight;

        // Standard luminosity weights
        Rpp32f channelWeights[3] = {0.299f, 0.587f, 0.114f};
        RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);

        // Call color_to_greyscale for the batch
        RPP_RETURN_IF_ERROR(color_to_greyscale_u8_u8_host_tensor(
            srcPtr, srcDescPtr, grayPtr, &grayDesc, channelWeights, layoutParams, handle));
    }

    // Step 2: Build image pyramid and detect FAST corners at each level
    // Allocate pyramid storage
    std::vector<std::vector<Rpp8u>> pyramidBuffers(nLevels);
    std::vector<RpptDesc> pyramidDescs(nLevels);
    std::vector<Rpp8u*> pyramidPtrs(nLevels);

    // Level 0 is the grayscale input
    pyramidPtrs[0] = grayPtr;
    pyramidDescs[0] = grayDesc;

    // Collect all keypoints across levels: [level][batch] -> vector of keypoints
    std::vector<std::vector<std::vector<RpptKeypoint>>> levelKeypoints(nLevels);
    for (Rpp32u i = 0; i < nLevels; i++) {
        levelKeypoints[i].resize(batchSize);
    }

    // Compute per-level feature targets (OpenCV geometric distribution)
    std::vector<Rpp32u> nFeaturesPerLevel(nLevels);
    Rpp32f factor = 1.0f / scaleFactor;
    Rpp32f nDesiredFeaturesPerScale =
        nFeatures * (1.0f - factor) / (1.0f - std::pow(factor, static_cast<Rpp32f>(nLevels)));
    Rpp32u sumFeatures = 0;
    for (Rpp32u level = 0; level < nLevels - 1; level++) {
        nFeaturesPerLevel[level] = static_cast<Rpp32u>(nDesiredFeaturesPerScale + 0.5f);
        sumFeatures += nFeaturesPerLevel[level];
        nDesiredFeaturesPerScale *= factor;
    }
    nFeaturesPerLevel[nLevels - 1] = std::max(nFeatures - sumFeatures, 1u);

    // Temporary keypoint storage per level (allow 2x for filtering headroom)
    Rpp32u maxKeypointsPerLevel = nFeaturesPerLevel[0] * 2;
    std::vector<RpptKeypoint> tempKeypoints(batchSize * maxKeypointsPerLevel);
    std::vector<Rpp32u> tempNumKeypoints(batchSize);

    // Build pyramid levels and detect corners
    for (Rpp32u level = 0; level < nLevels; level++) {
        Rpp8u* levelPtr;
        RpptDesc* levelDesc;

        if (level == 0) {
            levelPtr = grayPtr;
            levelDesc = &grayDesc;
        } else {
            // Compute dimensions for this level
            Rpp32f levelScale = std::pow(scaleFactor, static_cast<Rpp32f>(level));
            Rpp32u levelWidth = static_cast<Rpp32u>(grayDesc.w / levelScale);
            Rpp32u levelHeight = static_cast<Rpp32u>(grayDesc.h / levelScale);

            if (levelWidth < patchSize || levelHeight < patchSize) {
                nLevels = level;
                break;
            }

            // Allocate pyramid level buffer
            pyramidBuffers[level].resize(batchSize * levelWidth * levelHeight);
            pyramidPtrs[level] = pyramidBuffers[level].data();

            // Setup pyramid level descriptor
            pyramidDescs[level] = grayDesc;
            pyramidDescs[level].w = levelWidth;
            pyramidDescs[level].h = levelHeight;
            pyramidDescs[level].strides.hStride = levelWidth;
            pyramidDescs[level].strides.cStride = levelWidth * levelHeight;
            pyramidDescs[level].strides.nStride = levelWidth * levelHeight;

            // Setup ROIs for resize (full image at previous level -> this level)
            std::vector<RpptROI> resizeRoi(batchSize);
            std::vector<RpptImagePatch> dstSizes(batchSize);
            for (Rpp32u i = 0; i < batchSize; i++) {
                resizeRoi[i].xywhROI.xy.x = 0;
                resizeRoi[i].xywhROI.xy.y = 0;
                resizeRoi[i].xywhROI.roiWidth = pyramidDescs[level - 1].w;
                resizeRoi[i].xywhROI.roiHeight = pyramidDescs[level - 1].h;
                dstSizes[i].width = levelWidth;
                dstSizes[i].height = levelHeight;
            }

            RppLayoutParams resizeLayoutParams =
                get_layout_params(pyramidDescs[level - 1].layout, 1);

            // Resize previous level to current level
            RPP_RETURN_IF_ERROR(resize_bilinear_u8_u8_host_tensor(
                pyramidPtrs[level - 1], &pyramidDescs[level - 1], pyramidPtrs[level],
                &pyramidDescs[level], dstSizes.data(), resizeRoi.data(), RpptRoiType::XYWH,
                resizeLayoutParams, handle));

            levelPtr = pyramidPtrs[level];
            levelDesc = &pyramidDescs[level];
        }

        // Setup ROIs for FAST detection at this level (scale original ROI + edge border)
        Rpp32f levelScale = std::pow(scaleFactor, static_cast<Rpp32f>(level));
        std::vector<RpptROI> fastRoi(batchSize);
        Rpp32s border =
            std::max(static_cast<Rpp32s>(edgeThreshold), static_cast<Rpp32s>(patchSize / 2 + 3));
        for (Rpp32u i = 0; i < batchSize; i++) {
            // Scale original ROI to this pyramid level
            Rpp32u roiX, roiY, roiW, roiH;
            if (roiType == RpptRoiType::XYWH) {
                roiX = static_cast<Rpp32u>(roiTensorPtrSrc[i].xywhROI.xy.x / levelScale);
                roiY = static_cast<Rpp32u>(roiTensorPtrSrc[i].xywhROI.xy.y / levelScale);
                roiW = static_cast<Rpp32u>(roiTensorPtrSrc[i].xywhROI.roiWidth / levelScale);
                roiH = static_cast<Rpp32u>(roiTensorPtrSrc[i].xywhROI.roiHeight / levelScale);
            } else {
                Rpp32u x1 = static_cast<Rpp32u>(roiTensorPtrSrc[i].ltrbROI.lt.x / levelScale);
                Rpp32u y1 = static_cast<Rpp32u>(roiTensorPtrSrc[i].ltrbROI.lt.y / levelScale);
                Rpp32u x2 = static_cast<Rpp32u>(roiTensorPtrSrc[i].ltrbROI.rb.x / levelScale);
                Rpp32u y2 = static_cast<Rpp32u>(roiTensorPtrSrc[i].ltrbROI.rb.y / levelScale);
                roiX = x1;
                roiY = y1;
                roiW = x2 - x1 + 1;
                roiH = y2 - y1 + 1;
            }
            // Apply edge border within scaled ROI
            fastRoi[i].xywhROI.xy.x = roiX + border;
            fastRoi[i].xywhROI.xy.y = roiY + border;
            fastRoi[i].xywhROI.roiWidth = (roiW > 2 * border) ? roiW - 2 * border : 0;
            fastRoi[i].xywhROI.roiHeight = (roiH > 2 * border) ? roiH - 2 * border : 0;
        }

        // Detect FAST corners at this pyramid level
        RPP_RETURN_IF_ERROR(fast_corner_host_tensor<Rpp8u>(
            levelPtr, levelDesc, tempKeypoints.data(), tempNumKeypoints.data(),
            maxKeypointsPerLevel, fastThreshold,
            1,  // nonmaxSuppression
            RPPT_FAST_TYPE_9_16, fastRoi.data(), RpptRoiType::XYWH, handle));

        // Compute Harris response if needed (at level-local coordinates, use same scaled ROI)
        if (scoreType == RPPT_ORB_HARRIS_SCORE) {
            constexpr Rpp32u harrisBlockSize = 7;
            constexpr Rpp32f harrisK = 0.04f;

            RPP_RETURN_IF_ERROR(harris_response_at_keypoints_host_tensor<Rpp8u>(
                levelPtr, levelDesc, tempKeypoints.data(), tempNumKeypoints.data(),
                maxKeypointsPerLevel, harrisBlockSize, harrisK, fastRoi.data(), RpptRoiType::XYWH,
                handle));
        }

        // Store keypoints with scale info (per batch)
        for (Rpp32u b = 0; b < batchSize; b++) {
            for (Rpp32u k = 0; k < tempNumKeypoints[b]; k++) {
                RpptKeypoint kp = tempKeypoints[b * maxKeypointsPerLevel + k];
                kp.x *= levelScale;  // Scale back to original coordinates
                kp.y *= levelScale;
                kp.scale = levelScale;
                levelKeypoints[level][b].push_back(kp);
            }
        }
    }

    // Step 3: Merge keypoints from all levels, sort by response, keep top nFeatures
    for (Rpp32u b = 0; b < batchSize; b++) {
        std::vector<RpptKeypoint> allKeypoints;

        // Collect keypoints for this batch image from all levels
        for (Rpp32u level = 0; level < nLevels; level++) {
            for (const auto& kp : levelKeypoints[level][b]) {
                allKeypoints.push_back(kp);
            }
        }

        // Sort by response
        std::sort(
            allKeypoints.begin(), allKeypoints.end(),
            [](const RpptKeypoint& a, const RpptKeypoint& b) { return a.response > b.response; });

        // Keep top nFeatures
        Rpp32u numKpts = std::min(static_cast<Rpp32u>(allKeypoints.size()), nFeatures);
        numKeypointsPtr[b] = numKpts;

        // Copy to output
        RpptKeypoint* outKeypoints = keypointsPtr + b * nFeatures;
        for (Rpp32u i = 0; i < numKpts; i++) {
            outKeypoints[i] = allKeypoints[i];
        }

        // Zero remaining
        for (Rpp32u i = numKpts; i < nFeatures; i++) {
            outKeypoints[i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Step 4: Compute orientation and descriptors
    RPP_RETURN_IF_ERROR(orb_descriptor_host_tensor<Rpp8u>(
        grayPtr, &grayDesc, keypointsPtr, numKeypointsPtr, nFeatures, descriptorsPtr, patchSize,
        roiTensorPtrSrc, roiType, handle));

    return RPP_SUCCESS;
}

// Only U8 supported (matching OpenCV)
