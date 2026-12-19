// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Every operation's data-type rule; see reference_rules/RuleCommon.hpp for the layout. Plans
// include the header of their own operation; tests that cover several operations include this.
#include <hipdnn_test_sdk/utilities/reference_rules/BatchnormRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BlockScaleRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ConvolutionRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/LayernormRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/PointwiseRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/RMSNormRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ReductionRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ResampleRules.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>
