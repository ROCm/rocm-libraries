// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <map>
#include <string>

#include <nlohmann/json.hpp>

#include "model-runner/CaseScope.hpp"
#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

// A graph JSON with placeholders. A placeholder is a whole JSON string "${case.NAME}":
// - "${case.<binding>}": the binding's value (a model binding or an extra binding).
// - "${case.<T>.dims}", ".strides", ".data_type": the tensor's field. When tensor T is absent,
//   the array element (the tensor object) that holds the placeholder is removed.
// - "${case.<T>.uid}": the tensor uid, or null when T is absent. "${case.<A>.uid|<B>.uid}"
//   gives the uid of the first tensor that is present.
// - "${case.<T>.ref}": the tensor uid; the object member is removed when T is absent.
//   "${case.<A>.ref|<B>.ref}" gives the uid of the first tensor that is present.
class GraphTemplate
{
public:
    explicit GraphTemplate(nlohmann::json tmpl);

    // Throws std::runtime_error when the file is missing or is not JSON.
    static GraphTemplate load(const std::filesystem::path& file);

    // Throws std::runtime_error for an unknown placeholder or a value a case cannot give.
    nlohmann::json expand(const Model& model,
                          const CaseScope& scope,
                          const std::map<std::string, std::string>& extraBindings) const;

private:
    nlohmann::json _tmpl;
};

// A JSON literal text as a JSON value: true, false, null and numbers become JSON values, any
// other text becomes a JSON string.
nlohmann::json literalToJson(const std::string& text);

} // namespace hipdnn_integration_tests::model_runner
