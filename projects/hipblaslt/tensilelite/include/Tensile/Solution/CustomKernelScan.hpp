// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include <Tensile/ContractionSolution.hpp>
#include <Tensile/KernelArguments/CustomArgSemantic.hpp>
#include <Tensile/Solution/Rocroller/Solution.hpp>
#include <Tensile/Utils.hpp>

namespace TensileLite
{
    // Records the generator that owns `semantic`, and what that generator's class
    // needs to know about it. Shared semantics belong to every generator. The class
    // is made on the first argument, grid or workspace that generator owns.
    // `generator` is empty while everything seen so far is shared.
    template <typename Semantic>
    void registerGeneratorOwner(std::shared_ptr<ContractionSolution>& solution,
                                std::optional<GeneratorName>&         generator,
                                std::string const&                    kernelName,
                                Semantic                              semantic)
    {
        auto const owner = generatorOf(semantic);
        if(owner == GeneratorNames::Shared)
            return;
        if(generator && *generator != owner)
            throw std::runtime_error(concatenate("Custom kernel ",
                                                 kernelName,
                                                 " mixes generators: ",
                                                 *generator,
                                                 " and ",
                                                 owner));
        generator = owner;
        if(owner == GeneratorNames::RocRoller)
        {
            if(!solution)
                solution = std::make_shared<RocRoller::Solution>();
            // A descriptor cannot mix generators, so this is the class made above.
            static_cast<RocRoller::Solution&>(*solution).registerFeature(semantic);
        }
    }
}
