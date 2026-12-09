// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <map>
#include <memory>

namespace TensileLite
{
    /**
 * The ExternalUID stubs of one library file, and how to reach their targets.
 *
 * A stub is an index that the file's matching tables name but whose solution
 * lives elsewhere in the architecture's library, possibly in another shard.
 * `targets` maps each stub index to its target's solution index, as the file's
 * `externals` field lists them. `resolve` turns a target index into the
 * solution. The master that reads the file points it at itself; a master that
 * loads the file as a shard points it at the master the caller queries, which
 * can load the target's shard.
 */
    template <typename MySolution>
    struct ExternalSolutionResolver
    {
        using Resolve = std::function<std::shared_ptr<MySolution>(int)>;

        std::map<int, int> targets;
        Resolve            resolve;

        std::shared_ptr<MySolution> get(int targetIndex) const
        {
            return resolve ? resolve(targetIndex) : std::shared_ptr<MySolution>();
        }
    };
} // namespace TensileLite
