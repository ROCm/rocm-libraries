// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <Tensile/Tensile.hpp>

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <utility>

namespace TensileLite
{
    /**
 * What the ExternalUID stubs of a master's files reach through: how the
 * master resolves a solution index, and which targets a stub has stood for on
 * which hardware.
 *
 * The master owns it and everything else holds a weak reference, so a library
 * tree kept after its master is gone finds no target rather than calling into
 * the destroyed master.
 */
    template <typename MySolution>
    struct ExternalSolutionMaster
    {
        using Resolve = std::function<std::shared_ptr<MySolution>(int)>;

        explicit ExternalSolutionMaster(Resolve r)
            : resolve(std::move(r))
        {
        }

        Resolve resolve;

        /**
     * Record that a stub of a file selected for `hardware` stood for
     * `targetIndex`.
     *
     * @param targetIndex The target's solution index.
     * @param hardware    The hardware the stub was reached for.
     * @return Nothing.
     * @throws Nothing beyond allocation failure.
     */
        void noteReached(int targetIndex, Hardware const& hardware)
        {
            auto key = std::make_pair(targetIndex, hardware.description());
            {
                std::shared_lock<std::shared_mutex> lock(m_guard);
                if(m_reached.count(key))
                    return;
            }
            std::unique_lock<std::shared_mutex> lock(m_guard);
            m_reached.insert(std::move(key));
        }

        /**
     * Whether a stub has stood for `targetIndex` on `hardware`, so the target
     * runs there although its own hardware predicate is for other hardware.
     *
     * @param targetIndex The target's solution index.
     * @param hardware    The hardware to run on.
     * @return True once a stub of a file selected for `hardware` has been
     *         reached and names the target.
     * @throws Nothing beyond allocation failure.
     */
        bool reached(int targetIndex, Hardware const& hardware) const
        {
            std::shared_lock<std::shared_mutex> lock(m_guard);
            return m_reached.count(std::make_pair(targetIndex, hardware.description())) != 0;
        }

        /**
     * Whether a stub has stood for `targetIndex` on `hardware`, after running
     * `walk` for `hardware` and `walkKey` if no walk for them has completed.
     * `walk` visits every stub that may name a target of `walkKey` there, so
     * one completed walk settles all those targets. A walk that throws is not
     * recorded, and the next call walks again. Callers that arrive during the
     * walk wait for it.
     *
     * @param targetIndex The target's solution index.
     * @param hardware    The hardware to run on.
     * @param walkKey     What else decides which stubs `walk` visits, such as
     *                    the problem's GEMM type.
     * @param walk        Visits the stubs; must not call reachedAfterWalk.
     * @return True once a stub of a file selected for `hardware` names the
     *         target.
     * @throws What `walk` throws.
     */
        template <typename Walk>
        bool reachedAfterWalk(int                targetIndex,
                              Hardware const&    hardware,
                              std::string const& walkKey,
                              Walk&&             walk)
        {
            if(reached(targetIndex, hardware))
                return true;
            auto                        key = std::make_pair(hardware.description(), walkKey);
            std::lock_guard<std::mutex> walking(m_walkGuard);
            if(!m_walked.count(key))
            {
                walk();
                m_walked.insert(std::move(key));
            }
            return reached(targetIndex, hardware);
        }

    private:
        mutable std::shared_mutex                     m_guard;
        std::set<std::pair<int, std::string>>         m_reached;
        std::mutex                                    m_walkGuard;
        std::set<std::pair<std::string, std::string>> m_walked;
    };

    /**
 * The ExternalUID stubs of one library file, and how to reach their targets.
 *
 * A stub is an index that the file's matching tables name but whose solution
 * lives elsewhere in the architecture's library, possibly in another shard.
 * `targets` maps each stub index to its target's solution index, as the file's
 * `externals` field lists them. `master` turns a target index into the
 * solution. The master that reads the file points it at itself; a master that
 * loads the file as a shard points it at the master the caller queries, which
 * can load the target's shard.
 */
    template <typename MySolution>
    struct ExternalSolutionResolver
    {
        std::map<int, int>                                targets;
        std::weak_ptr<ExternalSolutionMaster<MySolution>> master;

        /**
     * The target solution, or null once the master is gone or when the index
     * resolves to nothing.
     *
     * @param targetIndex The target's solution index.
     * @return The solution, or null.
     * @throws What the master's resolve throws.
     */
        std::shared_ptr<MySolution> get(int targetIndex) const
        {
            auto m = master.lock();
            return m && m->resolve ? m->resolve(targetIndex) : std::shared_ptr<MySolution>();
        }

        /**
     * Record with the master that a stub stood for `targetIndex` on
     * `hardware`; nothing once the master is gone.
     *
     * @param targetIndex The target's solution index.
     * @param hardware    The hardware the stub was reached for.
     * @return Nothing.
     * @throws Nothing beyond allocation failure.
     */
        void noteReached(int targetIndex, Hardware const& hardware) const
        {
            if(auto m = master.lock())
                m->noteReached(targetIndex, hardware);
        }
    };
} // namespace TensileLite
