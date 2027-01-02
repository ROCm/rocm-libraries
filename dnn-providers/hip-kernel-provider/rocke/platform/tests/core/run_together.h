// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * run_together.h -- runs one body on several threads that start at the same
 * moment, for host tests of the engine's thread safety.
 *
 * A race on first use (a table built lazily, a cache filled on the first
 * query) shows only if the threads reach that first use together. Each thread
 * is created, waits until every thread exists, and only then runs its body, so
 * thread start-up does not spread the threads out.
 */
#ifndef ROCKE_TESTS_CORE_RUN_TOGETHER_H
#define ROCKE_TESTS_CORE_RUN_TOGETHER_H

#include <atomic>
#include <thread>
#include <vector>

/* Runs `body(thread_index)` on `thread_count` threads released together, and
 * returns once every thread has finished. */
template <typename Body>
static void rocke_test_run_together(int thread_count, Body body)
{
    std::atomic<int> ready_threads{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    workers.reserve(thread_count);
    for(int thread_index = 0; thread_index < thread_count; ++thread_index)
    {
        workers.emplace_back([&, thread_index] {
            ++ready_threads;
            while(!start.load())
            {
                std::this_thread::yield();
            }
            body(thread_index);
        });
    }
    while(ready_threads.load() != thread_count)
    {
        std::this_thread::yield();
    }
    start = true;
    for(std::thread& worker : workers)
    {
        worker.join();
    }
}

#endif /* ROCKE_TESTS_CORE_RUN_TOGETHER_H */
