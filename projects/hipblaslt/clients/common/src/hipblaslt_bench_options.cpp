/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/
#include "hipblaslt_bench_options.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace hipblaslt_bench_options
{
    int32_t& cotenant_cus()
    {
        static int32_t v = 0;
        return v;
    }

    int32_t& cotenant_max_occupancy()
    {
        static int32_t v = 1;
        return v;
    }

    int32_t& sm_count_target()
    {
        static int32_t v = 0;
        return v;
    }

    int32_t& streamk_tile_scheduling_mode()
    {
        static int32_t v = -1;
        return v;
    }

    std::string& streamk_tile_scheduling_mode_str()
    {
        static std::string v;
        return v;
    }

    std::string& hybrid_assignment_policy_str()
    {
        static std::string v;
        return v;
    }

    int32_t resolve_hybrid_assignment_policy(std::string const& canonical, std::string legacy)
    {
        int32_t policy = -1;
        if(canonical == "Default")
            policy = 0;
        else if(canonical == "DynamicWorkQueue")
            policy = 1;
        else if(canonical == "Auto")
            policy = 2;
        else if(!canonical.empty())
            throw std::invalid_argument("hybrid_assignment_policy must be Default, DynamicWorkQueue, or Auto");

        std::transform(legacy.begin(), legacy.end(), legacy.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        int32_t old = -1;
        if(legacy == "off" || legacy == "0")
            old = 0;
        else if(legacy == "on" || legacy == "1")
            old = 1;
        else if(legacy == "auto" || legacy == "2")
            old = 2;
        else if(!legacy.empty())
            throw std::invalid_argument("streamk_tile_scheduling must be off|0, on|1, or auto|2");
        if(policy >= 0 && old >= 0 && policy != old)
            throw std::invalid_argument("Conflicting hybrid_assignment_policy and streamk_tile_scheduling");
        return policy >= 0 ? policy : old;
    }

    int32_t& uniform_summation_order()
    {
        static int32_t v = -1;
        return v;
    }

    std::string& uniform_summation_order_str()
    {
        static std::string v;
        return v;
    }

    bool& verify_strict()
    {
        static bool v = false;
        return v;
    }

    int64_t& verification_failures()
    {
        static int64_t v = 0;
        return v;
    }

    int64_t& extra_check_failures()
    {
        static int64_t v = 0;
        return v;
    }

    int64_t reported_failures()
    {
        return verification_failures() + extra_check_failures();
    }

    int verification_exit_code(int ret)
    {
        if(ret != 0 || !verify_strict() || verification_failures() == 0)
            return ret;
        return 2;
    }

    int32_t& post_bench_verify_iters()
    {
        static int32_t v = 0;
        return v;
    }

    int32_t& icache_rotate()
    {
        static int32_t v = 0;
        return v;
    }

    void apply_icache_rotate()
    {
        int32_t const copies = icache_rotate();
        if(copies < 0 || copies > icache_rotate_max)
            throw std::invalid_argument("--icache_rotate must be from 0 to "
                                        + std::to_string(icache_rotate_max));
        if(copies == 0)
        {
            // The variable may be set without the option; the library then rotates
            // all the same, so report its value. The library ignores an invalid one.
            const char* env = std::getenv("HIPBLASLT_ICACHE_ROTATE_COPIES");
            if(env == nullptr || *env == '\0')
                return;
            char* end        = nullptr;
            errno            = 0;
            long const value = std::strtol(env, &end, 10);
            if(errno == 0 && end != env && *end == '\0' && value > 0 && value <= icache_rotate_max)
                icache_rotate() = static_cast<int32_t>(value);
            return;
        }

        std::string const value = std::to_string(copies);
#ifdef _WIN32
        int const failed = _putenv_s("HIPBLASLT_ICACHE_ROTATE_COPIES", value.c_str());
#else
        int const failed = setenv("HIPBLASLT_ICACHE_ROTATE_COPIES", value.c_str(), 1);
#endif
        if(failed != 0)
            throw std::runtime_error("--icache_rotate: cannot set HIPBLASLT_ICACHE_ROTATE_COPIES");
    }

    bool& skip_faulting_solutions()
    {
        static bool v = false;
        return v;
    }

    std::vector<int32_t> parse_solution_indices(std::string const& list)
    {
        std::vector<int32_t> indices;
        if(list.empty())
            return indices;
        for(size_t pos = 0;;)
        {
            const size_t      end  = list.find(',', pos);
            const std::string item = list.substr(pos, end == std::string::npos ? end : end - pos);
            if(item.empty() || item.size() > 10
               || !std::all_of(
                   item.begin(), item.end(), [](unsigned char c) { return std::isdigit(c); })
               || std::stoll(item) > std::numeric_limits<int32_t>::max())
                throw std::invalid_argument("Invalid solution index list \"" + list
                                            + "\": expected indices separated by commas");
            indices.push_back(static_cast<int32_t>(std::stoll(item)));
            if(end == std::string::npos)
                return indices;
            pos = end + 1;
        }
    }

    std::vector<int32_t>& search_skip()
    {
        static std::vector<int32_t> v;
        return v;
    }

    bool is_skipped_solution(int32_t index)
    {
        return std::find(search_skip().begin(), search_skip().end(), index) != search_skip().end();
    }

    int32_t& search_start()
    {
        static int32_t v = 0;
        return v;
    }

    int32_t& search_keep_index()
    {
        static int32_t v = -1;
        return v;
    }

    const char* search_progress_path()
    {
        const char* path = std::getenv(search_progress_env);
        return path && *path ? path : nullptr;
    }

    namespace
    {
        std::vector<int32_t>& search_test_faults()
        {
            static std::vector<int32_t> v;
            return v;
        }

        int32_t parse_search_number(const char* name, const char* text)
        {
            const std::vector<int32_t> value = parse_solution_indices(text ? text : "");
            if(value.size() != 1)
                throw std::invalid_argument(std::string(name) + " must be one number, not \""
                                            + (text ? text : "") + "\"");
            return value[0];
        }

        // Each record is written and closed before the child goes on, so it survives a fault.
        void record_search_progress(std::string const& line)
        {
            if(const char* path = search_progress_path())
                std::ofstream(path, std::ios::app) << line << '\n';
        }
    }

    void apply_search_child_environment()
    {
        if(!search_progress_path())
            return;
        const char* skip = std::getenv(search_skip_env);
        search_skip()    = parse_solution_indices(skip ? skip : "");
        search_start()   = parse_search_number(search_start_env, std::getenv(search_start_env));
        const char* keep = std::getenv(search_keep_env);
        search_keep_index()
            = keep && std::string(keep) == "-1" ? -1 : parse_search_number(search_keep_env, keep);
        const char* fault    = std::getenv(search_test_fault_env);
        search_test_faults() = parse_solution_indices(fault ? fault : "");
    }

    std::vector<size_t> begin_search(std::vector<int32_t> const& indices)
    {
        std::vector<size_t>  positions;
        std::vector<int32_t> list;
        std::string          line = "list";
        for(size_t position = 0; position < indices.size(); position++)
        {
            if(is_skipped_solution(indices[position]))
                continue;
            positions.push_back(position);
            list.push_back(indices[position]);
            line += " " + std::to_string(indices[position]);
        }
        record_search_progress(line);

        const size_t start = std::min<size_t>(search_start(), list.size());
        if(start > 1)
        {
            const auto end   = list.begin() + start;
            const auto kept  = std::find(list.begin() + 1, end, search_keep_index());
            size_t     first = 1;
            if(kept != end)
                positions[first++] = positions[kept - list.begin()];
            positions.erase(positions.begin() + first, positions.begin() + start);
        }
        return positions;
    }

    void record_search_start(int32_t index, std::string const& kernel)
    {
        if(!search_progress_path())
            return;
        record_search_progress("start " + std::to_string(index) + " " + kernel);
        auto const& faults = search_test_faults();
        if(std::find(faults.begin(), faults.end(), index) != faults.end())
            std::abort();
    }

    void record_search_result(int32_t index, double median_us)
    {
        if(search_progress_path())
            record_search_progress("result " + std::to_string(index) + " "
                                   + std::to_string(median_us));
    }

    void record_search_end()
    {
        if(search_progress_path())
            record_search_progress("end");
    }

    SearchProgress parse_search_progress(std::string const& text)
    {
        SearchProgress progress;
        // A line without its newline was cut short by the fault and is ignored.
        for(size_t pos = 0, end; (end = text.find('\n', pos)) != std::string::npos; pos = end + 1)
        {
            std::istringstream line(text.substr(pos, end - pos));
            std::string        record;
            line >> record;
            int32_t index;
            double  median_us;
            if(record == "list")
            {
                progress.list.clear();
                while(line >> index)
                    progress.list.push_back(index);
            }
            else if(record == "start" && line >> index)
            {
                progress.started = index;
                if(!(line >> progress.started_kernel))
                    progress.started_kernel.clear();
                progress.finished = false;
            }
            else if(record == "result" && line >> index >> median_us)
                progress.results.emplace_back(index, median_us);
            else if(record == "end")
                progress.finished = true;
        }
        return progress;
    }

    int32_t next_solution_start(std::vector<int32_t> const& list, int32_t start, int32_t faulted)
    {
        const auto found = std::find(list.begin(), list.end(), faulted);
        if(found == list.end())
            throw std::invalid_argument("Solution " + std::to_string(faulted)
                                        + " is not in the solution list");
        // Skipping the faulted solution moves the ones after it up a position.
        const int32_t position = static_cast<int32_t>(found - list.begin());
        if(position >= std::max(start, 1))
            return position;
        // Position 0 or the kept solution faulted, before any solution from start ran.
        return start > 1 ? start - 1 : 0;
    }

    int search_in_children(std::string const&                             progress_path,
                           SearchChildRunner const&                       run_child,
                           std::function<void(std::string const&)> const& print_line)
    {
        const std::string                            prefix = "--skip_faulting_solutions: ";
        std::string                                  skip;
        int32_t                                      start = 0;
        int32_t                                      keep  = -1;
        std::vector<std::pair<int32_t, std::string>> faulted;
        std::map<int32_t, double>                    fastest;
        SearchChildExit                              ended;
        for(int run = 1;; run++)
        {
            std::ofstream(progress_path, std::ios::trunc);
            ended = run_child({std::string(search_progress_env) + "=" + progress_path,
                               std::string(search_skip_env) + "=" + skip,
                               std::string(search_start_env) + "=" + std::to_string(start),
                               std::string(search_keep_env) + "=" + std::to_string(keep)});

            std::stringstream text;
            text << std::ifstream(progress_path).rdbuf();
            const SearchProgress progress = parse_search_progress(text.str());
            if(progress.finished || progress.started < 0)
                break;

            const int32_t solution = progress.started;
            print_line(prefix + "solution " + std::to_string(solution) + " ("
                       + progress.started_kernel + ") ended run " + std::to_string(run) + " with "
                       + (ended.signaled ? "signal " : "exit code ") + std::to_string(ended.code)
                       + "; skipping it and timing the remaining solutions");
            faulted.emplace_back(solution, progress.started_kernel);
            start = next_solution_start(progress.list, start, solution);
            skip += (skip.empty() ? "" : ",") + std::to_string(solution);

            for(auto const& [index, median_us] : progress.results)
            {
                auto found    = fastest.emplace(index, median_us).first;
                found->second = std::min(found->second, median_us);
            }
            fastest.erase(solution);
            keep        = -1;
            double best = std::numeric_limits<double>::infinity();
            for(auto const& [index, median_us] : fastest)
                if(median_us < best)
                {
                    best = median_us;
                    keep = index;
                }
            // The next run measures its position 0 anyway.
            const auto first
                = std::find_if(progress.list.begin(),
                               progress.list.end(),
                               [solution](int32_t index) { return index != solution; });
            if(first != progress.list.end() && *first == keep)
                keep = -1;
        }

        if(!faulted.empty())
        {
            print_line(prefix + "skipped " + std::to_string(faulted.size())
                       + (faulted.size() == 1 ? " solution" : " solutions")
                       + " that ended a run (index, kernel name):");
            for(auto const& [index, kernel] : faulted)
                print_line("    " + std::to_string(index) + " " + kernel);
        }
        return ended.signaled ? 128 + ended.code : ended.code;
    }
}
