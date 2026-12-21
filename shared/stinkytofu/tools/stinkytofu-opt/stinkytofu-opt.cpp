/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */
#include "stinkytofu-opt.hpp"

#include <cctype>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "stinkytofu/Version.h"
#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/ToolchainCaps.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkySignature.hpp"
#include "stinkytofu/pipeline/Backend.hpp"
#include "stinkytofu/pipeline/BackendRegistry.hpp"
#include "stinkytofu/serialization/asm/IRConverter.hpp"
#include "stinkytofu/serialization/asm/IRParser.hpp"
#include "stinkytofu/serialization/asm/RawAsmParser.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmEmitter.hpp"
#include "stinkytofu/support/StandardInstrumentations.hpp"
#include "stinkytofu/support/TimePassesInstrumentation.hpp"

using namespace stinkytofu;

namespace {
/**
 * DeserializeStinkytofuIRPass is a pass that deserializes Stinkytofu IR from a file.
 */
class DeserializeStinkytofuIRPass : public StinkyInstPass {
   public:
    static char ID;

    DeserializeStinkytofuIRPass(const std::string& stinkytofuIRFile)
        : stinkytofuIRFile(stinkytofuIRFile) {}

    const char* getName() const override {
        return "DeserializeStinkytofuIRPass";
    }

    PassID getPassID() const override {
        return &DeserializeStinkytofuIRPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        GfxArchID arch =
            getGfxArchID(passCtx.getGemmTileConfig().arch[0], passCtx.getGemmTileConfig().arch[1],
                         passCtx.getGemmTileConfig().arch[2]);

        std::string irText = readFile(stinkytofuIRFile);

        // Use the shared conversion logic from StinkyIRConverter (creates entry block)
        StinkyErrorCode result =
            StinkyIRConverter::populateFunctionFromString(irText, func, passCtx, arch);
        if (result != StinkyErrorCode::SUCCESS) {
            if (result == StinkyErrorCode::PASSCTX_EMPTY) {
                std::cerr << "No PassContext available. Call convertToIRList first.\n";
            } else {
                std::cerr << "Error: Failed to populate IRList from string. Error code: "
                          << static_cast<int>(result) << "\n";
            }
            return PreservedAnalyses::none();
        }
        return PreservedAnalyses::none();
    }

   private:
    const std::string stinkytofuIRFile;

    std::string readFile(const std::string& filename) {
        std::ifstream file(filename);
        std::stringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }
};

char DeserializeStinkytofuIRPass::ID = 0;

// Function to print available passes
void printAvailablePasses() {
    std::cout << "Available passes:\n";
    std::cout << "=================\n";
    for (const auto& passInfo : availablePasses) {
        std::cout << "  --" << passInfo.name << "\n";
    }
}

// A user-specified pass: bare name + optional comma-separated argument list
// parsed out of `--PassName=arg1,arg2`.
struct RequestedPass {
    std::string name;
    std::vector<std::string> args;
};

// Function to find and create a pass by name (with optional arguments)
std::unique_ptr<Pass> createPassByName(const std::string& passName,
                                       const std::vector<std::string>& args = {}) {
    for (const auto& passInfo : availablePasses) {
        if (passName == passInfo.name) {
            return passInfo.creator(args);
        }
    }
    return nullptr;
}

// Flags of the removed cap / throttle ds_load pacing and hide-budget prescan. Still accepted,
// no longer read.
static bool isRemovedDsPacingFlag(const std::string& a) {
    for (const char* flag : {"--ds-read-throttle-latency", "--ds-read-throttle-transition-factor",
                             "--ds-read-throttle-transition-entries", "--ds-read-per-cap",
                             "--ds-issue-cap-span-cycles", "--ds-issue-cap-mode", "--ds-slot-first",
                             "--enable-wmma-hide-budget-prescan", "--barrier-half-slack"}) {
        const std::string f = flag;
        if (a == f || a.starts_with(f + "=")) return true;
    }
    return false;
}

static void trimWhitespace(std::string& s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.erase(0, 1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
}

int extractOptLevel(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-O0") return 0;
        if (a == "-O1") return 1;
        if (a == "-O2") return 2;
        if (a == "-O3") return 3;
    }
    return -1;
}

bool isKernelConfigArg(const std::string& arg) {
    static constexpr const char* kAssignPrefixes[] = {
        "--TileA0=", "--TileB0=", "--TileM0=",  "--NumGRA=",
        "--NumGRB=", "--NumGRM=", "--NumWaves="};
    for (const char* prefix : kAssignPrefixes) {
        if (arg.starts_with(prefix)) return true;
    }
    return arg == "--TileA0" || arg == "--TileB0" || arg == "--TileM0" || arg == "--NumGRA" ||
           arg == "--NumGRB" || arg == "--NumGRM" || arg == "--NumWaves";
}

// Function to parse command-line arguments for passes.
//
// Accepts both `--PassName` and `--PassName=arg1,arg2,...` forms.
// In the second form, the comma-separated tokens after `=` are passed
// to the pass's creator function.
std::vector<RequestedPass> parsePassNames(int argc, char** argv, int startIdx) {
    std::vector<RequestedPass> passes;
    for (int i = startIdx; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-O0" || arg == "-O1" || arg == "-O2" || arg == "-O3") continue;
        if (arg.substr(0, 2) == "--") {
            if (arg == "--print-output" || arg == "--emit-asm" || arg == "--remarks" ||
                arg == "--verify-each" || arg == "--dump-passes" || arg == "--time-passes" ||
                arg == "--preserve-symbolic-regs" || arg == "--preserve-comments" ||
                arg.starts_with("--ds-read-order=") || arg.starts_with("--ds-read-queue-depth=") ||
                arg.starts_with("--ds-read-drain-latency=") ||
                arg.starts_with("--ds-read-throttle-latency=") ||
                arg.starts_with("--ds-read-throttle-transition-factor=") ||
                arg.starts_with("--ds-read-throttle-transition-entries=") ||
                arg.starts_with("--ds-read-per-cap=") ||
                arg.starts_with("--ds-issue-cap-span-cycles=") ||
                arg.starts_with("--ds-issue-cap-mode=") ||
                arg.starts_with("--tensor-load-wmma-space=") ||
                arg.starts_with("--tensor-load-ds-load-gap-cycles=") ||
                arg.starts_with("--wmma-queue-depth=") ||
                arg.starts_with("--wmma-queue-cover-cycles=") ||
                arg.starts_with("--wmma-refill-mode=") || arg.starts_with("--wmma-batch-size=") ||
                arg == "--ds-spread" || arg == "--no-ds-spread" ||
                arg.starts_with("--barrier-half-slack=") ||
                arg.starts_with("--wmma-barrier-cover-cycles=") ||
                arg.starts_with("--ds-catch-up-pace=") || arg.starts_with("--ds-catch-up-mode=") ||
                arg.starts_with("--ds-batch-wmmas=") ||
                arg.starts_with("--ds-read-cycles-per-load=") ||
                arg.starts_with("--wmma-refill-to-cycles=") ||
                arg.starts_with("--global-read-queue-depth=") ||
                arg.starts_with("--global-read-drain-latency=") ||
                arg.starts_with("--merge-barrier-threshold=") ||
                arg == "--enable-wmma-hide-budget-prescan" ||
                arg == "--enable-esm2-track-valu-vsrc" ||
                arg.starts_with("--wait-alu-hold-strict-count=") ||
                arg == "--wait-alu-scoreboard" || arg.starts_with("--prefetch-lead-wmmas=") ||
                arg.starts_with("--prefetch-lead-cycles=") ||
                arg.starts_with("--prefetch-lead-min-stage-wmmas=") ||
                arg.starts_with("--war-gate-wmmas=") || arg == "--ds-slot-first" ||
                arg.starts_with("--vgpr-msb-mode=") || arg == "--vgpr-msb-unused-slots-dont-care" ||
                arg == "--no-vgpr-msb-unused-slots-dont-care" || arg == "--no-tensor-op-vnop" ||
                arg == "--from-label" || arg == "--to-label" ||
                arg.starts_with("--optimization-pipeline=") || isKernelConfigArg(arg))
                continue;
            // Two-arg flags: skip both the flag and its value so the value
            // doesn't get mistaken for a pass name and the flag doesn't get
            // mistaken for a missing pass (e.g. `--debug-pass FooPass` was
            // emitting `Warning: Unknown pass 'debug-pass'` because the
            // `--` prefix was stripped and `debug-pass` wasn't a known pass).
            if (arg == "-o" || arg == "--debug-pass" || arg == "--TileA0" || arg == "--TileB0" ||
                arg == "--TileM0" || arg == "--NumGRA" || arg == "--NumGRB" || arg == "--NumGRM" ||
                arg == "--NumWaves") {
                ++i;  // skip the value argument
                continue;
            }
            std::string body = arg.substr(2);  // strip "--"
            RequestedPass rp;
            size_t eq = body.find('=');
            if (eq == std::string::npos) {
                rp.name = std::move(body);
            } else {
                rp.name = body.substr(0, eq);
                std::string rest = body.substr(eq + 1);
                size_t start = 0;
                while (start <= rest.size()) {
                    size_t comma = rest.find(',', start);
                    std::string tok = rest.substr(
                        start, comma == std::string::npos ? std::string::npos : comma - start);
                    trimWhitespace(tok);
                    if (!tok.empty()) rp.args.push_back(std::move(tok));
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
            }
            passes.push_back(std::move(rp));
        }
    }
    return passes;
}

static bool parseUint32Value(const std::string& value, uint32_t& out) {
    if (value.empty()) return false;
    uint64_t result = 0;
    for (unsigned char c : value) {
        if (!std::isdigit(c)) return false;
        result = result * 10 + static_cast<uint64_t>(c - '0');
        if (result > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(result);
    return true;
}

static bool parseGemmTileField(const char* flag, const std::string& value, uint32_t& field,
                               std::string& error) {
    if (parseUint32Value(value, field)) return true;
    error = std::string("Invalid value for ") + flag;
    return false;
}

static bool parseGemmTileConfigOptions(int argc, char** argv, stinkytofu::GemmTileConfig& config,
                                       std::string& error) {
    config = {};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto parseAssign = [&](const char* prefix, const char* flag, uint32_t& field) -> bool {
            if (!a.starts_with(prefix)) return true;
            return parseGemmTileField(flag, a.substr(std::strlen(prefix)), field, error);
        };
        auto parseNext = [&](const char* flag, uint32_t& field) -> bool {
            if (a != flag) return true;
            if (i + 1 >= argc) return true;
            return parseGemmTileField(flag, argv[++i], field, error);
        };

        if (!parseAssign("--TileA0=", "--TileA0", config.TileA0)) return false;
        if (a.starts_with("--TileA0=")) continue;
        if (!parseAssign("--TileB0=", "--TileB0", config.TileB0)) return false;
        if (a.starts_with("--TileB0=")) continue;
        if (!parseAssign("--TileM0=", "--TileM0", config.TileM0)) return false;
        if (a.starts_with("--TileM0=")) continue;
        if (!parseAssign("--NumGRA=", "--NumGRA", config.NumGRA)) return false;
        if (a.starts_with("--NumGRA=")) continue;
        if (!parseAssign("--NumGRB=", "--NumGRB", config.NumGRB)) return false;
        if (a.starts_with("--NumGRB=")) continue;
        if (!parseAssign("--NumGRM=", "--NumGRM", config.NumGRM)) return false;
        if (a.starts_with("--NumGRM=")) continue;
        if (!parseAssign("--NumWaves=", "--NumWaves", config.NumWaves)) return false;
        if (a.starts_with("--NumWaves=")) continue;

        if (!parseNext("--TileA0", config.TileA0)) return false;
        if (a == "--TileA0") continue;
        if (!parseNext("--TileB0", config.TileB0)) return false;
        if (a == "--TileB0") continue;
        if (!parseNext("--TileM0", config.TileM0)) return false;
        if (a == "--TileM0") continue;
        if (!parseNext("--NumGRA", config.NumGRA)) return false;
        if (a == "--NumGRA") continue;
        if (!parseNext("--NumGRB", config.NumGRB)) return false;
        if (a == "--NumGRB") continue;
        if (!parseNext("--NumGRM", config.NumGRM)) return false;
        if (a == "--NumGRM") continue;
        if (!parseNext("--NumWaves", config.NumWaves)) return false;
        if (a == "--NumWaves") continue;
    }
    return true;
}

static void printKernelConfigHelp(std::ostream& os) {
    os << "  Kernel configuration (GemmTileConfig fields):\n";
    os << "  --TileA0 <n>        (or --TileA0=<n>)\n";
    os << "  --TileB0 <n>        (or --TileB0=<n>)\n";
    os << "  --TileM0 <n>        (or --TileM0=<n>)\n";
    os << "  --NumGRA <n>        (or --NumGRA=<n>)\n";
    os << "  --NumGRB <n>        (or --NumGRB=<n>)\n";
    os << "  --NumGRM <n>        (or --NumGRM=<n>)\n";
    os << "  --NumWaves <n>      (or --NumWaves=<n>)\n";
}
}  // namespace

//: `st.metadata "key" { ... }` at column 0 carries raw text -- a frame contract is line-oriented
//: and hand-written, so escaping it into a quoted string would defeat the point of the format.
static std::map<std::string, std::string> extractStirMetadata(std::string& source) {
    std::map<std::string, std::string> out;
    std::istringstream in(source);
    std::ostringstream kept;
    std::string line, key, body;
    bool inside = false;
    while (std::getline(in, line)) {
        if (!inside && line.rfind("st.metadata", 0) == 0) {
            const size_t first = line.find('"');
            const size_t last = line.find('"', first + 1);
            if (first == std::string::npos || last == std::string::npos ||
                line.find('{', last) == std::string::npos) {
                std::cerr << "Error: st.metadata needs `st.metadata \"key\" {`\n";
                continue;
            }
            key = line.substr(first + 1, last - first - 1);
            body.clear();
            inside = true;
            continue;
        }
        if (inside) {
            if (line == "}") {
                out[key] = body;
                inside = false;
            } else {
                body += line;
                body += "\n";
            }
            continue;
        }
        kept << line << "\n";
    }
    source = kept.str();
    return out;
}

int main(int argc, char** argv) {
    BackendRegistry::registerAllBackends();
    AllocatorRegistry::registerAllAllocators();
    AllocationRulesRegistry::registerAll();

    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " [options] <ir_file> [--pass1] [--pass2] ...\n\n";
        std::cerr << "Options:\n";
        std::cerr << "  --arch <arch>    Target architecture. Supported:";
        for (const auto& key : BackendRegistry::getRegisteredArchKeys()) std::cerr << " " << key;
        std::cerr << "\n";
        std::cerr << "                   May carry target ID qualifiers (xnack+, xnack-,\n";
        std::cerr << "                   sramecc+, sramecc-), e.g. gfx1250:xnack-, standing in\n";
        std::cerr << "                   for the rocisa archCaps only TensileLite can supply.\n";
        std::cerr << "                   xnack- reports EnableXnackReplay=false, so passes that\n";
        std::cerr << "                   guard against replay (Gfx1250XnackHazardPass, the SW\n";
        std::cerr << "                   instruction prefetch passes) emit no s_wait_xcnt drain.\n";
        std::cerr << "  -O<N>            Run the registered pipeline at opt level N (0-3)\n";
        std::cerr << "  --optimization-pipeline=<name>\n";
        std::cerr << "                   With -O<N>: the gfx1250 pipeline to run (ModuleOptions\n";
        std::cerr << "                   OptimizationPipeline). Empty (the default): the full\n";
        std::cerr << "                   pipeline; fmha-minimal: VRegPlacementPass and\n";
        std::cerr << "                   InsertVgprMsbPass only. fmha-minimal needs -O0; a\n";
        std::cerr << "                   module it refuses\n";
        std::cerr << "                   stops with FATAL ERROR naming every reason. Under\n";
        std::cerr << "                   fmha-minimal the tool does not set\n";
        std::cerr << "                   RequiresXCntForVolatileVMEM, EnableXnackReplay and\n";
        std::cerr << "                   RequiresVNopAfterTensorOp, which it sets for gfx1250\n";
        std::cerr << "                   otherwise: the passes that honour them do not run.\n";
        std::cerr << "                   The v_nop after a tensor op is the input's.\n";
        std::cerr << "  --remarks        Enable optimization remarks on stderr\n";
        std::cerr << "  --verify-each    Verify StinkyTofu ASM IR after every pass\n";
        std::cerr << "  --dump-passes    Dump IR before/after each pass into before.txt and\n";
        std::cerr << "                   after.txt in the working directory (implied by\n";
        std::cerr << "                   --debug-pass)\n";
        std::cerr << "  --time-passes    Report per-pass wall time on stderr\n";
        std::cerr << "  --list-passes    List all available passes\n";
        std::cerr << "  --version        Show version information\n";
        std::cerr << "  --help           Show this help message\n\n";
        printKernelConfigHelp(std::cerr);
        std::cerr << "\nInput formats:\n";
        std::cerr << "  <file>.stir      StinkyTofu IR text format (default)\n";
        std::cerr << "  <file>.s         Raw GPU assembly (auto-detected by extension)\n\n";
        std::cerr << "Output flags:\n";
        std::cerr << "  --print-output   Emit optimized IR (StinkyTofu text format)\n";
        std::cerr << "  --emit-asm       Emit optimized GPU assembly (always on for .s input)\n";
        std::cerr << "  -o <file>        Write output to file instead of stdout\n";
        std::cerr
            << "  --from-label <label>  Start of region to optimize (label name, inclusive)\n";
        std::cerr << "  --to-label <label>    End of region to optimize (label name, inclusive)\n";
        std::cerr << "                        Required for .s input when passes are specified.\n";
        std::cerr
            << "                        Labels can be any identifier added to the asm file.\n";
        std::cerr << "  --preserve-symbolic-regs  Preserve and re-emit symbolic register names\n";
        std::cerr << "                            (e.g. v[vgprSerialPersist-768]) instead of the\n";
        std::cerr << "                            resolved numeric form (v255). Best used with\n";
        std::cerr << "                            no passes, since passes operate on numeric\n";
        std::cerr << "                            indices and can leave symbolic names stale.\n";
        std::cerr << "  --preserve-comments       Preserve and re-emit trailing source comments\n";
        std::cerr << "                            (// ... or ;) attached to each instruction,\n";
        std::cerr << "                            label, or .set directive. Best used with no\n";
        std::cerr << "                            passes; passes that rewrite or insert\n";
        std::cerr << "                            instructions may leave comments stale.\n\n";
        std::cerr << "Example:\n";
        std::cerr << "  " << argv[0] << " --arch <arch> input.stir --StinkyDAGSchedulerPass\n";
        std::cerr << "  " << argv[0]
                  << " --arch <arch> input.s   --StinkyDAGSchedulerPass --emit-asm\n";
        return 1;
    }

    // Check for special options
    std::string firstArg = argv[1];
    if (firstArg == "--list-passes") {
        printAvailablePasses();
        return 0;
    }
    if (firstArg == "--version") {
        std::cout << "stinkytofu-opt " << STINKYTOFU_VERSION_MAJOR << "."
                  << STINKYTOFU_VERSION_MINOR << "." << STINKYTOFU_VERSION_PATCH;
        constexpr char tweak[] = STINKYTOFU_VERSION_TWEAK;
        if (tweak[0] != '\0') std::cout << "-" << tweak;
        std::cout << "\n";
        return 0;
    }
    if (firstArg == "--help") {
        std::cerr << "stinkytofu-opt - StinkyTofu IR optimizer\n\n";
        std::cerr << "Usage: " << argv[0] << " [options] <ir_file> [--pass1] [--pass2] ...\n\n";
        std::cerr << "Options:\n";
        std::cerr << "  --arch <arch>    Target architecture. Supported:";
        for (const auto& key : BackendRegistry::getRegisteredArchKeys()) std::cerr << " " << key;
        std::cerr << "\n";
        std::cerr << "                   May carry target ID qualifiers (xnack+, xnack-,\n";
        std::cerr << "                   sramecc+, sramecc-), e.g. gfx1250:xnack-, standing in\n";
        std::cerr << "                   for the rocisa archCaps only TensileLite can supply.\n";
        std::cerr << "                   xnack- reports EnableXnackReplay=false, so passes that\n";
        std::cerr << "                   guard against replay (Gfx1250XnackHazardPass, the SW\n";
        std::cerr << "                   instruction prefetch passes) emit no s_wait_xcnt drain.\n";
        std::cerr << "  -O<N>            Run the registered pipeline at opt level N (0-3)\n";
        std::cerr << "  --optimization-pipeline=<name>\n";
        std::cerr << "                   With -O<N>: the gfx1250 pipeline to run (ModuleOptions\n";
        std::cerr << "                   OptimizationPipeline). Empty (the default): the full\n";
        std::cerr << "                   pipeline; fmha-minimal: VRegPlacementPass and\n";
        std::cerr << "                   InsertVgprMsbPass only. fmha-minimal needs -O0; a\n";
        std::cerr << "                   module it refuses\n";
        std::cerr << "                   stops with FATAL ERROR naming every reason. Under\n";
        std::cerr << "                   fmha-minimal the tool does not set\n";
        std::cerr << "                   RequiresXCntForVolatileVMEM, EnableXnackReplay and\n";
        std::cerr << "                   RequiresVNopAfterTensorOp, which it sets for gfx1250\n";
        std::cerr << "                   otherwise: the passes that honour them do not run.\n";
        std::cerr << "                   The v_nop after a tensor op is the input's.\n";
        std::cerr << "  --remarks        Enable optimization remarks on stderr\n";
        std::cerr << "  --verify-each    Verify StinkyTofu ASM IR after every pass\n";
        std::cerr << "  --dump-passes    Dump IR before/after each pass into before.txt and\n";
        std::cerr << "                   after.txt in the working directory (implied by\n";
        std::cerr << "                   --debug-pass)\n";
        std::cerr << "  --time-passes    Report per-pass wall time on stderr\n";
        std::cerr << "  --list-passes    List all available passes\n";
        std::cerr << "  --version        Show version information\n";
        std::cerr << "  --help           Show this help message\n\n";
        printKernelConfigHelp(std::cerr);
        std::cerr << "\nInput formats:\n";
        std::cerr << "  <file>.stir      StinkyTofu IR text format (default)\n";
        std::cerr << "  <file>.s         Raw GPU assembly (auto-detected by extension)\n\n";
        std::cerr << "Output flags:\n";
        std::cerr << "  --print-output   Emit optimized IR (StinkyTofu text format)\n";
        std::cerr << "  --emit-asm       Emit optimized GPU assembly (always on for .s input)\n";
        std::cerr << "  -o <file>        Write output to file instead of stdout\n";
        std::cerr
            << "  --from-label <label>  Start of region to optimize (label name, inclusive)\n";
        std::cerr << "  --to-label <label>    End of region to optimize (label name, inclusive)\n";
        std::cerr << "                        Required for .s input when passes are specified.\n";
        std::cerr
            << "                        Labels can be any identifier added to the asm file.\n";
        std::cerr << "  --preserve-symbolic-regs  Preserve and re-emit symbolic register names\n";
        std::cerr << "                            (e.g. v[vgprSerialPersist-768]) instead of the\n";
        std::cerr << "                            resolved numeric form (v255). Best used with\n";
        std::cerr << "                            no passes, since passes operate on numeric\n";
        std::cerr << "                            indices and can leave symbolic names stale.\n";
        std::cerr << "  --preserve-comments       Preserve and re-emit trailing source comments\n";
        std::cerr << "                            (// ... or ;) attached to each instruction,\n";
        std::cerr << "                            label, or .set directive. Best used with no\n";
        std::cerr << "                            passes; passes that rewrite or insert\n";
        std::cerr << "                            instructions may leave comments stale.\n\n";
        printAvailablePasses();
        return 0;
    }

    // Parse architecture option
    std::array<int, 3> arch = {12, 5, 0};  // default gfx1250
    // Concrete stepping identity when the user named one (e.g. "gfx1250v0"). Steppings that share
    // an ISA triple (gfx1250 v1 vs gfx1250v0 on {12,5,0}) are indistinguishable by triple, so the
    // triple-based getGfxArchID() first-matches v1. When the user names a stepping, resolve the
    // GfxArchID by identity instead. Empty => no name given, keep the legacy triple behavior.
    std::string resolvedArchName;
    // Set by a `:xnack-` qualifier on --arch; see the target ID split below.
    bool xnackReplayOff = false;
    int irFileIdx = 1;
    int passStartIdx = 2;

    if (firstArg == "--arch") {
        if (argc < 4) {
            std::cerr << "Error: --arch requires an architecture argument. Supported:";
            for (const auto& key : BackendRegistry::getRegisteredArchKeys())
                std::cerr << " " << key;
            std::cerr << "\n";
            return 1;
        }

        std::string archStr = argv[2];
        // A target ID may carry qualifiers (gfx1250:xnack-), spelled as TensileLite and the
        // hipBLASLt/hipSPARSELt builds spell them. A qualifier names a driver configuration, not
        // a different architecture, so split it off before resolving the arch and let it stand in
        // for the rocisa archCaps only TensileLite can supply. An unrecognized qualifier is an
        // error rather than ignored: a typo that quietly left replay protection on would look
        // exactly like a successful run.
        const std::string archSpec = archStr;
        if (const auto colon = archStr.find(':'); colon != std::string::npos) {
            std::stringstream qualifiers(archStr.substr(colon + 1));
            archStr = archStr.substr(0, colon);
            std::string qualifier;
            // A target ID settles each feature once. Seeing one twice means the
            // spec contradicts itself (gfx1250:xnack-:xnack+) or repeats itself,
            // and first-one-wins would quietly pick a replay mode for a spec that
            // never named one -- the same silent-wrong-answer an unknown
            // qualifier is rejected to avoid.
            bool sawXnack = false, sawSramecc = false;
            while (std::getline(qualifiers, qualifier, ':')) {
                const bool isXnack = qualifier == "xnack+" || qualifier == "xnack-";
                const bool isSramecc = qualifier == "sramecc+" || qualifier == "sramecc-";
                if (!isXnack && !isSramecc) {
                    std::cerr << "Error: Unknown target ID qualifier '" << qualifier << "' in '"
                              << archSpec << "'. Supported: xnack+, xnack-, sramecc+, sramecc-\n";
                    return 1;
                }
                if ((isXnack && sawXnack) || (isSramecc && sawSramecc)) {
                    std::cerr << "Error: Repeated target ID qualifier '" << qualifier << "' in '"
                              << archSpec << "'; a target ID names each feature at most once.\n";
                    return 1;
                }
                sawXnack = sawXnack || isXnack;
                sawSramecc = sawSramecc || isSramecc;
                if (qualifier == "xnack-") xnackReplayOff = true;
            }
        }
        // Resolve by concrete identity name first so a stepping variant sharing a triple
        // (e.g. gfx1250v0) is selectable at runtime. getArchInfo(name) returns nullptr on a name
        // not registered as an identity in this build (no assert), so a plain triple spelling
        // (e.g. gfx942 in a gfx1250 build) falls through to the triple parser, and a stepping name
        // absent from this build fails cleanly at the getArchPipeline() check below.
        if (const auto* namedInfo = ArchHelper::getInstance().getArchInfo(archStr)) {
            arch = {static_cast<int>(namedInfo->major), static_cast<int>(namedInfo->minor),
                    static_cast<int>(namedInfo->stepping)};
            resolvedArchName = archStr;
        } else if (!BackendRegistry::parseArchKey(archStr, arch)) {
            std::cerr << "Error: Invalid architecture format '" << archSpec
                      << "'. Expected gfx<major><minor><stepping> (e.g. gfx1250)\n";
            return 1;
        }

        if (!BackendRegistry::getArchPipeline(arch)) {
            std::cerr << "Error: Unsupported architecture '" << archSpec << "'\n";
            std::cerr << "Supported architectures:";
            for (const auto& key : BackendRegistry::getRegisteredArchKeys())
                std::cerr << " " << key;
            std::cerr << "\n";
            return 1;
        }

        irFileIdx = 3;
        passStartIdx = 4;
        std::cout << "Target architecture: " << archSpec << "\n";
    }

    std::string filename = argv[irFileIdx];

    stinkytofu::GemmTileConfig gemmTileConfig;
    std::string gemmTileConfigError;
    if (!parseGemmTileConfigOptions(argc, argv, gemmTileConfig, gemmTileConfigError)) {
        std::cerr << "Error: " << gemmTileConfigError << "\n";
        return 1;
    }

    stinkytofu::PassFeatureConfig passFeatureConfig = getPassFeatureConfig();

    // Parse --vgpr-msb-mode=none|msb8|msb16 (override of ToolchainCaps::probe).
    // Useful when running on a host whose comgr doesn't know the target ISA,
    // so the FileCheck/regression tests can pin the mode explicitly.
    std::optional<stinkytofu::VgprMsbMode> vgprMsbOverride;
    // --[no-]vgpr-msb-unused-slots-dont-care: whether the bank slots an
    // instruction does not use are don't-care (VgprMsbUnusedSlotsDontCare). The
    // module option's default, so both modes emit setters as the pipeline does.
    bool vgprMsbUnusedSlotsDontCare =
        stinkytofu::StinkyAsmModule::ModuleOptions{}.VgprMsbUnusedSlotsDontCare;
    // --no-tensor-op-vnop: report RequiresVNopAfterTensorOp as false for a target that has
    // it, so InsertTensorOpVNopPass places no v_nop after a tensor op and the scheduler costs
    // none.
    bool tensorOpVNop = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--no-tensor-op-vnop") tensorOpVNop = false;
        if (a == "--vgpr-msb-unused-slots-dont-care") vgprMsbUnusedSlotsDontCare = true;
        if (a == "--no-vgpr-msb-unused-slots-dont-care") vgprMsbUnusedSlotsDontCare = false;
        if (a.starts_with("--vgpr-msb-mode=")) {
            std::string val = a.substr(std::string("--vgpr-msb-mode=").size());
            if (val == "none")
                vgprMsbOverride = stinkytofu::VgprMsbMode::None;
            else if (val == "msb8")
                vgprMsbOverride = stinkytofu::VgprMsbMode::Msb8;
            else if (val == "msb16")
                vgprMsbOverride = stinkytofu::VgprMsbMode::Msb16;
            else {
                std::cerr << "Error: --vgpr-msb-mode expects none|msb8|msb16, got '" << val
                          << "'\n";
                return 1;
            }
        }
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.starts_with("--ds-read-order=")) {
            std::string val = a.substr(16);
            if (val == "ProgramOrder")
                passFeatureConfig.dagFeatures.dsReadOrder =
                    stinkytofu::PassFeatureConfig::DsReadOrder::ProgramOrder;
            else if (val == "Ascending")
                passFeatureConfig.dagFeatures.dsReadOrder =
                    stinkytofu::PassFeatureConfig::DsReadOrder::Ascending;
            else if (val == "AscendingCache")
                passFeatureConfig.dagFeatures.dsReadOrder =
                    stinkytofu::PassFeatureConfig::DsReadOrder::AscendingCache;
        } else if (a.starts_with("--ds-read-queue-depth=")) {
            passFeatureConfig.dagFeatures.dsReadQueueDepth = std::stoi(a.substr(22));
        } else if (a.starts_with("--ds-read-drain-latency=")) {
            passFeatureConfig.dagFeatures.dsReadDrainLatency = std::stoi(a.substr(24));
        } else if (isRemovedDsPacingFlag(a)) {
            std::cerr << "warning: " << a.substr(0, a.find('=')) << " was removed with the legacy "
                      << "ds_load pacing and is ignored\n";
        } else if (a.starts_with("--tensor-load-wmma-space=")) {
            passFeatureConfig.dagFeatures.tensorLoadWmmaSpace = std::stoi(a.substr(25));
        } else if (a.starts_with("--tensor-load-ds-load-gap-cycles=")) {
            passFeatureConfig.dagFeatures.tensorLoadDsLoadGapCycles =
                std::stoi(a.substr(std::string("--tensor-load-ds-load-gap-cycles=").size()));
        } else if (a.starts_with("--wmma-queue-cover-cycles=")) {
            passFeatureConfig.dagFeatures.wmmaQueueCoverCycles =
                std::stoi(a.substr(std::string("--wmma-queue-cover-cycles=").size()));
        } else if (a == "--wmma-barrier-cover-cycles" ||
                   a.starts_with("--wmma-barrier-cover-cycles=")) {
            std::cerr << "warning: --wmma-barrier-cover-cycles was removed; a barrier issues "
                      << "when its threshold is met, and the flag is ignored\n";
        } else if (a.starts_with("--wmma-queue-depth=")) {
            std::cerr << "warning: --wmma-queue-depth was removed; the WMMA queue depth is the "
                      << "hardware's (5 for v_wmma_scale*, 8 otherwise), and the flag is ignored\n";
        } else if (a == "--ds-spread") {
            passFeatureConfig.dagFeatures.dsSpread = true;
        } else if (a == "--no-ds-spread") {
            passFeatureConfig.dagFeatures.dsSpread = false;
        } else if (a.starts_with("--ds-batch-wmmas=")) {
            passFeatureConfig.dagFeatures.dsBatchWmmas =
                std::stoi(a.substr(std::string("--ds-batch-wmmas=").size()));
        } else if (a.starts_with("--ds-catch-up-pace=")) {
            passFeatureConfig.dagFeatures.dsCatchUpPace =
                std::stoi(a.substr(std::string("--ds-catch-up-pace=").size()));
        } else if (a.starts_with("--ds-catch-up-mode=")) {
            const std::string v = a.substr(std::string("--ds-catch-up-mode=").size());
            if (const auto mode = stinkytofu::parseDsCatchUpModeToken(v)) {
                passFeatureConfig.dagFeatures.dsCatchUpMode =
                    static_cast<stinkytofu::PassFeatureConfig::DsCatchUpMode>(*mode);
            } else {
                std::cerr << "warning: --ds-catch-up-mode expects manual|auto, got '" << v
                          << "'; keeping the current mode\n";
            }
        } else if (a.starts_with("--ds-read-cycles-per-load=")) {
            passFeatureConfig.dagFeatures.dsReadCyclesPerLoad =
                std::stoi(a.substr(std::string("--ds-read-cycles-per-load=").size()));
        } else if (a.starts_with("--wmma-refill-mode=")) {
            const std::string v = a.substr(std::string("--wmma-refill-mode=").size());
            passFeatureConfig.dagFeatures.wmmaRefillMode =
                (v == "dynamic" || v == "1")
                    ? stinkytofu::PassFeatureConfig::WmmaRefillMode::Dynamic
                    : stinkytofu::PassFeatureConfig::WmmaRefillMode::Fixed;
        } else if (a.starts_with("--wmma-batch-size=")) {
            passFeatureConfig.dagFeatures.wmmaBatchSize =
                std::max(1, std::stoi(a.substr(std::string("--wmma-batch-size=").size())));
        } else if (a.starts_with("--wmma-refill-to-cycles=")) {
            passFeatureConfig.dagFeatures.wmmaRefillToCycles =
                std::stoi(a.substr(std::string("--wmma-refill-to-cycles=").size()));
        } else if (a.starts_with("--global-read-queue-depth=")) {
            passFeatureConfig.dagFeatures.globalReadQueueDepth = std::stoi(a.substr(26));
        } else if (a.starts_with("--global-read-drain-latency=")) {
            passFeatureConfig.dagFeatures.globalReadDrainLatency = std::stoi(a.substr(28));
        } else if (a == "--enable-esm2-track-valu-vsrc") {
            passFeatureConfig.dagFeatures.enableESM2TrackValuVsrc = true;
        } else if (a.starts_with("--wait-alu-hold-strict-count=")) {
            passFeatureConfig.dagFeatures.waitAluHoldStrictCount = std::stoi(a.substr(29));
        } else if (a == "--wait-alu-scoreboard") {
            passFeatureConfig.dagFeatures.waitAluScoreboard = true;
        } else if (a.starts_with("--prefetch-lead-wmmas=")) {
            passFeatureConfig.dagFeatures.prefetchLeadWmmas = std::stoi(a.substr(22));
        } else if (a.starts_with("--prefetch-lead-cycles=")) {
            passFeatureConfig.dagFeatures.prefetchLeadCycles = std::stoi(a.substr(23));
        } else if (a.starts_with("--prefetch-lead-min-stage-wmmas=")) {
            passFeatureConfig.dagFeatures.prefetchLeadMinStageWmmas = std::stoi(a.substr(32));
        } else if (a.starts_with("--war-gate-wmmas=")) {
            passFeatureConfig.dagFeatures.warGateWmmas = std::stoi(a.substr(17));
        } else if (a.starts_with("--merge-barrier-threshold=")) {
            passFeatureConfig.dagFeatures.mergeBarrierThreshold = std::stoi(a.substr(26));
        }
    }

    // Parse and validate user-specified passes from command line
    std::vector<RequestedPass> requestedPasses = parsePassNames(argc, argv, passStartIdx);
    int optLevel = extractOptLevel(argc, argv);

    if (optLevel >= 0 && !requestedPasses.empty()) {
        std::cerr << "Error: -O<N> (pipeline mode) and individual --<Pass> flags are mutually "
                     "exclusive\n";
        return 1;
    }

    if (!requestedPasses.empty()) {
        std::cerr << "\n=== Adding Passes ===\n";
        for (const auto& rp : requestedPasses) {
            if (createPassByName(rp.name, rp.args)) {
                std::cerr << "Adding pass: " << rp.name;
                if (!rp.args.empty()) {
                    std::cerr << " (args:";
                    for (const auto& a : rp.args) std::cerr << " " << a;
                    std::cerr << ")";
                }
                std::cerr << "\n";
            } else {
                std::cerr << "Warning: Unknown pass '" << rp.name << "' - skipping\n";
                std::cerr << "Use --list-passes to see available passes\n";
            }
        }
        std::cerr << "\n";
    } else {
        std::cerr << "\n=== No optimization passes specified ===\n";
        std::cerr << "Only deserialization will be performed.\n";
        std::cerr << "Use --list-passes to see available passes.\n\n";
    }

    // Check for --print-output, --emit-asm, -o, --from-label, --to-label,
    // --preserve-symbolic-regs, --preserve-comments flags
    bool printOutput = false;
    bool emitAsm = false;
    bool enableRemarks = false;
    bool verifyEach = false;
    // Off by default: createDebugPrintInstrumentation() opens before.txt/after.txt
    // eagerly, so installing it unconditionally littered the working directory of every
    // run. Mirrors the needsFileOutput gate the pipeline path already has.
    bool dumpPasses = false;
    bool timePasses = false;
    bool preserveSymbolicRegs = false;
    bool preserveComments = false;
    std::string outputFile;
    std::string fromLabel;
    std::string toLabel;
    std::optional<std::string> optimizationPipeline;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--print-output") printOutput = true;
        if (std::string(argv[i]) == "--emit-asm") emitAsm = true;
        if (std::string(argv[i]) == "--remarks") enableRemarks = true;
        if (std::string(argv[i]) == "--verify-each") verifyEach = true;
        if (std::string(argv[i]) == "--dump-passes") dumpPasses = true;
        if (std::string(argv[i]) == "--time-passes") timePasses = true;
        if (std::string(argv[i]) == "--preserve-symbolic-regs") preserveSymbolicRegs = true;
        if (std::string(argv[i]) == "--preserve-comments") preserveComments = true;
        if (std::string(argv[i]) == "--debug-pass" && i + 1 < argc) {
            // Naming a pass to debug is only meaningful with the dumps on.
            dumpPasses = true;
            stinkytofu::PassManagerDebugConfig::addDebugOnly(argv[++i]);
        }
        if (std::string(argv[i]) == "-o" && i + 1 < argc) outputFile = argv[++i];
        if (std::string(argv[i]) == "--from-label" && i + 1 < argc) fromLabel = argv[++i];
        if (std::string(argv[i]) == "--to-label" && i + 1 < argc) toLabel = argv[++i];
        if (std::string(argv[i]).starts_with("--optimization-pipeline="))
            optimizationPipeline =
                std::string(argv[i]).substr(std::strlen("--optimization-pipeline="));
    }

    // OptimizationPipeline picks the pipeline -O<N> runs, so it needs -O<N>, and an
    // unknown name is reported here instead of aborting the pipeline. A module the named
    // pipeline refuses is reported by the gfx1250 pipeline builder (FATAL ERROR, every reason).
    bool fmhaMinimalPipeline = false;
    if (optimizationPipeline) {
        if (optLevel < 0) {
            std::cerr << "Error: --optimization-pipeline applies to the -O<N> pipeline only\n";
            return 1;
        }
        stinkytofu::StinkyAsmModule::ModuleOptions options{};
        options.OptimizationPipeline = *optimizationPipeline;
        const auto kind = options.pipeline();
        if (kind.hasError()) {
            std::cerr << "Error: " << kind.getError() << "\n";
            return 1;
        }
        fmhaMinimalPipeline =
            *kind == stinkytofu::StinkyAsmModule::ModuleOptions::PipelineKind::FmhaMinimal;
    }

    // Auto-detect assembly input by file extension (.s)
    bool isAsmInput = filename.size() >= 2 && filename.substr(filename.size() - 2) == ".s";
    if (isAsmInput) emitAsm = true;  // default output for asm input is asm

    // For .s input with passes, --from-label and --to-label are required so passes
    // run only on the intended region (loop body) rather than the entire kernel.
    if (isAsmInput && !requestedPasses.empty() && (fromLabel.empty() || toLabel.empty())) {
        std::cerr << "Error: --from-label and --to-label are required when running passes on "
                     ".s input.\n";
        std::cerr << "  Add labels to your assembly to mark the region to optimize, e.g.:\n";
        std::cerr << "    my_region_start:\n";
        std::cerr << "    <instructions>\n";
        std::cerr << "    my_region_end:\n";
        std::cerr << "  Then run: --from-label my_region_start --to-label my_region_end\n";
        return 1;
    }

    // Read the input file
    std::ifstream inputFile(filename);
    if (!inputFile) {
        std::cerr << "Error: Cannot open input file '" << filename << "'\n";
        return 1;
    }
    std::stringstream fileBuffer;
    fileBuffer << inputFile.rdbuf();
    std::string fileContent = fileBuffer.str();
    const auto stirMetadata = extractStirMetadata(fileContent);

    // Prefer the named stepping's identity when the user gave one; the triple alone first-matches
    // v1 for steppings that share it. resolvedArchName is only set after getArchInfo(name)
    // confirmed the name is registered, so getGfxArchID(name) here never hits its assert path.
    GfxArchID archID = resolvedArchName.empty() ? getGfxArchID(arch[0], arch[1], arch[2])
                                                : getGfxArchID(resolvedArchName);

    stinkytofu::MultiParseResult parsed;
    std::shared_ptr<stinkytofu::SignatureBase> asmSignature;  // non-null for .s input with header

    if (isAsmInput) {
        // Parse raw GPU assembly via RawAsmParser → ParsedFunction
        stinkytofu::RawAsmParserOptions parserOpts;
        parserOpts.preserveSymbolicNames = preserveSymbolicRegs;
        parserOpts.preserveComments = preserveComments;
        auto asmResult = stinkytofu::parseRawAsmString(fileContent, archID, parserOpts);
        if (asmResult.hasErrors()) {
            std::cerr << "Error: Failed to parse assembly input file\n";
            for (const auto& diag : asmResult.diagnostics)
                std::cerr << "  " << diag.getMessage() << "\n";
            return 1;
        }
        for (const auto& diag : asmResult.diagnostics)
            std::cerr << "Warning: " << diag.getMessage() << "\n";
        asmSignature = std::move(asmResult.signature);
        if (asmResult.parsedFunction)
            parsed.functions.push_back(std::move(asmResult.parsedFunction));
    } else {
        // Parse StinkyTofu IR text format
        parsed = stinkytofu::parseAllSourceStringsWithDiagnostics(fileContent);
        if (parsed.hasErrors()) {
            std::cerr << "Error: Failed to parse input file\n";
            for (const auto& diag : parsed.diagnostics)
                std::cerr << "  " << diag.getMessage() << "\n";
            return 1;
        }
        // Fall back to single-function parsing for flat format (no st.func)
        if (parsed.functions.empty()) {
            auto singleResult = stinkytofu::parseSourceStringWithDiagnostics(fileContent);
            if (singleResult.parsedFunction)
                parsed.functions.push_back(std::move(singleResult.parsedFunction));
        }
    }

    // If --from-label / --to-label are given, split the flat ParsedFunction into three
    // sections: pre (verbatim), sched (passes applied), post (verbatim).
    // pre and post are wrapped in their own single-block ParsedFunctions so the normal
    // emit path handles them without any passes.
    stinkytofu::MultiParseResult preResult, postResult;
    if (!fromLabel.empty() || !toLabel.empty()) {
        if (fromLabel.empty() || toLabel.empty()) {
            std::cerr << "Error: --from-label and --to-label must both be specified together\n";
            return 1;
        }
        if (parsed.functions.size() != 1) {
            std::cerr << "Error: --from-label/--to-label requires exactly one function\n";
            return 1;
        }
        // Take ownership of the original instruction list and name before splitting.
        // parsed.functions[0] will be replaced below, which would destroy the block
        // and invalidate any reference into it.
        std::string origFuncName = parsed.functions[0]->funcName;
        auto originalInsts = std::move(parsed.functions[0]->blocks[0]->instructions);

        // Find from-label and to-label positions (first occurrence, in case a
        // label name repeats elsewhere in the file).
        int fromIdx = -1, toIdx = -1;
        for (int idx = 0; idx < (int)originalInsts.size(); ++idx) {
            if (!originalInsts[idx]->isLabel) continue;
            if (fromIdx < 0 && originalInsts[idx]->opcodeStr == fromLabel) fromIdx = idx;
            if (toIdx < 0 && originalInsts[idx]->opcodeStr == toLabel) toIdx = idx;
        }
        if (fromIdx < 0) {
            std::cerr << "Error: --from-label '" << fromLabel << "' not found in assembly\n";
            return 1;
        }
        if (toIdx < 0) {
            std::cerr << "Error: --to-label '" << toLabel << "' not found in assembly\n";
            return 1;
        }
        if (toIdx < fromIdx) {
            std::cerr << "Error: --to-label appears before --from-label in the assembly\n";
            return 1;
        }

        // Build pre: [0, fromIdx)
        auto preFunc = std::make_unique<stinkytofu::ParsedFunction>();
        preFunc->funcName = origFuncName + "_pre";
        auto preBlock = std::make_unique<stinkytofu::ParsedBlock>();
        preBlock->blockId = "entry";
        for (int idx = 0; idx < fromIdx; ++idx)
            preBlock->instructions.push_back(std::move(originalInsts[idx]));
        preFunc->blocks.push_back(std::move(preBlock));
        preResult.functions.push_back(std::move(preFunc));

        // Build sched: [fromIdx, toIdx]  (inclusive of both labels)
        auto schedFunc = std::make_unique<stinkytofu::ParsedFunction>();
        schedFunc->funcName = origFuncName;
        auto schedBlock = std::make_unique<stinkytofu::ParsedBlock>();
        schedBlock->blockId = "entry";
        for (int idx = fromIdx; idx <= toIdx; ++idx)
            schedBlock->instructions.push_back(std::move(originalInsts[idx]));
        schedFunc->blocks.push_back(std::move(schedBlock));
        parsed.functions[0] = std::move(schedFunc);

        // Build post: (toIdx, end)
        auto postFunc = std::make_unique<stinkytofu::ParsedFunction>();
        postFunc->funcName = origFuncName + "_post";
        auto postBlock = std::make_unique<stinkytofu::ParsedBlock>();
        postBlock->blockId = "entry";
        for (int idx = toIdx + 1; idx < (int)originalInsts.size(); ++idx)
            postBlock->instructions.push_back(std::move(originalInsts[idx]));
        postFunc->blocks.push_back(std::move(postBlock));
        postResult.functions.push_back(std::move(postFunc));
    }

    // Open output stream (-o <file> or stdout)
    std::ofstream outputFileStream;
    if (!outputFile.empty()) {
        outputFileStream.open(outputFile);
        if (!outputFileStream) {
            std::cerr << "Error: Cannot open output file '" << outputFile << "'\n";
            return 1;
        }
    }
    std::ostream& out = outputFile.empty() ? std::cout : outputFileStream;

    // Helper: emit a Function to the output stream.
    auto emitFunction = [&](stinkytofu::Function& func) {
        if (emitAsm) {
            stinkytofu::AsmEmitterOptions opts;
            opts.emitComments = preserveComments;
            opts.indent = 0;
            opts.useSymbolicNames = preserveSymbolicRegs;
            stinkytofu::StinkyAsmEmitter emitter(opts);
            emitter.emit(out, func);
        } else if (printOutput) {
            func.dump(out);
        }
    };

    // Helper: emit a ParsedFunction verbatim (no passes) to the output stream.
    auto emitVerbatim = [&](stinkytofu::MultiParseResult& mr) {
        for (auto& pf : mr.functions) {
            stinkytofu::Function func(pf->funcName);
            stinkytofu::StinkyIRConverter::populateFunctionFromParsed(*pf, func, archID);
            emitFunction(func);
        }
    };

    // Emit header: use the parsed SignatureBase when available, otherwise verbatim pre-region.
    if (asmSignature && emitAsm) {
        out << asmSignature->toString();
    } else {
        emitVerbatim(preResult);
    }

    // Set to true if any analysis/verification pass reports a failure; surfaced as a
    // non-zero exit code after all functions and output have been processed.
    bool analysisFailed = false;

    // Process each function independently
    for (auto& parsedFunc : parsed.functions) {
        if (optLevel >= 0) {
            // Pipeline mode: create a StinkyAsmModule and run the registered pipeline
            stinkytofu::StinkyAsmModule::ModuleOptions moduleOpts{};
            moduleOpts.OptLevel = optLevel;
            moduleOpts.EnableRemarks = enableRemarks;
            moduleOpts.VerifyEach = verifyEach;
            moduleOpts.TimePasses = timePasses;
            moduleOpts.OptimizationPipeline = optimizationPipeline.value_or("");
            // The --Tile*/--NumGR*/--NumWaves flags are parsed for both modes but
            // used to be applied only in individual-pass mode, so pipeline mode
            // silently ran every kernel with a zeroed tile config. Backend's entry
            // gate now rejects that, which is the right answer for a real kernel
            // but would make these flags unusable here. Forward them instead.
            // GemmTileConfig::NumWaves is WaveGroup0 * WaveGroup1 downstream, so a
            // flat --NumWaves goes in as WaveGroup0 with WaveGroup1 = 1.
            moduleOpts.TileA0 = static_cast<int>(gemmTileConfig.TileA0);
            moduleOpts.TileB0 = static_cast<int>(gemmTileConfig.TileB0);
            moduleOpts.TileM0 = static_cast<int>(gemmTileConfig.TileM0);
            moduleOpts.NumGRA = gemmTileConfig.NumGRA;
            moduleOpts.NumGRB = gemmTileConfig.NumGRB;
            moduleOpts.NumGRM = gemmTileConfig.NumGRM;
            moduleOpts.WaveGroup0 = static_cast<int>(gemmTileConfig.NumWaves);
            moduleOpts.WaveGroup1 = 1;
            // Stand in for rocisa's archCaps, as the individual-pass branch below
            // does. ModuleOptions zero-initialises, so leaving these unset is not
            // "unknown" but an explicit no: pipeline mode would report gfx1250 as
            // having neither XNACK replay nor the volatile-VMEM requirement, and
            // every pass that drains on those would go quiet. Both branches have
            // to answer alike, or -O<N> and the same passes named individually
            // optimise two different machines. fmha-minimal runs none of the passes
            // that read the three (Gfx1250XnackHazardPass, the SW instruction prefetch
            // passes, EpilogueStoreSinkPass, register allocation, InsertTensorOpVNopPass
            // and the passes that cost or check its v_nop) and refuses a module that
            // sets them, so there they stay unset.
            const bool isGfx1250 = arch == std::array<int, 3>{12, 5, 0};
            moduleOpts.RequiresXCntForVolatileVMEM = isGfx1250 && !fmhaMinimalPipeline;
            moduleOpts.EnableXnackReplay = isGfx1250 && !xnackReplayOff && !fmhaMinimalPipeline;
            moduleOpts.RequiresVNopAfterTensorOp =
                isGfx1250 && tensorOpVNop && !fmhaMinimalPipeline;
            moduleOpts.VgprMsbUnusedSlotsDontCare = vgprMsbUnusedSlotsDontCare;
            stinkytofu::StinkyAsmModule module(parsedFunc->funcName, arch, moduleOpts);

            stinkytofu::Function& func = module.getFunction();
            auto result = stinkytofu::StinkyIRConverter::populateFunctionFromParsed(*parsedFunc,
                                                                                    func, archID);
            if (result != stinkytofu::StinkyErrorCode::SUCCESS) {
                std::cerr << "Error: Failed to populate function '" << parsedFunc->funcName
                          << "'\n";
                continue;
            }
            if (asmSignature) {
                func.setMetaData(stinkytofu::kSigTotalVgprsMetaKey,
                                 static_cast<uint64_t>(asmSignature->kernelDescriptor.totalVgprs));
            }

            stinkytofu::Backend backend(module);
            backend.runOptimization();
            if (func.getStringMetaData(stinkytofu::kHazardVerifierReportKey)) analysisFailed = true;

            emitFunction(func);
        } else {
            // Individual pass mode
            stinkytofu::PassManager passManager;
            stinkytofu::registerAllAnalyses(passManager.getAnalysisManager());

            // Pipeline mode gets its session from Backend (ModuleOptions.TimePasses);
            // here there is no module, so the driver owns it.
            stinkytofu::TimePassesSession timing(timePasses, parsedFunc->funcName, std::cerr);

            if (dumpPasses) passManager.addInstrumentation(createDebugPrintInstrumentation());
            if (verifyEach) {
                passManager.addInstrumentation(
                    std::make_shared<stinkytofu::VerifyInstrumentation>());
            }
            if (auto timer = stinkytofu::getActiveTimePasses()) {
                passManager.addInstrumentation(std::move(timer));
            }
            passManager.setPassFeatureConfig(passFeatureConfig);
            gemmTileConfig.arch = arch;
            passManager.setGemmTileConfig(gemmTileConfig);
            auto caps = stinkytofu::ToolchainCaps::probe(archID);
            if (vgprMsbOverride) caps.vgprMsbMode = *vgprMsbOverride;
            caps.vgprMsbUnusedSlotsDontCare = vgprMsbUnusedSlotsDontCare;
            // Stand in for rocisa's archCaps, which only TensileLite can supply.
            caps.requiresXCntForVolatileVMEM = arch == std::array<int, 3>{12, 5, 0};
            caps.enableXnackReplay = arch == std::array<int, 3>{12, 5, 0} && !xnackReplayOff;
            caps.requiresVNopAfterTensorOp = arch == std::array<int, 3>{12, 5, 0} && tensorOpVNop;
            passManager.setAsmCapsConfig(caps);
            if (enableRemarks) passManager.getPassContext().setRemarksEnabled(true);

            for (const auto& rp : requestedPasses) {
                auto pass = createPassByName(rp.name, rp.args);
                if (pass) passManager.addPass(std::move(pass));
            }

            stinkytofu::Function func(parsedFunc->funcName);
            func.setGemmTileConfig(gemmTileConfig);

            auto result = stinkytofu::StinkyIRConverter::populateFunctionFromParsed(*parsedFunc,
                                                                                    func, archID);
            if (result != stinkytofu::StinkyErrorCode::SUCCESS) {
                std::cerr << "Error: Failed to populate function '" << parsedFunc->funcName
                          << "'\n";
                continue;
            }
            if (asmSignature) {
                func.setMetaData(stinkytofu::kSigTotalVgprsMetaKey,
                                 static_cast<uint64_t>(asmSignature->kernelDescriptor.totalVgprs));
            }
            for (const auto& [key, value] : stirMetadata) func.setStringMetaData(key, value);
            if (auto contractText = stirMetadata.find(stinkytofu::kGirFrameContractKey);
                contractText != stirMetadata.end()) {
                std::string problem;
                auto contract = stinkytofu::parseGirFrameContract(contractText->second, &problem);
                if (!contract) {
                    std::cerr << "Error: " << problem << "\n";
                    return 1;
                }
                func.setStructMetaData<stinkytofu::GirFrameContract>(
                    stinkytofu::kGirFrameContractKey, std::move(contract));
            }

            passManager.run(func);
            if (passManager.getPassContext().getAnalysisFailed()) analysisFailed = true;

            emitFunction(func);
        }
    }

    emitVerbatim(postResult);

    return analysisFailed ? 1 : 0;
}
