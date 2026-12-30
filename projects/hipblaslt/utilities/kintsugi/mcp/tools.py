# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The tools and prompts the Kintsugi server offers, with their JSON schemas and handlers."""

import contextlib
import copy
import importlib
import io
import math
import os
import re
import shutil
import stat
import tempfile
from collections import Counter
from pathlib import Path

from ..advisor import problem_words
from ..advisor.spec import MAX_BATCH

# The first text line of a finished zero-shot job's result, which is the verdict's status as
# server._verdict_line prints it.
VERDICT_LINES = "CHECKS PASSED, CHECKS FAILED: reasons or FAILED: reasons"

INSTRUCTIONS = f"""\
Kintsugi chooses hipBLASLt GEMM kernels and writes them as logic files. It works in three modes;
ask the person which one applies when the request does not say:

1. gpu: the person has a GPU and a hipBLASLt build. Kintsugi ranks kernels with a performance
   model, times every installed kernel for each size with hipblaslt-bench and writes an
   Equality logic YAML of the measured winners. Where origami-score and TensileLite's loader
   are available too, it measures the best-ranked changes to a kernel's run-time parameters
   (runtime edits).
2. analytical: CPU only. Kintsugi ranks kernels with a performance model (a backend, below) and
   writes an Equality logic YAML, checked with TensileLite's own loader where it can be
   imported. Nothing runs on a GPU.
3. library: CPU only. From a plain-English description of the GEMM (data types, transA/transB,
   bias, gradient, ...), Kintsugi chooses how many kernels an Origami library needs and writes
   the library as logic YAML. On a server that reads the logic tree the kernels are those of
   the shipped logic: every size of a coverage set must reach a target fraction of the best
   candidate kernel at that size (or of the roofline bound, with efficiency_reference
   roofline) within a time budget, and all data types means every input type the shipped
   logic has. On a server that reads no existing logic (below) the build is zero-shot: it
   takes no target, time budget or kernel cap, and all data types means every data type of
   TensileLite's typed-GEMM table that the architecture supports.

Servers that read no existing logic (started with --no-existing-logic): no tool reads a logic
file or a built library that already exists, and a file-read audit refuses and records any
attempt. A library build is then zero-shot: TensileLite's generator writes every kernel and
accepts only those that are legal for the architecture, and nothing runs on a GPU. Where the
architecture has a matrix instruction that Origami models for the data type, Origami's model
ranks the kernels as the hipBLASLt runtime selects them; otherwise the library holds vector
kernels in the runtime's fallback order, and the data type is listed as
not_ranked_by_origami. One base library is built per supported transA/transB of each selected
data type, plus the libraries of the variants and MX cases the request needs. No budget sets
a library's kernel count: the search adds kernels to bring the predicted throughput loss
against the best generated kernel within fixed limits, on sizes that were not used to choose
them. The library's selection check then reports whether the limits are met: a library can be
built and not pass it. kintsugi_find_logic, kintsugi_rank_kernels and kintsugi_optimize_gemm
need the logic tree and are refused.
required_settings (zero-shot builds; the server's --required-settings applies to every build):
kernel_parameters such as StreamK=3 are fixed on every kernel before TensileLite checks it and
Origami ranks it, and a data type whose generator refuses the value fails. epilogue features
('shipped' = all) are added to the chosen kernels where the architecture's shipped logic has
them for the data type and TensileLite accepts every chosen kernel with them; the rest are
reported as refused, never forced. A scaled variant (scale_ab) needs a library generated for
it. The epilogue features UseScaleAB and UseScaleCD attach scaling support to the library of
the unscaled data type where the architecture's shipped logic has it.
BiasDataTypeList needs UseBias. Example: kintsugi_build_library {{"description": "fp8 on
gfx1201", "required_settings": {{"kernel_parameters": {{"StreamK": 3}}, "epilogue":
["Activation", "UseBias", "BiasDataTypeList", "UseScaleAB"]}}}}.

Backends give a kernel's time at a size. roofline: a bound from the device's peak rates, built
in and always available. origami-analytical and formocast: Origami's analytical model and its
Formocast simulator; they need origami-score, which models gfx942, gfx950 and gfx1201. gpu: a
measurement; it needs the hipblaslt-bench the server was started with and a visible GPU.
'auto' picks origami-analytical when origami-score is installed and models the device, else
roofline. If the person rules out a GPU, never use mode 'gpu'.

Data types of a zero-shot build: the agent does not choose them.
kintsugi_problem_type_support lists every GEMM problem type TensileLite defines for the
architecture (data types of the inputs, the output and the accumulator, TF32 math; every
transA/transB) with a status for each: served (supported: a library can be built), gap (not
buildable: TensileLite has a kernel, Kintsugi cannot build the library), inconclusive
(undetermined), excluded (not supported, with the reason) or error (the check itself failed).
All types means every supported data type that matches the stated fields. A stated
problem-type feature (scaling, grouped GEMM, AmaxD, swizzle, MX or any ProblemType key) or a
named variant needs a library the build generates for it, and a stated value must equal the
value that library has. A support check alone builds none. A batch count needs a sampled
batch range that includes it. A description may hold name=value pairs, hipblaslt-bench options
and HIPBLASLT_ names: each is applied or gets a question.

Steps of a zero-shot build (servers that read no existing logic). Each step is done or
checked by the server; a step whose precondition fails is refused, never skipped:
1. kintsugi_build_library. A stated target, duration, efficiency reference, backend, CU count,
   hardware, size list or kernel cap gets a question. The server asks about any constraint it
   cannot enforce. The result records the constraints in effective_request and scope, and the
   freeze includes the effective_request. The build runs its build checks (every library is
   built and loads, each library's selection check, the problem-type coverage check within
   the job's scope, the file-read audits and the build record), computes the verdict and
   freezes the job as its last step: it records the SHA-256 of every file, after comparing
   each published file with what its worker wrote. The job state is failed when no logic
   file was written, when the job was not frozen, or when its freeze does not verify under
   the digest the build issued; any of these takes precedence. Otherwise it is succeeded when
   every library was built and every build check passed (verdict checks_passed), and
   checks_failed when a build check did not pass (the reasons name each).
   The result's first text line is {VERDICT_LINES}.
   Report that line verbatim, and report the build as done only when the job state is
   succeeded.
2. kintsugi_freeze_check: every hash of the freeze recomputed.
3. kintsugi_evaluation_sizes: the sizes the GPU evaluation times, fixed once drawn; the frozen
   libraries determine the random seed; caps that leave a library without a size are refused.
4. kintsugi_evaluation_plan: from the default methodology the server ships (the product
   team's hipblaslt-bench recipe; kintsugi_evaluation_methodology shows it, with the source
   and status of every setting). Change single settings with methodology_overrides, or pass
   a complete methodology; never invent a bench flag, and say which settings are inferred.
   The plan records the effective methodology, its source and what was overridden. A job
   whose checks did not all pass gets only a diagnostic plan, with its verdict reasons
   acknowledged verbatim. The plan holds timing cases, a capture of the kernels launched
   (SolutionUIDs) and the logic-file check, and no correctness test: a configuration
   TensileLite accepts is taken as valid. Give any acceptance criteria here: they cannot be
   added or changed later. Keep the plan_sha256 it returns: the results must carry it.
5. The GPU run happens outside this server, from the plan; every result row carries the
   freeze digest and the plan_sha256.
6. kintsugi_record_evaluation (with the plan_sha256): the results are checked against the
   plan, and a CPU replay of hipBLASLt's kernel selection checks which kernel each case
   launched. Each call is stored; the latest is the one evaluated.
7. kintsugi_acceptance_check: advisory; it derives every check again, and installs and
   changes nothing. Report a check that failed or is unavailable as not passed, never as
   passed.
kintsugi_problem_type_support with the job_id lists what the job built, what it did not and
what is not supported. The result of a build that ran to its end holds support_matrix: for
each data type (input->output/compute) and transA/transB, one state. With a library, and its
kernel count: passed (a passed selection check is recorded for it) or built (none is
recorded). Without a library that counts: failed, not_requested, not_supported,
not_buildable, undetermined or check_error. The MX cases are counted per transpose. Its text
lines say what each state means; show them to the person as they are.

Beside these steps, for a job of this session whose freeze verifies: kintsugi_strace_review
reviews the strace log of a traced server against the job and writes the external audit that
kintsugi_acceptance_check needs (without it that check is unavailable, which is not a pass);
kintsugi_job_identity gives the digest by which two jobs are the same build or not, or
compares two jobs. kintsugi_mx_support gives the status of every stage for the MX cases of
an architecture, or for one case.

Workflow: call kintsugi_capabilities first, then kintsugi_parse_request on the person's words.
If it returns questions, ask them; never invent an architecture, data type or mode. Long work runs
as a job: poll kintsugi_job until it finishes. Report analytical numbers as forecasts, measured
numbers as measurements, and always say which backend produced them.
"""

# What each mode and backend does, in one sentence. The capabilities reply states it with the
# name, so that a name is never reported alone.
MODES = {
    "gpu": "times the installed kernels on a GPU for each size given and keeps the fastest",
    "analytical": "CPU only: chooses a kernel for each size given with a performance model",
    "library": "CPU only: builds an Origami (Prediction) library that serves every size",
}
BACKENDS = {
    "roofline": "a bound on a kernel's time from the device's peak compute and memory rates",
    "origami-analytical": "Origami's analytical performance model, run by origami-score",
    "formocast": "Origami's Formocast simulator, run by origami-score",
    "gpu": "a measurement: hipblaslt-bench times the kernel on a GPU",
    "auto": "picks origami-analytical for an architecture origami-score models, else roofline",
}
ZERO_SHOT = (
    "zero-shot: TensileLite's generator writes the kernels, and Origami's model ranks them "
    "where it models them (vector kernels keep the runtime's fallback order); nothing runs on "
    "a GPU and no existing logic is read"
)

_NAME = {"type": "string", "minLength": 1, "maxLength": 32}
_SIZE = {"type": "integer", "minimum": 1, "maximum": (1 << 31) - 1}

REQUEST_PROPERTIES = {
    "description": {
        "type": "string",
        "maxLength": 4000,
        "description": "The GEMM in plain English, e.g. 'bf16 NN with bias on gfx950, fp32 "
        "accumulate, 80% target, 10 minutes, no GPU'. Zero-shot builds ask about conflicts "
        "with structured fields. Other modes prefer structured fields.",
    },
    "arch": {
        "type": "string",
        "pattern": "^gfx[0-9]{2,4}[a-z]?(-strict)?$",
        "description": "TensileLite architecture, e.g. gfx942 or gfx950",
    },
    "compute_units": {
        "type": "integer",
        "minimum": 1,
        "maximum": 65535,
        "description": "CU count of the device",
    },
    "a_type": dict(_NAME, description="A type: fp32, tf32, fp16, bf16, fp8, bf8, int8, ..."),
    "b_type": dict(_NAME, description="B type (default: the A type)"),
    "d_type": dict(
        _NAME,
        description="Output type (default: the A type; a zero-shot build without it takes "
        "every output type TensileLite's table has for the inputs)",
    ),
    "compute_type": dict(
        _NAME,
        description="Accumulator type (default: fp32; a zero-shot build without it takes "
        "every accumulator type TensileLite's table has for the inputs)",
    ),
    "transpose": {"type": "string", "enum": ["NN", "NT", "TN", "TT", "nn", "nt", "tn", "tt"]},
    "trans_a": {"type": "boolean"},
    "trans_b": {"type": "boolean"},
    "bias": {"type": "boolean"},
    "bias_source": {
        "type": "string",
        "enum": ["a", "b", "d"],
        "description": "Bias source for a GPU run (default: the problem type's)",
    },
    "gradient": {"type": "boolean"},
    "activation": {"type": "boolean"},
    "activation_type": {
        "type": "string",
        "enum": ["relu", "gelu", "swish", "clamp"],
        "description": "The activation a GPU run times",
    },
    "aux": {"type": "boolean", "description": "auxiliary output (UseE)"},
    "all_types": {
        "type": "boolean",
        "description": "Every matching data type (mode library). Leave the input types unset. "
        "A server that reads the logic tree: one library per input type the architecture's "
        "shipped logic has. Zero-shot: every data type of TensileLite's typed-GEMM table that "
        "the architecture supports",
    },
    "scale_ab": {"type": "boolean"},
    "scale_alpha_vector": {"type": "boolean"},
    "problems": {
        "type": "array",
        "maxItems": 256,
        "description": "Sizes as {m, n, k, batch} objects or 'MxNxK[xBATCH]' strings",
        "items": {
            "anyOf": [
                {"type": "string", "maxLength": 64, "pattern": "^[0-9]+([xX×][0-9]+){2,3}$"},
                {
                    "type": "object",
                    "properties": {
                        "m": _SIZE,
                        "n": _SIZE,
                        "k": _SIZE,
                        "batch": {"type": "integer", "minimum": 1, "maximum": MAX_BATCH},
                    },
                    "required": ["m", "n", "k"],
                    "additionalProperties": False,
                },
            ]
        },
    },
    "backend": {
        "type": "string",
        "enum": ["auto", "roofline", "origami-analytical", "formocast", "gpu"],
    },
    "hardware": {
        "type": "object",
        "description": "Override nominal device limits of the roofline model",
        "properties": {
            "compute_units": {"type": "integer", "minimum": 1, "maximum": 65535},
            "clock_ghz": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
            "hbm_gbps": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e7},
            "lds_bytes": {"type": "integer", "minimum": 1, "maximum": 1 << 30},
            "l2_bytes_per_clock_per_cu": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e6},
            "launch_us": {"type": "number", "minimum": 0, "maximum": 1e6},
            "peak_tflops": {
                "type": "object",
                "properties": {
                    name: {"type": "number", "exclusiveMinimum": 0, "maximum": 1e7}
                    for name in ("f64", "f32", "xf32", "f16", "f8", "i8", "f6", "f4")
                },
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    },
}


def _schema(extra=None, required=()):
    properties = dict(REQUEST_PROPERTIES)
    properties.update(extra or {})
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def _wait_text(default):
    return f"Seconds to wait for the result before returning a job to poll (default {default:g})"


WAIT = {
    "wait_seconds": {
        "type": "number",
        "minimum": 0,
        "maximum": 600,
        "description": _wait_text(50),
    },
    "output_dir": {
        "type": "string",
        "minLength": 1,
        "maxLength": 255,
        "description": "A new directory for the files, relative to the server's work directory "
        "(default: the job's own directory)",
    },
}
BUDGET = {"type": "number", "minimum": 1, "maximum": 7 * 24 * 3600}
_JOB_ID = {"type": "string", "minLength": 1, "maxLength": 128}
_METHODOLOGY = {
    "type": "object",
    "description": "A complete methodology document that replaces the default (and the "
    "server's own changes to it); not together with methodology_overrides",
}
_METHODOLOGY_OVERRIDES = {
    "type": "object",
    "description": "Entries to change in the default methodology, merged into it: "
    '{"settings": {"icache_flush": {"value": true}}}. Objects merge, null removes an entry, '
    "any other value replaces. A changed value takes the source and status given with it, "
    "else status override. Unknown steps, settings and fields are refused",
}
_BENCH_HELP = {
    "type": "string",
    "maxLength": 1 << 20,
    "description": "A capture of the --help of the bench that will run: every option a "
    "planned command emits must appear in it, and take a value only where it says so",
}


def _required_settings_schema():
    from ..advisor.zeroshot.always_on import IN_PROCESS, PATTERNS

    return {
        "type": "object",
        "description": "What every library of a zero-shot build must have. kernel_parameters: "
        "TensileLite solution parameters fixed to one value on every kernel before it is "
        "generated and ranked (StreamK). epilogue: epilogue features added to the chosen "
        "kernels, or 'shipped' for every feature the architecture's shipped logic has",
        "properties": {
            "kernel_parameters": {
                "type": "object",
                "properties": {
                    name: {"type": "integer", "enum": list(values)}
                    for name, values in IN_PROCESS.items()
                },
                "additionalProperties": False,
            },
            "epilogue": {
                "anyOf": [
                    {"type": "string", "enum": ["shipped"]},
                    {
                        "type": "array",
                        "maxItems": len(PATTERNS),
                        "items": {"type": "string", "enum": list(PATTERNS)},
                    },
                ]
            },
        },
        "additionalProperties": False,
    }


# Fields only a zero-shot build can select by. The tools that read shipped logic do not take
# them.
ZERO_SHOT_PROPERTIES = {
    **{name: {"type": "boolean"} for name in (*problem_words.PROBLEM_FLAGS, "mx")},
    **{name: _NAME if "scale_type" in name else _SIZE for name in problem_words.MX_PARAMS},
    "batch": {"type": "integer", "minimum": 1, "maximum": MAX_BATCH},
    "variants": {
        "description": "Problem-type variants a zero-shot build adds to the plain libraries of "
        "its data types. Use 'all' or a list of names such as 'amax' and 'UseScaleAB=Scalar'.",
        "anyOf": [
            {"type": "string", "enum": ["all"]},
            {"type": "array", "items": {"type": "string", "minLength": 1}},
        ],
    },
}
LIBRARY_PROPERTIES = {
    "target_efficiency": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
    "time_budget_s": BUDGET,
    "max_kernels": {"type": "integer", "minimum": 1, "maximum": 10000},
    "efficiency_reference": {
        "type": "string",
        "enum": ["best_kernel", "roofline"],
        "description": "What the target efficiency is measured against: the best candidate "
        "kernel at the size (best_kernel, the default) or the size's roofline bound (roofline)",
    },
    "required_settings": _required_settings_schema(),
    **ZERO_SHOT_PROPERTIES,
}
NO_SELECTOR = "A server that reads the shipped logic cannot select by "


TOOLS = [
    {
        "name": "kintsugi_capabilities",
        "title": "What Kintsugi can do here",
        "description": "Report what this server can do on this machine: each mode and backend "
        "with one sentence on what it does, whether it is available and what it needs; the logic "
        "tree and its architectures, TensileLite's loader, origami-score, hipblaslt-bench and "
        "GPU device nodes. Call it first. On a server that reads no existing logic, Origami's "
        "ranking module is called on arch, or on every architecture Origami models, and the "
        "device profile it ranks with is reported.",
        "inputSchema": {
            "type": "object",
            "properties": {"arch": REQUEST_PROPERTIES["arch"]},
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_parse_request",
        "title": "Read a GEMM request",
        "description": "Turn the person's words into a structured request: problem type, sizes, "
        "mode, backend, target and budget. Returns what it assumed and the questions to ask before "
        "acting.",
        "inputSchema": _schema(
            {
                "mode": {"type": "string", "enum": ["gpu", "analytical", "library"]},
                **LIBRARY_PROPERTIES,
            },
            required=["description"],
        ),
    },
    {
        "name": "kintsugi_find_logic",
        "title": "Find logic files for a problem type",
        "description": "List the shipped logic files of an architecture that serve the requested "
        "problem type, exact matches first, with the features they add and the fields that differ.",
        "inputSchema": _schema({"limit": {"type": "integer", "minimum": 1, "maximum": 100}}),
    },
    {
        "name": "kintsugi_rank_kernels",
        "title": "Rank kernels for sizes (CPU)",
        "description": "Rank the generator-checked kernels of the problem type for each size with an "
        "analytical backend. Writes no logic file and needs no GPU.",
        "inputSchema": _schema({"top": {"type": "integer", "minimum": 1, "maximum": 50}}),
    },
    {
        "name": "kintsugi_optimize_gemm",
        "title": "Find the best kernel for GEMM sizes",
        "description": "Mode 'gpu': time installed kernels on a GPU and write a logic YAML of "
        "the measured winners; where origami-score and TensileLite's loader are available and "
        "edits is not 0, also measure the best-ranked changes to a kernel's run-time parameters "
        "(runtime edits). Mode 'analytical': choose kernels on the CPU and write a logic YAML, "
        "checked by TensileLite's loader where it can be imported.",
        "inputSchema": _schema(
            {
                "mode": {"type": "string", "enum": ["gpu", "analytical"]},
                "devices": {
                    "type": "string",
                    "pattern": "^[0-9]{1,3}$",
                    "description": "One visible GPU index, e.g. '0' (gpu mode)",
                },
                "edits": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 10,
                    "description": "Runtime edits to measure for each size that is a row of a "
                    "shipped Equality logic file (gpu mode, default 3)",
                },
                "workspace_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 2**64 - 1,  # the bench's size_t, as a recorded workspace is read
                    "description": "Workspace of every bench launch in bytes (gpu mode; "
                    "default: workspace_bytes of the evaluation methodology)",
                },
                "time_budget_s": BUDGET,
                **WAIT,
            }
        ),
    },
    {
        "name": "kintsugi_build_library",
        "title": "Build an Origami library (CPU)",
        "description": "Choose how many and which kernels an Origami (Prediction) library needs "
        "so every coverage size reaches the target efficiency, within the time budget, and write "
        "it as logic YAML, checked by TensileLite's loader where it can be imported. No GPU. On "
        "a server that reads no existing logic the build is zero-shot: TensileLite's generator "
        "writes the kernels, and Origami's model ranks them where it models them, with no "
        "target, time budget or kernel cap; the build checks are made and the job's files "
        "frozen.",
        "inputSchema": _schema({**LIBRARY_PROPERTIES, **WAIT}),
    },
    {
        "name": "kintsugi_problem_type_support",
        "title": "Problem types an architecture supports (CPU)",
        "description": "List every GEMM problem type TensileLite defines for the architecture "
        "(its typed-GEMM table, in every transA/transB) and check each with TensileLite's "
        "generator and the assembler. Status of each: served (supported: a library can be "
        "built), gap (not buildable: TensileLite writes a kernel that assembles, but Kintsugi "
        "cannot build the library), inconclusive (undetermined: no kernel assembled and nothing "
        "explains why), excluded (not supported, with the reason) or error (the check itself "
        "failed). With job_id, the problem-type coverage check of that zero-shot job: every "
        "supported data type and transA/transB in its scope needs a built library. 'passes' is "
        "false on any gap, inconclusive status, check error or missing library. With variants, "
        "the problem-type variants (scaling, AmaxD, grouped GEMM, ...) are checked too. A job "
        "always checks the variants in its scope. Give arch, job_id or both. Reads no logic "
        "file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "arch": REQUEST_PROPERTIES["arch"],
                "job_id": _JOB_ID,
                "variants": {
                    "type": "boolean",
                    "description": "Check the problem-type variants too (slow)",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_mx_support",
        "title": "MX cases of an architecture, stage by stage (CPU)",
        "description": "The report of python -m kintsugi.advisor.zeroshot.mx (schema "
        "kintsugi.mx-coverage/2): every MX block-scaling and 4-/6-bit case of the architecture "
        "that the hipBLASLt API accepts, with one verdict per stage from the API to "
        "publication (the launch stage needs a GPU and is never run), counted as served "
        "(supported), gap (not buildable), inconclusive (undetermined), error (check error) or "
        "excluded (not supported); the failing cases one by one, the exclusions grouped "
        "by reason, and the catalog's axes with their sources. With types, the cases of those "
        "data types only. With case, the full verdict of that one case, every attempt "
        "included, and nothing else. kintsugi_problem_type_support holds the same section for "
        "the whole architecture and checks a job's MX libraries with it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "arch": REQUEST_PROPERTIES["arch"],
                "types": {
                    "type": "array",
                    "maxItems": 256,
                    "items": {"type": "string", "minLength": 1, "maxLength": 64},
                    "description": "Data type labels as kintsugi_problem_type_support lists "
                    "them, such as f8->bf16/f32 (default, also for an empty list: every type "
                    "with an MX case)",
                },
                "case": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "A case id as the report lists it: 'TYPE LAYOUT "
                    "SCALE_A+SCALE_B STORAGE_A/STORAGE_B'",
                },
            },
            "required": ["arch"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_freeze_check",
        "title": "Verify a zero-shot job's freeze",
        "description": "Recompute the SHA-256 of every file that the freeze of a finished "
        "zero-shot job lists (the freeze is the manifest of hashes the build writes as its last "
        "step, for every job that wrote a file): 'verified', 'not frozen', or 'mismatch' with "
        "the first file that differs. A directory that holds a freeze other than the one the "
        "build issued is a 'mismatch' too, with that said in place of a file. File permissions "
        "are reported, not relied on.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": _JOB_ID},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_job_identity",
        "title": "Whether two frozen jobs are the same build",
        "description": "What python -m kintsugi.advisor.zeroshot.identity answers, for finished "
        "zero-shot jobs of this session whose freeze verifies. One job: the digest of its "
        "canonical view (the job record, every library record, the scope, the variant rows of "
        "the problem-type coverage check, the freeze record and every published logic file, "
        "each SolutionUID replaced by "
        "its order of first appearance and only the run-dependent entries normalized). Two "
        "jobs are the same build exactly when their digests are equal, whatever their worker, "
        "helper, CPU and host counts were: keep it to compare with a build of another "
        "session. With "
        "other_job_id: whether the two jobs are identical, both digests and verdicts, the "
        "places that differ, and the two sessions' guard policies, which are compared apart "
        "and are no part of the result. Either answer lists the libraries whose minimum-cover "
        "solve stopped on its time limit. It attests neither job and writes nothing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": _JOB_ID,
                "other_job_id": dict(_JOB_ID, description="The job to compare it with"),
                "limit": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 10000,
                    "description": "The most differences a comparison lists (default 50, the "
                    "identity command's)",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_strace_review",
        "title": "Review the server's strace log against a frozen job",
        "description": "What python -m kintsugi.advisor.zeroshot.attest does, for a frozen "
        "zero-shot job of this session: review an strace -f log of the server against the "
        "deny roots the job recorded and write evaluation/external-audit.json (schema "
        "kintsugi.external-audit/2) with a gzip copy of the reviewed trace beside it. "
        "kintsugi_acceptance_check needs that record for its external audit check and reviews "
        "the kept trace again. status is clean, violations (a denied path was opened or executed) "
        "or inconclusive (a line that cannot be read or a path that cannot be resolved), "
        "which never counts as clean. Refused: a job whose session did not run under a "
        "tracer, and a trace that does not show this job's server, its job record and every "
        "worker writing its record and exiting. The log of a server that is still running "
        "is reviewed as far as it is written; a later review, also by the command line once "
        "the server has exited, replaces the record.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": _JOB_ID,
                "trace": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 4096,
                    "description": "The strace -o file, as written or gzip (.gz), inside the "
                    "work directory or an --evaluation-root",
                },
            },
            "required": ["job_id", "trace"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_evaluation_sizes",
        "title": "Sizes for the GPU evaluation of a frozen job",
        "description": "Draw the sizes the GPU evaluation of a finished zero-shot job will time, "
        "only after its freeze is verified. The architecture and the library list determine the "
        "random seed; identical inputs and draw settings reproduce the sizes. Per frozen library "
        "(data type and transA/transB): fresh sizes, drawn log-uniformly and at the boundaries "
        "of M, N, K and batch inside the caps, none of them a size the build scored; and, kept "
        "apart as diagnostics, the failing sizes the build's last round left. Caps that leave a "
        "library without a fresh size are refused. Written once to evaluation/challenge/; a "
        "later call computes the sizes again and returns them or refuses.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": _JOB_ID,
                "draws": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4096,
                    "description": "The number of log-uniform sizes asked for, for each "
                    "frozen library, inside the caps (default 64). Of the sizes drawn, one "
                    "drawn before, one the build gave its scorer and a known failing size are "
                    "not kept as fresh sizes",
                },
                "per_stratum": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 64,
                    "description": "The number of further sizes asked for, for each frozen "
                    "library, in each sampling class: tiny M, tiny N, prime sizes, unaligned "
                    "sizes, long K, short K, skinny M, skinny N, large squares, sizes large on "
                    "each combination of M, N, K and batch, batch counts near the compute-unit "
                    "count, and K = 0 where the library takes it (default 4; 0 asks for none). "
                    "A class with no size inside the caps and the library's range gives none",
                },
                "max_mnk": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1 << 50,
                    "description": "Cap on batch * M * N * K",
                },
                "max_elements": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1 << 40,
                    "description": "Cap on batch * (M*K + K*N + M*N), the element count of A, B "
                    "and D; recorded in the manifest",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_evaluation_methodology",
        "title": "Show the GPU evaluation methodology a plan would use",
        "description": "The effective evaluation methodology (schema "
        "kintsugi.eval-methodology/2) and where it comes from, without planning anything: the "
        "default this server ships (the product team's hipblaslt-bench recipe: trig_float "
        "initialization, rotating buffers, warm-up, timed iterations, aggregation), with the "
        "server's own changes and the ones given here. Every step and setting names a source and "
        "a status; the reply lists the statuses. Use it to read the default and to check "
        "overrides before kintsugi_evaluation_plan publishes a plan, which is never replaced. "
        "Unknown steps, settings and fields and invalid values are refused.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "methodology": _METHODOLOGY,
                "methodology_overrides": _METHODOLOGY_OVERRIDES,
                "bench_help": _BENCH_HELP,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_evaluation_plan",
        "title": "Plan the GPU evaluation of a frozen job",
        "description": "Publish evaluation/plan.json for a frozen zero-shot job from a "
        "methodology (schema kintsugi.eval-methodology/2): every bench command comes from its "
        "templates, and every step and setting names a source and a status. Without one, the "
        "plan uses the default the server ships (kintsugi_evaluation_methodology shows it); "
        "methodology_overrides changes single entries of it, and methodology replaces it. The "
        "plan records the effective methodology, its source and every overridden value. Each "
        "template must bind what its step is about (for timing the case, the library and every "
        "setting). Plans two timing entries for every evaluation size of every built library: "
        "one with the zero-shot library and one with the baseline, the shipped hipBLASLt "
        "library. The two differ only in the library directory (setting library_dirs). Every "
        "rendered command is checked before the plan is published. Also plans a capture of the "
        "kernels launched (SolutionUIDs) and the logic-file check: a check of the frozen logic "
        "files, and what each side's run records of the library it loads. Also plans the timing "
        "of each frozen library under the run-time conditions it admits (beta, bias types, "
        "activations, padded leading dimensions and strides, batch layout, alpha source, C and D "
        "together or apart) from the methodology's conditions entries. The request each rendered "
        "command states is derived from it: a condition the methodology does not state, or a "
        "plain case that is not the client's default request, makes the plan diagnostic "
        "(diagnostic_reasons). The default states the conditions whose bench arguments are "
        "documented. It keeps the host alpha (1) and the paddings (0) at the product dashboard's "
        "values and the workspace at the bench's default. A library's plain cases of "
        "hipblaslt-bench time those values, so each such condition it admits is excluded with "
        "that reason (the batch strides say so only with a batched plain case; a plain case that "
        "does not issue the default request leaves them named), and methodology_overrides "
        "(conditions.<name>.parameters) gives another value to time. A bias that follows A or B "
        "is named: its recipe is not modelled. A condition states only its own options, after "
        "the timing command. Records what the size model assumes of a request. It plans no "
        "correctness test: a configuration TensileLite accepts is taken as valid. Needs "
        "kintsugi_evaluation_sizes first. A job whose checks did not all pass gets only a "
        "diagnostic plan, with acknowledge equal to its verdict reasons. Nothing runs on a GPU; "
        "the plan is never replaced. Returns plan_sha256, the hash of the plan, which "
        "kintsugi_record_evaluation and every result row must carry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": _JOB_ID,
                "methodology": _METHODOLOGY,
                "methodology_overrides": _METHODOLOGY_OVERRIDES,
                "bench_help": _BENCH_HELP,
                "dataset": {
                    "type": "string",
                    "maxLength": 4096,
                    "description": "An external evaluation dataset inside the work directory or "
                    "an --evaluation-root, registered after the freeze with its sha256 and "
                    "whether every file-read audit of the build shows the file was refused. "
                    "None of its cases is planned; its rows are read once to count those outside "
                    "the planned cases and outside the sizes each library was built for. A file "
                    "this server is denied is registered with the evaluation CLI instead",
                },
                "acknowledge": {"type": "array", "items": {"type": "string"}, "maxItems": 1000},
                "acceptance_criteria": {
                    "type": "object",
                    "description": "Acceptance criteria, fixed with the plan before any "
                    "measurement (schema kintsugi.acceptance-criteria/1): criteria with "
                    "min_speedup, min_geomean_speedup or max_slower_fraction over the fresh "
                    "evaluation sizes",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_record_evaluation",
        "title": "Record the results of a GPU evaluation",
        "description": "Store the bench results of a planned evaluation and check every stored "
        "set of results against the plan and the freeze; writes evaluation/results.json (nothing "
        "of a build ever reads it). One result per planned step, no unplanned ones; the executed "
        "options equal the plan's; every timing row of the zero-shot library names a launched "
        "SolutionUID of that library and every baseline row a SolutionUID that is no frozen "
        "kernel; a positive time on both sides; the logic-file check; and a CPU replay of "
        "hipBLASLt's kernel selection over every planned case, under the request its command "
        "states: each case must have launched the kernel the replay selects. The baseline's "
        "kernel selection has no replay yet, so that check is reported as unavailable for the "
        "baseline and the results as incomplete for that reason. Anything missing is a named "
        "reason. The latest set of results is the one evaluated; earlier ones stay stored and "
        "listed. Rows must carry freeze_digest and plan_sha256.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": _JOB_ID,
                "results_dir": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 4096,
                    "description": "A directory of *.json result files inside the work "
                    "directory or an --evaluation-root",
                },
                "plan_sha256": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{64}$",
                    "description": "The plan's hash, as kintsugi_evaluation_plan returned it",
                },
            },
            "required": ["job_id", "results_dir", "plan_sha256"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_acceptance_check",
        "title": "Advisory acceptance check",
        "description": "Whether a frozen zero-shot job passes its acceptance check after the GPU "
        "evaluation: freeze, verdict, problem-type coverage, external audit, plan (not "
        "diagnostic, acceptance criteria given with it, unchanged since it was issued, every "
        "planned run-time condition timed), validated bench flags, results, the kernel each case "
        "launched on both sides, each acceptance criterion on the measurements, the device "
        "profile and whether any registered dataset was withheld from the build; each is pass, "
        "fail or unavailable (unavailable is not a pass). Every check is derived again from the "
        "freeze, the plan and the stored results. Changes nothing and installs nothing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": _JOB_ID,
                "plan_sha256": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{64}$",
                    "description": "The plan's hash, if held: another plan fails the check",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "kintsugi_job",
        "title": "Poll a job",
        "description": "Status, progress and, once finished, the result of a job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "minLength": 1, "maxLength": 128},
                "wait_seconds": dict(
                    WAIT["wait_seconds"],
                    description="Seconds to wait for the job to finish before returning its status (default 0)",
                ),
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
]
TOOL_SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in TOOLS}


def listed_tools(default_wait):
    """``TOOLS`` for ``tools/list``, where the job-starting tools state the server's wait."""
    tools = copy.deepcopy(TOOLS)
    for tool in tools:
        wait = tool["inputSchema"]["properties"].get("wait_seconds")
        if wait is not None and tool["name"] != "kintsugi_job":
            wait["description"] = _wait_text(default_wait)
    return tools


class InvalidArguments(ValueError):
    """Arguments that break the advertised schema, which is a protocol error, not a tool error."""


_TYPES = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "boolean": lambda value: type(value) is bool,
    "integer": lambda value: type(value) is int,
    "number": lambda value: type(value) in (int, float) and math.isfinite(value),
}


def check(schema, value, where="arguments"):
    """Validate ``value`` against the subset of JSON Schema the tool schemas use."""
    kind = schema.get("type")
    if kind is not None and not _TYPES[kind](value):
        raise InvalidArguments(f"{where} must be of type {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise InvalidArguments(f"{where} must be one of {', '.join(map(str, schema['enum']))}")
    if "anyOf" in schema:
        errors = []
        for option in schema["anyOf"]:
            try:
                check(option, value, where)
                break
            except InvalidArguments as error:
                errors.append(str(error))
        else:
            raise InvalidArguments(f"{where} matches no allowed form: {'; '.join(errors)}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 1 << 20):
            raise InvalidArguments(f"{where} has an invalid length")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise InvalidArguments(f"{where} does not match {schema['pattern']}")
    if _TYPES["number"](value) and type(value) is not bool:
        if "minimum" in schema and value < schema["minimum"]:
            raise InvalidArguments(f"{where} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise InvalidArguments(f"{where} must be at most {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise InvalidArguments(f"{where} must be above {schema['exclusiveMinimum']}")
    if isinstance(value, list):
        if len(value) > schema.get("maxItems", 1 << 20):
            raise InvalidArguments(f"{where} has more than {schema['maxItems']} items")
        for index, item in enumerate(value):
            check(schema.get("items", {}), item, f"{where}[{index}]")
    if isinstance(value, dict) and kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                raise InvalidArguments(f"{where}.{name} is required")
        for name, item in value.items():
            if name in properties:
                check(properties[name], item, f"{where}.{name}")
            elif schema.get("additionalProperties") is False:
                raise InvalidArguments(f"{where}.{name} is not a known field")


PROMPTS = [
    {
        "name": "optimize-gemm",
        "title": "Optimize a GEMM",
        "description": "Find the most optimized kernel for GEMM sizes, asking which mode applies.",
        "arguments": [
            {
                "name": "request",
                "description": "The GEMM and sizes in plain English",
                "required": True,
            }
        ],
    },
    {
        "name": "build-library",
        "title": "Build an Origami library",
        "description": "Build a complete Origami library for a GEMM type without a GPU.",
        "arguments": [
            {"name": "request", "description": "The GEMM type in plain English", "required": True},
        ],
    },
]


def prompt(name, arguments, *, library_free=False):
    """Return the prompt's description and messages.

    ``library_free``: the server reads no existing logic; a library build there is zero-shot,
    with no target or budget to report on. Raises KeyError for an unknown prompt and
    InvalidArguments for bad arguments.
    """
    template = next((item for item in PROMPTS if item["name"] == name), None)
    if template is None:
        raise KeyError(name)
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise InvalidArguments("prompt arguments must be an object")
    known = {item["name"] for item in template["arguments"]}
    unknown = set(arguments) - known
    if unknown:
        raise InvalidArguments(f"unknown prompt arguments {sorted(unknown)}")
    for item in template["arguments"]:
        value = arguments.get(item["name"])
        if item.get("required") and (not isinstance(value, str) or not value.strip()):
            raise InvalidArguments(f"prompt argument {item['name']!r} is required text")
        if value is not None and (not isinstance(value, str) or len(value) > 4000):
            raise InvalidArguments(f"prompt argument {item['name']!r} must be text")
    request = arguments["request"]
    if name == "optimize-gemm":
        text = (
            f"I want the most optimized kernel for this GEMM: {request}\n\n"
            "Use the Kintsugi tools. Call kintsugi_capabilities and kintsugi_parse_request. If the "
            "mode is not settled, ask me whether to measure on a GPU (gpu), or work on the CPU "
            "only (analytical), and which backend to use. Then call kintsugi_optimize_gemm, poll "
            "the job, and report the chosen kernel per size, the evidence behind it and the files "
            "written."
        )
    elif library_free:
        text = (
            f"Build me a complete Origami library for this GEMM without using any GPU: {request}\n\n"
            "Use the Kintsugi tools. This server reads no existing logic: the build is "
            "zero-shot (TensileLite's generator writes the kernels, and Origami's model ranks "
            "them where it models them) and takes no target, time budget or kernel cap. Call "
            "kintsugi_parse_request; ask me every question it lists, and do not drop a "
            "constraint it asks about. Then call kintsugi_build_library, poll the job, and "
            f"report the first line of its result ({VERDICT_LINES}) verbatim, the kernel count "
            "and the selection check of each library, the problem-type coverage check, the "
            "freeze and where the logic YAML files are. Report the build as done only when "
            "the job state is succeeded."
        )
    else:
        text = (
            f"Build me a complete Origami library for this GEMM without using any GPU: {request}\n\n"
            "Use the Kintsugi tools. Call kintsugi_parse_request; ask me for anything it lists as "
            "a question. Then call kintsugi_build_library, poll the job, and report how many "
            "kernels it chose and why, the coverage at the target, whether the budget sufficed "
            "and where the logic YAML is."
        )
    return {
        "description": template["description"],
        "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
    }


class Handlers:
    """Tool implementations. ``server`` supplies the work directory, the jobs and the defaults.

    The logic tree and the hipblaslt-bench executable are the operator's (server options and
    environment); a tool call cannot name either.
    """

    def __init__(self, server):
        self.server = server

    def call(self, name, arguments, listener=None):
        """Check the arguments against the tool's schema and run it.

        Raises KeyError for an unknown tool and InvalidArguments for arguments the schema
        refuses.
        """
        handler = getattr(self, name.removeprefix("kintsugi_"), None)
        if handler is None or not name.startswith("kintsugi_") or name not in TOOL_SCHEMAS:
            raise KeyError(name)
        arguments = arguments or {}
        check(TOOL_SCHEMAS[name], arguments)
        return handler(arguments, listener)

    # --- helpers ---------------------------------------------------------------------------

    def _request(self, arguments, **forced):
        """Build the advisor request from the arguments; non-None ``forced`` values win."""
        from ..advisor.spec import from_arguments

        fields = {
            key: arguments.get(key)
            for key in REQUEST_PROPERTIES
            if key != "hardware" and arguments.get(key) is not None
        }
        for key in ("mode", *LIBRARY_PROPERTIES):
            if key not in ("required_settings", "variants") and arguments.get(key) is not None:
                fields[key] = arguments[key]
        fields.update({key: value for key, value in forced.items() if value is not None})
        given = sorted(name for name in ZERO_SHOT_PROPERTIES if name in arguments)
        if given and not self._library_free():
            raise InvalidArguments(
                f"{', '.join(given)} applies to a zero-shot build: start the server with "
                "--no-existing-logic"
            )
        request = from_arguments(
            fields,
            zero_shot=self._library_free(),
            properties={"mode", *REQUEST_PROPERTIES, *LIBRARY_PROPERTIES, *WAIT},
        )
        if "variants" in arguments and request.mode != "library":
            raise InvalidArguments(
                "variants needs a library request on a server that reads no existing logic"
            )
        if request.problem_fields and not self._library_free():
            request.questions.append(
                f"{NO_SELECTOR}{', '.join(request.problem_fields)}. Omit these fields?"
            )
        return request

    def _root(self):
        return self.server.logic_root

    def _library_free(self):
        return bool(getattr(self.server, "library_free", False))

    def _refuse_library_free(self, tool):
        if self._library_free():
            raise InvalidArguments(
                f"{tool} reads the logic tree, and this server reads no existing logic "
                "(--no-existing-logic): use kintsugi_build_library, which builds libraries "
                "zero-shot from kernels that TensileLite's generator writes"
            )

    def _zero_shot_types(self, selection):
        """The verdicts for the fields the caller supplied."""
        return selection.resolve()

    def _zero_shot_plan(self, request, arguments):
        """The selection of a zero-shot request, and the types it serves once it is complete."""
        from ..advisor.zeroshot import coverage
        from .constraints import Selection

        settings = self._required_settings(arguments)
        stated = {name: value for name, value in arguments.items() if name not in WAIT}
        stated.update(request.constraints())
        if settings or "required_settings" in arguments:
            stated["required_settings"] = settings.as_dict()
        try:
            selection = Selection(request, stated, settings)
        except ValueError as error:
            raise InvalidArguments(f"Invalid variants. {error}") from None
        served, not_served = [], []
        if not (request.questions or selection.questions):
            try:
                served, not_served = self._zero_shot_types(selection)
            except coverage.CoverageError as error:
                selection.questions.append(
                    f"Kintsugi cannot list the data types of {request.arch}: {error}"
                )
            if not served and not selection.questions:
                names = ", ".join(f"{k}={v}" for k, v in selection.filters.items()) or "all_types"
                why = ". ".join(
                    v["reason"] if v["type"] == "request" else f"{v['type']} ({v['reason']})"
                    for v in not_served
                )
                selection.questions.append(
                    f"Kintsugi cannot satisfy {names} on {request.arch}. "
                    f"{why[:1].upper()}{why[1:]}. Change the request?"
                )
        return selection, served, not_served

    def _required_settings(self, arguments):
        """The server's required settings merged with the call's; InvalidArguments if they
        conflict."""
        from ..advisor.zeroshot import always_on

        try:
            return always_on.merge(
                getattr(self.server, "always_on", None),
                arguments.get("required_settings"),
            )
        except always_on.AlwaysOnError as error:
            raise InvalidArguments(str(error)) from None

    def _zero_shot_notes(self, result, settings=None, variants=None):
        """Replace the notes that describe candidate kernels, a target or a budget, which
        zero-shot has not.

        ``settings``: the required settings the build carries (default: the server's).
        ``variants``: the problem-type variants the build adds, if any."""
        # The defaulted output and compute types are dropped too. An omitted one means every
        # row of the table.
        drop = (
            "data types:",
            "time budget:",
            "efficiency reference:",
            "performance goal:",
            "output type ",
            "compute type ",
        )
        notes = [
            note
            for note in result.get("assumptions", [])
            if not note.startswith(drop) and "shipped variant" not in note
        ]
        notes += [
            "source: zero-shot (this server reads no existing logic): TensileLite's generator "
            "writes the kernels from the architecture's instruction set; no shipped or earlier "
            "library is read",
            "data types: every entry of TensileLite's typed-GEMM table (A, B, output and compute "
            "types, TF32 math), checked on the architecture, not taken from shipped logic and "
            "not chosen by hand; kintsugi_problem_type_support lists each with its status, and "
            "the job's problem-type coverage check needs a built library for every supported one "
            "in the job's scope",
            "kernel count: no kernel cap and no time budget; the search adds kernels to bring "
            "the predicted throughput loss against the best generated kernel within fixed "
            "limits, and each library's selection check reports whether they are met",
            "libraries: one base library per supported transA/transB of each selected data type",
            *(
                [
                    "variants: the selected problem-type variants are built beside the base "
                    "libraries of their data types"
                ]
                if variants
                else []
            ),
            self._epilogue_note(settings),
            "performance goal: for sizes that are not known in advance, the selection aims at "
            "the lowest predicted throughput loss, at the worst size and at the 95th percentile, "
            "over log-spaced sizes, boundary sizes and the sizes a worst-case search finds; "
            "each library's selection check says whether the fixed limits were met. The "
            "throughput loss is a model forecast. Only a GPU measurement can show how close the "
            "library comes to peak.",
        ]
        result["assumptions"] = notes

    def _epilogue_note(self, settings=None):
        if settings is None:
            settings = getattr(self.server, "always_on", None)
        required = settings.as_dict() if settings else {}
        parameters, epilogue = required.get("kernel_parameters"), required.get("epilogue")
        if not epilogue:
            return (
                "epilogue: bias, activation and alpha-vector scaling as runtime switches of every "
                "kernel (dropped for a type whose generator refuses them); no gradient, aux "
                "output or A/B scaling unless a variant of the build adds one"
                + (f"; required_settings kernel_parameters {parameters}" if settings else "")
            )
        return (
            f"epilogue: the build's required_settings epilogue {list(epilogue)} is attached "
            "after the kernels are chosen where shipped logic of the architecture carries it "
            "(refused features are listed per library); required_settings kernel_parameters "
            f"{parameters or 'none'}"
        )

    def _output(self, arguments):
        """The output directory, a new one inside the work directory, checked before the job starts.

        Returns None for the job's own directory. Raises InvalidArguments for an absolute path,
        a path that leaves the work directory (``..`` or a symbolic link), a non-empty existing
        directory, or a directory inside the logic tree.
        """
        name = arguments.get("output_dir")
        if not name:
            return None
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] == ("~",):
            raise InvalidArguments("output_dir must be a relative path inside the work directory")
        work = self.server.work_dir.resolve()
        target = (work / relative).resolve()
        if target == work or not target.is_relative_to(work):
            raise InvalidArguments("output_dir must name a directory inside the work directory")
        with contextlib.suppress(ValueError):
            from ..advisor import corpus

            if self._library_free():
                raise ValueError  # the logic tree is not looked at, not even to stat it
            if target.is_relative_to(corpus.logic_root(self._root())):
                raise InvalidArguments("output_dir must not be inside the logic tree")
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise InvalidArguments(f"output_dir {name!r} already holds files; name a new one")
        return target

    def _job(self, kind, arguments, function, listener):
        """Start a job, wait up to ``wait_seconds`` for it and return its description. A job
        registered after the server's ``stopping`` is set never invokes ``function``."""
        from ..advisor.jobs import Cancelled

        wait = arguments.get("wait_seconds", self.server.default_wait)
        stopping = getattr(self.server, "stopping", None)

        def admitted(job):
            # Read in the job's own thread, once the job is registered. The server sets
            # ``stopping`` before it cancels the jobs that are registered, so a job is among
            # those, or it is registered after the event is set and sees it here. A job that
            # read the event before it was set goes on, and is one of those cancelled.
            if stopping is not None and stopping.is_set():
                job.cancelled.set()
                raise Cancelled(
                    "the server has reached the end of its input: the job was not started"
                )
            return function(job)

        job = self.server.jobs.start(kind, admitted, wait=wait, listener=listener)
        if listener is not None:
            job.detach(listener)  # progress belongs to this request, which ends here
        return job.describe()

    # --- tools -----------------------------------------------------------------------------

    def capabilities(self, arguments, listener=None):
        from ..advisor import corpus, gpu, models

        # Whether the server reads no existing logic comes first, since it decides which modes run.
        result = {"no_existing_logic": self._library_free(), "modes": {}, "backends": {}}
        root = self._root()
        files = 0
        if self._library_free():
            result["logic_tree"] = {
                "no_existing_logic": True,
                "detail": "this server reads no logic tree or built library "
                "(--no-existing-logic)",
            }
        try:
            if self._library_free():
                raise LookupError
            entries = corpus.scan(root)
            files = len(entries)
            result["logic_tree"] = {
                "root": str(corpus.logic_root(root)),
                "files": files,
                "unreadable_files": len(corpus.scan_failures(root)),
                "architectures": dict(sorted(Counter(entry.arch for entry in entries).items())),
            }
        except ValueError as error:
            result["logic_tree"] = {"error": str(error)}
        except LookupError:
            pass
        generator = _importable("tensilelite.Kintsugi.logic_loader")
        scorer = os.environ.get("KINTSUGI_SCORER", "origami-score")
        has_scorer = bool(shutil.which(scorer))
        bench = gpu.bench_executable(self.server.bench)
        nodes = gpu.visible_gpus()
        result["tensilelite_loader"] = generator
        origami = {
            "available": has_scorer,
            "executable": scorer,
            "archs": models.origami_modeled(scorer),
        }
        sweep = bool(bench) and nodes["likely_available"]
        edits_ready = sweep and has_scorer and generator["available"]
        modelled = not arguments.get("arch") or arguments["arch"] in origami["archs"]
        result["backends"] = {
            "roofline": {
                "available": True,
                "does": BACKENDS["roofline"],
                "kind": "analytical",
                "archs": sorted(models.HARDWARE),
            },
            "origami-analytical": dict(origami, does=BACKENDS["origami-analytical"]),
            "formocast": dict(
                origami,
                does=BACKENDS["formocast"],
                archs=models.origami_modeled(scorer, "formocast"),
            ),
            "gpu": {
                "available": sweep,
                "does": BACKENDS["gpu"],
                "bench": bench,
                "bench_source": "server option --bench or KINTSUGI_BENCH",
                **nodes,
            },
            "auto": {
                # The rule applied to the architecture asked about, if one is.
                "uses": "origami-analytical" if has_scorer and modelled else "roofline",
                "does": BACKENDS["auto"],
                "detail": "origami-analytical for the archs origami-score models when it is "
                "installed, roofline otherwise",
            },
        }
        ready = files > 0
        result["modes"] = {
            "analytical": {
                "available": ready,
                "does": MODES["analytical"],
                "writes": "Equality logic YAML",
            },
            "library": {
                "available": ready,
                "does": MODES["library"],
                "writes": "Origami (Prediction) logic YAML",
            },
            "gpu": {
                "available": ready and sweep,
                "does": MODES["gpu"],
                "kernel_timing": {
                    "available": ready and sweep,
                    "needs": "hipblaslt-bench and a GPU",
                },
                "runtime_edits": {
                    "available": ready and edits_ready,
                    "needs": "hipblaslt-bench, a GPU, origami-score and TensileLite's loader",
                },
                "writes": "Equality logic YAML of measured winners, overlay CSV of measured edits",
            },
        }
        # A mode that is off says what it needs.
        missing = [] if ready else ["a logic tree with a readable logic file"]
        for name, mode in result["modes"].items():
            needs = missing + (["hipblaslt-bench and a GPU"] if name == "gpu" and not sweep else [])
            if not mode["available"]:
                mode["needs"] = ", ".join(needs)
        if self._library_free():
            from ..advisor.zeroshot import scoring as zero_shot_scoring

            # A zero-shot build needs the scorer's module that ranks kernels as the runtime
            # selects them, so call it on the requested arch, or on every arch Origami names.
            ranking = (
                {arguments["arch"]: zero_shot_scoring.probe_native(scorer, arch=arguments["arch"])}
                if arguments.get("arch")
                else zero_shot_scoring.probe_all(scorer)
            )
            unread = "the logic tree, which this server does not read (--no-existing-logic)"
            result["modes"] = {
                "analytical": {"available": False, "does": MODES["analytical"], "needs": unread},
                "gpu": {"available": False, "does": MODES["gpu"], "needs": unread},
                "library": {
                    "available": generator["available"]
                    and any(item["available"] for item in ranking.values()),
                    "does": MODES["library"] + ". Here the build is " + ZERO_SHOT,
                    "origami_ranking": ranking,
                    "source": "zero-shot",
                    "needs": "TensileLite's generator and origami-score's ranking module for "
                    "the architecture (origami_ranking). The acceptance check after a GPU "
                    "evaluation always needs a passing CPU replay of hipBLASLt's kernel "
                    "selection, and only a device profile (device_profile) with status "
                    "'matches_runtime' passes its own check without one ('nominal' and "
                    "'unknown' do not)",
                    "writes": "Origami (Prediction) logic YAML: one base library per supported "
                    "transA/transB of each data type, and one per variant and MX case the "
                    "request needs; each with the record of its selection check and a file-read "
                    "audit",
                    "required_settings": _required_settings_capabilities(self.server),
                },
            }
        elif not ready:
            result["note"] = "The logic tree has no readable logic file: no mode can run."
        elif not generator["available"]:
            result["note"] = (
                "Without TensileLite's loader, written files are not checked; their loader_check "
                "says 'unchecked'."
            )
        return result

    def parse_request(self, arguments, listener=None):
        request = self._request(arguments)
        zero_shot = self._library_free() and request.mode == "library"
        if "required_settings" in arguments and not zero_shot:
            raise InvalidArguments(
                "required_settings needs a library request on a server that reads no existing "
                "logic"
            )
        result = request.as_dict()
        result["ready"] = not request.questions
        if self._library_free():
            _drop_normal_mode_fields(result, request, arguments)
        if zero_shot:
            from ..advisor.zeroshot import coverage

            # The reply carries what a build returns, the effective request and the zero-shot notes.
            selection, served, not_served = self._zero_shot_plan(request, arguments)
            result["source"] = "zero-shot"
            self._zero_shot_notes(result, selection.settings, selection.variants)
            result["effective_request"] = _effective_request(selection, served)
            if not request.questions:
                result["data_types"] = {
                    "served": [v["type"] for v in served],
                    "not_ranked_by_origami": [v["type"] for v in served if _unranked(v)],
                    "not_served": [
                        {"type": v["type"], "status": v["status"], "reason": v["reason"]}
                        for v in not_served
                    ],
                    "found_by": "TensileLite's typed-GEMM table, checked with its generator and "
                    "Origami's device profile of the architecture",
                }
            if served:
                gate = coverage.report(
                    request.arch,
                    types=selection.labels(served),
                    **_variant_gate(request.arch, selection.variants),
                    **({"mx_cases": selection.mx_cases} if selection.mx_cases else {}),
                )
                result["coverage"] = {
                    key: gate[key]
                    for key in (
                        "kind",
                        "scope",
                        "counts",
                        "gaps",
                        "inconclusive",
                        "errors",
                        "architecture_complete",
                        "passes",
                        "reasons",
                    )
                }
                if "forms" in gate:
                    result["coverage"]["forms"] = gate["forms"]
            if selection.questions:
                result["ready"] = False
                result["questions"] = result["questions"] + selection.questions
        elif request.all_types and result["ready"] and request.mode == "library":
            from ..advisor import engine

            try:
                served, not_served = engine.served_types(
                    request, self._root(), hardware_override=arguments.get("hardware")
                )
            except ValueError as error:
                result["data_types"] = {"error": str(error)}
                result["ready"] = False
                result["questions"] = [
                    f"Kintsugi could not find the data types of {request.arch}: {error}"
                ]
            else:
                result["data_types"] = {
                    "served": [label for _, label in served],
                    "not_served": not_served,
                }
                if not served:
                    result["ready"] = False
                    result["questions"] = [engine.no_type_question(request, not_served)]
        if not result["ready"] and (
            self._library_free() or request.all_types and result.get("data_types")
        ):
            result["next_tool"] = None  # a build would fail, so the question is answered first
        elif request.mode == "library":
            result["next_tool"] = "kintsugi_build_library"
        elif request.mode in ("gpu", "analytical"):
            result["next_tool"] = "kintsugi_optimize_gemm"
        else:
            result["next_tool"] = None
        return result

    def find_logic(self, arguments, listener=None):
        self._refuse_library_free("kintsugi_find_logic")
        from ..advisor import corpus

        request = self._request(arguments)
        missing = [
            question
            for question in request.questions
            if question.startswith(("Which GPU", NO_SELECTOR))
        ]
        if missing:
            return {"needs_input": missing}
        root = corpus.logic_root(self._root())
        spec = request.spec.resolved(request.arch)
        matches = corpus.match(spec, request.arch, root, compute_units=request.compute_units)
        limit = arguments.get("limit", 10)
        return {
            "arch": request.arch,
            "requested": spec.__dict__,
            "exact": sum(1 for item in matches if item.exact),
            "matches": [item.describe(root) for item in matches[:limit]],
            "candidate_logic_files": [
                item.describe(root)["logic_file"] for item in corpus.problem_family(matches)
            ],
        }

    def rank_kernels(self, arguments, listener=None):
        self._refuse_library_free("kintsugi_rank_kernels")
        from ..advisor import engine

        request = self._request(arguments, mode="analytical")
        if request.backend == "gpu":
            return {
                "needs_input": [
                    "Ranking runs no GPU: choose roofline, origami-analytical or formocast."
                ]
            }
        unselected = [q for q in request.questions if q.startswith(NO_SELECTOR)]
        if unselected:
            return {"needs_input": unselected}
        return engine.rank(
            request,
            logic_root=self._root(),
            top=arguments.get("top", 5),
            hardware_override=arguments.get("hardware"),
            progress=lambda message: None,
        )

    def optimize_gemm(self, arguments, listener=None):
        self._refuse_library_free("kintsugi_optimize_gemm")
        from ..advisor import engine, gpu

        request = self._request(arguments)
        mode = arguments.get("mode") or request.mode
        if mode not in ("gpu", "analytical"):
            return {
                "needs_input": request.questions
                or [
                    "Run on a GPU you have (mode 'gpu'), or on the CPU only with an analytical "
                    "model (mode 'analytical')?"
                ],
                "request": request.as_dict(),
            }
        if mode == "gpu" and request.no_gpu:
            return {
                "needs_input": [
                    "The request rules out a GPU, so nothing was run. Run on the CPU only (mode "
                    "'analytical'), or confirm that a GPU may be used?"
                ],
                "request": request.as_dict(),
            }
        if mode == "analytical" and request.backend == "gpu":
            return {
                "needs_input": [
                    "Mode 'analytical' runs no GPU: choose roofline, origami-analytical or formocast."
                ]
            }
        if request.questions:
            return {"needs_input": request.questions, "request": request.as_dict()}
        root, hardware = self._root(), arguments.get("hardware")
        output = self._output(arguments)

        def work(job):
            directory = output or job.directory
            if output is not None:
                directory.mkdir(parents=True, exist_ok=True)
            if mode == "gpu":
                return gpu.optimize(
                    request,
                    directory,
                    logic_root=root,
                    bench=self.server.bench,
                    devices=arguments.get("devices"),
                    edits=arguments.get("edits", 3),
                    hardware_override=hardware,
                    progress=job.progress,
                    workspace=arguments.get("workspace_bytes"),
                )
            return engine.analytical(
                request,
                directory,
                logic_root=root,
                hardware_override=hardware,
                progress=job.progress,
            )

        return self._job(mode, arguments, work, listener)

    def build_library(self, arguments, listener=None):
        from ..advisor import engine

        server_default = getattr(self.server, "always_on", None)
        if ("required_settings" in arguments or server_default) and not self._library_free():
            raise InvalidArguments(
                "required_settings applies to a zero-shot build: start the server with "
                "--no-existing-logic"
            )
        if arguments.get("variants") and not self._library_free():
            raise InvalidArguments(
                "variants applies to a zero-shot build: start the server with "
                "--no-existing-logic"
            )
        request = self._request(arguments, mode="library")
        if self._library_free():
            # Before the normal-mode answers, which echo a target, a reference and a budget.
            return self._zero_shot_build(request, arguments, listener)
        if request.backend == "gpu":
            return {
                "needs_input": [
                    "A library build runs no GPU: choose roofline, origami-analytical or formocast."
                ]
            }
        if request.questions:
            return {"needs_input": request.questions, "request": request.as_dict()}
        root, hardware = self._root(), arguments.get("hardware")
        if request.all_types:
            # Answer here and do not start a job that cannot build any type.
            served, not_served = engine.served_types(request, root, hardware_override=hardware)
            if not served:
                return {
                    "needs_input": [engine.no_type_question(request, not_served)],
                    "request": request.as_dict(),
                }
        output = self._output(arguments)

        build = engine.build_libraries if request.all_types else engine.build_library

        def work(job):
            directory = output or job.directory
            if output is not None:
                directory.mkdir(parents=True, exist_ok=True)
            return build(
                request,
                directory,
                logic_root=root,
                efficiency_reference=request.efficiency_reference,
                hardware_override=hardware,
                progress=job.progress,
            )

        return self._job("library", arguments, work, listener)

    def _zero_shot_build(self, request, arguments, listener):
        from ..advisor.zeroshot import driver
        from ..advisor.zeroshot import stages as stages_module

        # The stages start here and not at the job's start, because the types are enumerated
        # before the job is admitted.
        stages = stages_module.Stages("request")
        selection, served, _ = self._zero_shot_plan(request, arguments)
        effective = _effective_request(selection, served)
        questions = request.questions + selection.questions
        if questions:
            return {"needs_input": questions, "effective_request": effective}
        from ..advisor.zeroshot.scoring import probe_native

        ranking = probe_native(
            os.environ.get("KINTSUGI_SCORER", "origami-score"), arch=request.arch
        )
        if not ranking["available"]:
            return {
                "needs_input": [
                    f"The Origami scorer (origami-score) cannot rank kernels on {request.arch} "
                    f"({ranking['detail'] or 'unavailable'}): install a current origami-score "
                    "with its ranking module, or choose an architecture it models"
                ],
                "effective_request": effective,
                "origami_ranking": ranking,
            }
        output = self._output(arguments)
        deny = [self._root() or os.environ.get("KINTSUGI_LOGIC_ROOT")]
        labels = selection.labels(served)

        def work(job):
            directory = output or job.directory
            if output is None:  # the build makes a named directory itself, and only one build can
                directory.mkdir(parents=True, exist_ok=True)
            job.stages = stages
            result = driver.build_all(
                request.arch,
                directory,
                deny=deny,
                budget=getattr(self.server, "budget", None),
                helpers=driver.SPARE,  # CPUs that no library waits for help the running ones
                progress=job.progress,
                cancelled=job.cancelled.is_set,
                types=labels,
                always_on=selection.settings,
                session=getattr(self.server, "provenance", None),
                probe=ranking,
                stages=stages,
                attestation=getattr(self.server, "session_attestation", None),
                request=effective,  # sealed in the job record, with the scope's types
                **({"variants": selection.variants} if selection.variants else {}),
                **({"mx_cases": selection.mx_cases} if selection.mx_cases else {}),
            )
            result["origami_ranking"] = ranking
            result["assumptions"] = request.assumptions
            self._zero_shot_notes(result, selection.settings, selection.variants)
            return result

        return self._job("library", arguments, work, listener)

    def problem_type_support(self, arguments, listener=None):
        from ..advisor.zeroshot import coverage

        arch = arguments.get("arch")
        libraries = types = out_dir = forms = mx_cases = None
        notes = []
        if not arch and not arguments.get("job_id"):
            raise InvalidArguments("give arch, job_id or both")
        try:
            if arguments.get("job_id"):
                job = self.server.jobs.get(arguments["job_id"]).describe()
                result = job.get("result") or {}
                if job["state"] == "running" or result.get("source") != "zero-shot":
                    raise InvalidArguments(
                        f"job {arguments['job_id']} is {job['state']}, not a finished zero-shot "
                        "build"
                    )
                if arch and result.get("arch") != arch:
                    raise InvalidArguments(f"job {arguments['job_id']} is for {result.get('arch')}")
                arch = result.get("arch")
                libraries, types, out_dir, notes = coverage.load_job(result)
                if hasattr(coverage, "job_forms"):
                    forms = coverage.job_forms(result)
                mx_cases = coverage.job_mx_cases(result)
            return coverage.report(
                arch,
                libraries=libraries,
                types=types,
                out_dir=out_dir,
                notes=notes,
                always_on=_recorded_settings(result) if arguments.get("job_id") else None,
                **_variant_gate(arch, forms, arguments.get("variants")),
                **({"mx_cases": mx_cases} if mx_cases else {}),
            )
        except coverage.CoverageError as error:
            raise InvalidArguments(str(error)) from None

    def _zero_shot_job(self, job_id):
        """The result of a finished zero-shot job of this session; InvalidArguments otherwise."""
        try:
            job = self.server.jobs.get(job_id).describe()
        except ValueError as error:
            raise InvalidArguments(
                f"{error}; a job of an earlier session is denied to a server that reads no "
                "existing logic: check it with python -m kintsugi.advisor.zeroshot.freeze verify "
                "DIR"
            ) from None
        result = job.get("result") or {}
        if job["state"] == "running" or result.get("source") != "zero-shot":
            raise InvalidArguments(
                f"job {job_id} is {job['state']}, not a finished zero-shot build"
            )
        if not result.get("out_dir"):
            raise InvalidArguments(f"job {job_id} records no output directory")
        return result

    def _frozen_job(self, job_id):
        """``(result, digest)`` of a finished zero-shot job whose directory holds the freeze its
        build issued, with that freeze's digest; InvalidArguments for any other directory."""
        from ..advisor.zeroshot import freeze

        result = self._zero_shot_job(job_id)
        issued = (result.get("freeze") or {}).get("digest")
        if not issued:
            raise InvalidArguments(f"job {job_id} was not frozen")
        check = freeze.verify(result["out_dir"])
        if check["status"] != "verified":
            raise InvalidArguments(
                f"the job's freeze is {check['status']}: {check.get('detail', '')}"
            )
        self._same_freeze(job_id, issued, check["digest"])
        return result, issued

    def _same_freeze(self, job_id, issued, digest):
        if digest != issued:
            raise InvalidArguments(
                f"the directory of job {job_id} holds another freeze, not the freeze its build "
                "issued"
            )

    def freeze_check(self, arguments, listener=None):
        from ..advisor.zeroshot import freeze

        result = self._zero_shot_job(arguments["job_id"])
        check = freeze.verify(result["out_dir"])
        issued = (result.get("freeze") or {}).get("digest")
        if check["status"] == "verified" and check["digest"] != issued:
            detail = "a verified freeze, but not the one this job's build issued"
            check = {"status": "mismatch", "dir": check["dir"], "detail": detail}
        return dict(check, job_id=arguments["job_id"])

    def evaluation_sizes(self, arguments, listener=None):
        from ..advisor.zeroshot import challenge

        result, issued = self._frozen_job(arguments["job_id"])
        parameters = {k: arguments[k] for k in challenge.DEFAULTS if k in arguments}
        try:
            drawn = challenge.draw(result["out_dir"], freeze_digest=issued, **parameters)
        except challenge.ChallengeError as error:
            raise InvalidArguments(str(error)) from None
        self._same_freeze(arguments["job_id"], issued, drawn["manifest"].get("freeze_digest"))
        return {
            "job_id": arguments["job_id"],
            "status": drawn["status"],
            "dir": drawn["dir"],
            "manifest": drawn["manifest"],
        }

    def _evaluation_input(self, name, value, instead=None, spelled=False):
        """Resolve an evaluation input the caller names. It must be inside the work directory or
        one of the operator's evaluation roots, and not a path this session's guard denies (which
        is checked without touching it). InvalidArguments otherwise; ``instead`` is what it tells
        the caller to do with a denied input (default: the evaluation command line).
        ``spelled``: ``value`` is the path the kernel has for an open file, which holds no
        link, and is held to the rule as it is written, not resolved again."""
        path = Path(os.path.abspath(os.path.expanduser(value)))
        guard = getattr(self.server, "session_guard", None)
        if guard is not None and guard.reason(str(path)):
            instead = instead or (
                "register or record it in a separate process, after the freeze, with "
                "python -m kintsugi.advisor.zeroshot.evaluation"
            )
            raise InvalidArguments(
                f"{name} is denied to this server, which reads no existing logic: {instead}"
            )
        resolved = path if spelled else path.resolve()
        roots = [self.server.work_dir, *getattr(self.server, "evaluation_roots", ())]
        if not any(resolved.is_relative_to(Path(root).resolve()) for root in roots):
            raise InvalidArguments(
                f"{name} must be inside the work directory or an evaluation root the server "
                "was started with (--evaluation-root)"
            )
        return resolved

    def _retained_plan(self, job_id, out_dir):
        """InvalidArguments if the plan this session issued to a job is not the one its
        directory retains. A plan that was removed is not issued again."""
        from ..advisor.zeroshot import records

        issued = self.server.issued_plans.get(job_id)
        if not issued:
            return
        try:
            retained = (records.receipt(out_dir) or {}).get("plan_sha256")
        except (OSError, ValueError):
            retained = None
        if retained != issued:
            name = (records.DIRECTORY / records.RECEIPT).as_posix()
            raise InvalidArguments(
                f"{name} of {job_id}, which stores the sha256 of the plan this session issued, "
                f"is missing, cannot be read, is not a {records.RECEIPT_SCHEMA} record, or "
                "holds another plan_sha256; a plan is never replaced"
            )

    def _issued_plan(self, job_id, plan_sha256=None):
        """The receipt to check a job's plan against. It is the one this session issued, which
        the caller's must equal, or else the caller's."""
        issued = getattr(self.server, "issued_plans", {}).get(job_id)
        if issued and plan_sha256 and plan_sha256 != issued:
            raise InvalidArguments(
                f"plan_sha256 is not the sha256 of the plan this session issued to {job_id}"
            )
        return issued or plan_sha256

    def evaluation_methodology(self, arguments, listener=None):
        from ..advisor.zeroshot import evaluation, methodology

        try:
            found = methodology.resolve(
                methodology.select(
                    arguments.get("methodology"),
                    arguments.get("methodology_overrides"),
                    getattr(self.server, "evaluation_methodology", None),
                )
            )
            validation = evaluation.check_methodology(
                found["document"], arguments.get("bench_help")
            )[2]
        except methodology.EvaluationError as error:
            raise InvalidArguments(str(error)) from None
        return dict(
            methodology.summary(found),
            flags_validated=validation["validated"],
            flags_detail=validation["detail"],
            statuses=list(methodology.STATUSES),
            known={
                "steps": list(methodology.STEPS),
                "settings": {
                    name: "required" if setting.required else "optional"
                    for name, setting in methodology.SETTINGS.items()
                },
            },
        )

    def evaluation_plan(self, arguments, listener=None):
        from ..advisor.zeroshot import evaluation, methodology

        result, issued = self._frozen_job(arguments["job_id"])
        self._retained_plan(arguments["job_id"], result["out_dir"])
        dataset = arguments.get("dataset")
        try:
            document = evaluation.plan(
                result["out_dir"],
                arguments.get("methodology"),
                overrides=arguments.get("methodology_overrides"),
                server=getattr(self.server, "evaluation_methodology", None),
                help_text=arguments.get("bench_help"),
                dataset=self._evaluation_input("dataset", dataset) if dataset else None,
                acknowledge=arguments.get("acknowledge"),
                acceptance_criteria=arguments.get("acceptance_criteria"),
                freeze_digest=issued,
            )
        except evaluation.EvaluationError as error:
            raise InvalidArguments(str(error)) from None
        self._same_freeze(arguments["job_id"], issued, document["freeze_digest"])
        with self.server.state_lock:  # the first receipt of a job stays the session's
            first = self.server.issued_plans.setdefault(
                arguments["job_id"], document["plan_sha256"]
            )
        if first != document["plan_sha256"]:
            raise InvalidArguments(
                f"this session issued another plan to {arguments['job_id']} first; it is never "
                "replaced"
            )
        return {
            "job_id": arguments["job_id"],
            "plan": str(Path(result["out_dir"]) / evaluation.DIRECTORY / "plan.json"),
            "plan_sha256": document["plan_sha256"],
            "label": document["label"],
            # The effective document is in the plan; the reply names it and what changed.
            "methodology": {
                key: value
                for key, value in methodology.summary(document["methodology"]).items()
                if key != "document"
            },
            "flags_validated": document["flags_validated"],
            "flags_detail": document["flags_detail"],
            "counts": {"timing": len(document["steps"]["timing"])},
            "dataset": document["dataset"],
            "acceptance_criteria": document["acceptance_criteria"]
            and document["acceptance_criteria"]["sha256"],
            "diagnostic_reasons": document["diagnostic_reasons"],
            "conditions": document["conditions"].get("counts")
            or {"status": document["conditions"].get("status")},
            "request_assumptions": [
                item["name"] for item in document["request_assumptions"]["assumptions"]
            ],
        }

    def record_evaluation(self, arguments, listener=None):
        from ..advisor.zeroshot import evaluation, records

        result, issued = self._frozen_job(arguments["job_id"])
        receipt = self._issued_plan(arguments["job_id"], arguments["plan_sha256"])
        results_dir = self._evaluation_input("results_dir", arguments["results_dir"])
        # One lock covers reading the session's digest, recording and keeping the new one, so the
        # digest the session holds is always that of the call that recorded last.
        with records.locked(result["out_dir"]):
            try:
                document = evaluation.record(
                    result["out_dir"],
                    results_dir,
                    plan_sha256=receipt,
                    result_set_sha256=self.server.recorded_ingests.get(arguments["job_id"]),
                    freeze_digest=issued,
                )
            except evaluation.EvaluationError as error:
                raise InvalidArguments(str(error)) from None
            self.server.recorded_ingests[arguments["job_id"]] = document["result_set_sha256"]
        return dict(document, job_id=arguments["job_id"])

    def acceptance_check(self, arguments, listener=None):
        from ..advisor.zeroshot import acceptance, records

        result = self._zero_shot_job(arguments["job_id"])
        receipt = self._issued_plan(arguments["job_id"], arguments.get("plan_sha256"))
        # Read under the lock a record call keeps the session's digest under.
        with records.locked(result["out_dir"], shared=True):
            found = acceptance.check(
                result["out_dir"],
                receipt,
                # A job that was never frozen issued no digest, so no freeze in its directory is
                # its own.
                freeze_digest=(result.get("freeze") or {}).get("digest") or "",
                result_set_sha256=self.server.recorded_ingests.get(arguments["job_id"]),
            )
        return dict(found, job_id=arguments["job_id"])

    def mx_support(self, arguments, listener=None):
        from ..advisor.zeroshot import coverage, mx

        arch = arguments["arch"]
        try:
            coverage.preflight(arch)
            if "case" in arguments:
                return mx.verdict(arch, mx.parse_id(arguments["case"]))
            # No type named is every type, as the command without a type.
            found = mx.section(arch, mx.matrix(arch, only=arguments.get("types") or None))
            return dict(found, axes=mx.axes())
        except ImportError as error:
            raise InvalidArguments(f"TensileLite's generator is not importable: {error}") from None
        except (coverage.CoverageError, ValueError) as error:
            raise InvalidArguments(str(error)) from None

    def job_identity(self, arguments, listener=None):
        from ..advisor.zeroshot import identity

        ids = {name: arguments[name] for name in ("job_id", "other_job_id") if name in arguments}
        jobs, views = [], []
        try:
            for job_id in ids.values():
                result = self._zero_shot_job(job_id)
                # One read by the identity reader, which pins what it reads and never waits
                # for the writer of a pipe. It returns the view and the digest of the freeze
                # its bytes verified under. The view of another freeze is never reported
                # under this ID.
                view, digest = identity.frozen_view(result["out_dir"])
                self._same_freeze(job_id, (result.get("freeze") or {}).get("digest"), digest)
                jobs.append(result["out_dir"])
                views.append(view)
            if len(views) == 1:
                found = {
                    "digest": identity.digest(views[0]),
                    "time_limited": identity.time_limited(views[0]),
                }
            else:
                found = identity.compare(*jobs, arguments.get("limit", identity.LIMIT))
                # The comparison read the jobs again. It is of the two builds only if its
                # views are the ones that were held to their freezes.
                if found["digests"] != [identity.digest(view) for view in views]:
                    raise InvalidArguments("a job changed while it was compared")
        except ValueError as error:
            raise InvalidArguments(str(error)) from None
        return dict(found, **ids)

    @contextlib.contextmanager
    def _evaluation_turn(self, out_dir):
        """The evaluation lock of a job (``records.locked``), which the plan, record and
        acceptance tools take, for a call that writes under ``evaluation``. It is never taken
        through a link. Where ``evaluation`` is one nothing is locked, and the writer refuses
        the link itself. InvalidArguments for a lock file that is no regular file, because a
        pipe would wait."""
        from ..advisor.zeroshot import records

        directory = Path(out_dir) / records.DIRECTORY
        lock = directory / records.LOCK
        if directory.is_symlink():
            yield
            return
        if lock.is_symlink() or (lock.exists() and not lock.is_file()):
            raise InvalidArguments(f"{records.DIRECTORY / records.LOCK} is not a regular file")
        with records.locked(out_dir):
            yield

    @contextlib.contextmanager
    def _opened(self, name, value, instead):
        """A path under which a reader gets the file the caller named. The file is opened here,
        once, by the path the rule of ``_evaluation_input`` accepted, not by the name, and
        with no link followed at its end. What was opened must be a regular file, and the
        path the kernel has for the descriptor is held to that rule as it is written. It
        holds no link, so nothing on it is resolved again, and a name exchanged before or
        after the open cannot stand in for the file. A file without a name by then (removed)
        is refused. The path is a link to the open file that ends as ``value`` ends (a reader
        may tell the format by the suffix), in a directory of this call inside the work
        directory. Linux only, because it needs ``/proc``."""
        given = os.path.abspath(os.path.expanduser(value))
        # This check comes first, so a denied path is never touched.
        accepted = self._evaluation_input(name, given, instead)
        # No wait for the writer of a pipe.
        descriptor = os.open(str(accepted), os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise InvalidArguments(f"{name} is not a regular file")
            opened = f"/proc/{os.getpid()}/fd/{descriptor}"
            held = os.readlink(opened)
            if not os.path.isabs(held) or held.endswith(" (deleted)"):
                raise InvalidArguments(f"{name} was removed while it was opened: {held}")
            self._evaluation_input(name, held, instead, spelled=True)
            with tempfile.TemporaryDirectory(dir=self.server.work_dir, prefix=".input-") as own:
                link = Path(own) / f"{name}{Path(given).suffix}"
                link.symlink_to(opened)
                yield link
        finally:
            os.close(descriptor)

    def strace_review(self, arguments, listener=None):
        import zlib

        from ..advisor.zeroshot import attest

        result, issued = self._frozen_job(arguments["job_id"])
        instead = (
            "review it with python -m kintsugi.advisor.zeroshot.attest once the server has "
            "exited, or start the server with the trace under an --evaluation-root that is "
            "not denied to it"
        )
        try:
            # The turn first, then the trace, so nothing waits between its check and its read.
            with self._evaluation_turn(result["out_dir"]):
                with self._opened("trace", arguments["trace"], instead) as trace:
                    document = attest.attest(trace, result["out_dir"])
        except (OSError, RuntimeError, ValueError, EOFError, zlib.error) as error:
            raise InvalidArguments(str(error)) from None
        self._same_freeze(arguments["job_id"], issued, document["freeze_digest"])
        return dict(document, job_id=arguments["job_id"])

    def job(self, arguments, listener=None):
        job = self.server.jobs.get(arguments["job_id"])
        job.done.wait(max(0.0, float(arguments.get("wait_seconds", 0))))
        return job.describe()


# The fields of the modes that read shipped logic. A server that reads no existing logic has
# none of them.
_NORMAL_MODE_FIELDS = (
    "max_kernels",
    "target_efficiency",
    "time_budget_s",
    "efficiency_reference",
    "backend",
    "compute_units",
    "hardware",
)


def _drop_normal_mode_fields(result, request, arguments):
    """Take the target, budget, efficiency reference, backend and cap fields out of a parsed
    request.

    A server that reads no existing logic has none of them, so their defaults are never
    echoed; the ones the person stated move to ``stated_but_unused`` (a zero-shot build asks
    about each)."""
    stated = {}
    for name in _NORMAL_MODE_FIELDS:
        if name in result:
            value = result.pop(name)
            if name in request.stated:
                stated[name] = value
        elif name in arguments:  # hardware: an argument that no request field holds
            stated[name] = arguments[name]
    result["stated_but_unused"] = stated


def _recorded_settings(result):
    """The required settings a job recorded, under the section's current or former name."""
    return result.get("required_settings") or result.get("always_on")


def _variant_gate(arch, forms, include_probes=False):
    """The coverage report needs the probe rows whenever a job requires specific forms."""
    from ..advisor.zeroshot import coverage

    options = {"variant_list": coverage.variant_rows(arch)} if forms or include_probes else {}
    if forms:
        options["forms"] = forms
    return options


def _unranked(row):
    """Whether a supported transA/transB of a data type takes kernels Origami does not rank
    (vector kernels, where the architecture has no matrix instruction it models). A
    transA/transB that carries no flag has the row's."""
    return any(
        not (v["ranked_by_origami"] if "ranked_by_origami" in v else row["ranked_by_origami"])
        for v in row["layouts"].values()
        if v["status"] == "served"
    )


def _effective_request(selection, served):
    """What a zero-shot build will use, without target, reference or time budget defaults."""
    from ..advisor.zeroshot import driver

    constants = driver.search_constants()
    return {
        "source": "zero-shot",
        "arch": selection.request.arch,
        "scope": "all types" if selection.architecture else "stated types",
        "types": sorted(row["type"] for row in served),
        **({"variants": selection.variants} if selection.variants else {}),
        **({"mx_cases": selection.mx_cases} if selection.mx_cases else {}),
        "constraints": selection.stated,
        "layouts": "all served",
        # The fixed limits of the selection check, under the name the build's constants use.
        "limits": constants["limits"],
        "seed": constants["seed"],
        "required_settings": selection.settings.as_dict() if selection.settings else {},
        "description": selection.request.text,
    }


def _required_settings_capabilities(server):
    """What ``required_settings`` takes here, and what the server's own option already sets."""
    from ..advisor.zeroshot import always_on

    default = always_on.parse(getattr(server, "always_on", None)).as_dict()
    return {
        "server_default": default,
        "kernel_parameters": {name: list(v) for name, v in always_on.IN_PROCESS.items()},
        "epilogue": {name: list(fields) for name, fields in always_on.PATTERNS.items()},
    }


def _importable(module):
    from ..advisor.corpus import _GENERATOR_LOCK

    try:
        with _GENERATOR_LOCK, contextlib.redirect_stdout(io.StringIO()):
            importlib.import_module(module)
        return {"available": True}
    except Exception as error:  # any import failure means the loader cannot be used here
        return {"available": False, "detail": f"{type(error).__name__}: {error}"}
