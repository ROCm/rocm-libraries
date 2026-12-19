# Copyright (C) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

import os
import re
import csv

# Quote parenthesized complex values like (1,0) so embedded commas do not split fields.
_COMPLEX_CSV_RE = re.compile(r'\(([^()]*,[^()]*)\)')


def find_solution_block(outputs: list) -> tuple:
    """Locate the CSV header, performance row and solution identity in hipblaslt-bench output.

    The bench prints a CSV header, a CSV value row, then ``--Solution index:``, an
    optional ``--Solution UID:`` (omitted when the library has no UID), and the
    name lines. The last such block is the winner's.

    Args:
        outputs (list[str]): Output lines of one hipblaslt-bench run.

    Returns:
        tuple[str, str, str, str]: The CSV header, the CSV value row, the ``0u``
            base62 SolutionUID, empty when the bench printed none, and the
            solution index, which names the solution in this build only.

    Raises:
        IndexError: If the output has no ``--Solution index:`` line, or no header and
            row before it.
    """
    for i in range(len(outputs) - 1, 0, -1):
        if not outputs[i].strip().startswith("--Solution index:"):
            continue
        if i < 2:
            raise IndexError("no CSV header and row before '--Solution index:'")
        index = outputs[i].split(':')[-1].strip()
        uid = ""
        if i + 1 < len(outputs) and outputs[i + 1].strip().startswith("--Solution UID:"):
            uid = outputs[i + 1].split(':')[-1].strip()
        return outputs[i - 2], outputs[i - 1], uid, index
    raise IndexError("no '--Solution index:' line in hipblaslt-bench output")


def read_latency_us(header: str, row: str) -> float:
    """Read the ``us`` column of a hipblaslt-bench CSV row by name.

    The columns after ``us`` depend on the run: validation, adaptive timing and
    tuning (``solution_index``, ``kernel_name``) each add some, so the position
    of ``us`` is not fixed.

    Args:
        header: The CSV header line, with or without its ``[N]:`` prefix.
        row: The CSV value line.

    Returns:
        The latency in microseconds.

    Raises:
        ValueError: If the header has no ``us`` column, the row is shorter than
            the header, or the value is not a number.
    """
    def fields(line: str) -> list:
        """Split one CSV line, keeping complex values whole.

        Args:
            line: The CSV line.

        Returns:
            The fields.

        Raises:
            None.
        """
        return next(csv.reader([_COMPLEX_CSV_RE.sub(r'"(\1)"', line.strip())]))

    names = fields(header.split("]:", 1)[-1])
    values = fields(row)
    if "us" not in names:
        raise ValueError("no 'us' column in hipblaslt-bench header")
    position = names.index("us")
    if position >= len(values):
        raise ValueError("hipblaslt-bench row is shorter than its header")
    return float(values[position])

def parse_hipblaslt_output(output: str, line: str, tuning_info: dict, mode: str) -> None:
    """Record the latency and solution of one hipblaslt-bench run.

    The ``*_solution_uid`` cell holds only a SolutionUID, and stays empty when
    the bench printed none. The ``*_solution_idx`` cell holds the index, which
    names the solution in this build only, or ``NO_SOLUTION`` or ``PARSE_ERROR``
    when the run gave no result.

    Args:
        output: The bench's output.
        line: The input command, the key of ``tuning_info``.
        tuning_info: Results per command; updated in place.
        mode: ``baseline`` or ``tuning``.

    Returns:
        None.

    Raises:
        KeyError: If ``line`` is not in ``tuning_info``.
    """
    outputs = output.split('\n')
    print(output)

    solution_uid = ""
    # Check if NO solution was found
    if "NO solution found!" in output:
        print(f"WARNING: No solution found for {mode} mode")
        latency = -1
        solution_idx = "NO_SOLUTION"
    else:
        try:
            header, row, solution_uid, solution_idx = find_solution_block(outputs)
            latency = read_latency_us(header, row)
        except (ValueError, IndexError) as e:
            print(f"ERROR: Failed to parse output for {mode} mode: {e}")
            latency = -1
            solution_uid = ""
            solution_idx = "PARSE_ERROR"

    if mode == 'baseline':
        tuning_info[line].update({"baseline_latency(us)": latency})
        tuning_info[line].update({"baseline_solution_uid": solution_uid})
        tuning_info[line].update({"baseline_solution_idx": solution_idx})
        # Set status if baseline failed
        if latency == -1:
            tuning_info[line].update({"status": "BASELINE_FAILED"})
    elif mode == 'tuning':
        tuning_info[line].update({"tuned_latency(us)": latency})
        tuning_info[line].update({"tuned_solution_uid": solution_uid})
        tuning_info[line].update({"tuned_solution_idx": solution_idx})
        baseline_latency = tuning_info[line].get('baseline_latency(us)', -1)
        if baseline_latency > 0 and latency > 0:
            ratio = baseline_latency / latency * 100
            ratio = round(ratio, 2)
            tuning_info[line].update({"baseline/tuned": f"{ratio}%"})
            tuning_info[line].update({"status": "SUCCESS"})
        else:
            tuning_info[line].update({"baseline/tuned": "N/A"})
            # Set status based on what failed
            if baseline_latency == -1 and latency == -1:
                tuning_info[line].update({"status": "BOTH_FAILED"})
            elif latency == -1:
                tuning_info[line].update({"status": "TUNING_FAILED"})
            # If only baseline failed, status is already "BASELINE_FAILED" from baseline mode

def export_csv(input_file, tuning_info, args):
    fieldnames = ['m', 'n', 'k', 'lda', 'ldb', 'ldc', 'ldd', 'a_type', 'b_type', 'c_type', 'd_type', 'count', 'baseline_latency(us)', 'baseline_solution_uid', 'baseline_solution_idx', 'tuned_latency(us)', 'tuned_solution_uid', 'tuned_solution_idx', 'baseline/tuned', 'status']
    tuning_info_list = []

    success_count = 0
    total_count = 0

    with open(input_file, 'r') as f:
        for line in f:
            info = tuning_info[line]
            status = info.get('status', 'UNKNOWN')

            total_count += 1
            if status == 'SUCCESS':
                success_count += 1

            tuning_info_list.append(info)

    with open(args.output_path + '/tuning_result.csv', 'w') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tuning_info_list)

    return success_count, total_count

def dynamic_iters(input_cmd, cold_iters, iters, tuning_info):
    if cold_iters == -1 or iters == -1:
        mnk = (float(tuning_info[input_cmd]['m']) * float(tuning_info[input_cmd]['n']) * float(tuning_info[input_cmd]['k'])) / (1024*1024)
        if mnk <= 4000:
            cold_iters, iters = 200, 100
        elif mnk <= 80000:
            cold_iters, iters = 50, 20
        else:
            cold_iters, iters = 10, 2
    return cold_iters, iters

def convert_command(input_cmd, args, tuning_info, mode):
    requested_solution = args.requested_solution
    iters = args.iters
    cold_iters = args.cold_iters

    output_cmd = input_cmd.strip()
    cold_iters, iters = dynamic_iters(input_cmd, cold_iters, iters, tuning_info)

    output_cmd = re.sub(r'--algo_method\s+\S+', '', output_cmd)
    output_cmd = re.sub(r'--solution_(?:index|uid)\s+\S+', '', output_cmd)
    output_cmd = re.sub(r'--requested_solution\s+\S+', '', output_cmd)
    output_cmd = re.sub(r'--cold_iters\s+\S+', '', output_cmd)
    output_cmd = re.sub(r'--iters\s+\S+', '', output_cmd)
    output_cmd = re.sub(r'--rotating\s+\S+', '', output_cmd)
    output_cmd = re.sub(r'--aux_type\s+\S+', '', output_cmd)
    output_cmd = re.sub(r'\s{2,}', ' ', output_cmd)

    output_cmd = output_cmd + f" --algo_method heuristic"
    output_cmd = output_cmd + f" --cold_iters {cold_iters}"
    output_cmd = output_cmd + f" --iters {iters}"
    output_cmd = output_cmd + f" --rotating 512 --flush --print_kernel_info"
    if mode == "baseline":
        output_cmd = output_cmd + f" --requested_solution 1"
    else:
        output_cmd = output_cmd + f" --requested_solution {requested_solution}"
        output_cmd = output_cmd + f" --skip_slow_solution_ratio 0.8"
        if args.swizzleA == True:
            output_cmd = re.sub(r"--transA\s+\S+", "--transA T", output_cmd)
            output_cmd = output_cmd + f" --swizzleA"

    return output_cmd
