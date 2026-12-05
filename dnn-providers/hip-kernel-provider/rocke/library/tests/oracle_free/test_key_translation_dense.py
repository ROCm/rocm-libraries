# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU key-translation relation for the shipped dense attention kernels.

Adding one common vector to every key token of a KV head must not change the
output: the common translation adds one constant to every logit of a row, and
softmax removes a row constant. Each case launches the subject on two baselines
(Z, W), their translations (A, B1, B2, eight sweep factors), and two controls
(N1, N2), all on raw FP16/BF16 bits through the architecture's public dense
runner. Two outputs are compared for bit equality, residual within a ceiling,
or observed separation, depending on the row's levels.

The only skip is a processor that is not the case's architecture, through the
shared ``rocke.tests.gpu.current_device_arch_in`` gate, so
``ROCKE_REQUIRE_<ARCH>=1`` turns that skip into a failure. On the architecture,
a dispatch outcome outside the derivation's scope fails the test; tuning changes
inside the scope keep running.

Nothing is launched before the scope holds for the kernel under test: its
artifact is compiled, its lowered path is checked against the one the tolerance
is derived for, the key-tile count comes from that path, and the input statistics
of the tolerance are certified from above.
"""

from __future__ import annotations

import hashlib
import numpy as np
import pytest
from rocke.tests.gpu import current_device_arch_in

from ._analytical import encode_bits
from ._dense_subject import (
    KEY_TRANSLATION_SUBJECT_CASES,
    ResolvedDenseSubject,
    compile_dense_subject,
    resolve_dense_subject,
    run_dense_case,
    softmax_scale,
)
from ._key_translation import (
    SWEEP_FACTORS,
    Baseline,
    Control,
    KeyTranslationCase,
    aligned_positions,
    analyze_control,
    analyze_sweep,
    baseline_key_numerators,
    baseline_levels,
    certify_score_lattice,
    classify_rows,
    compare_bits,
    control_forward_error,
    control_key_numerators,
    control_levels,
    designate_control,
    format_bit_comparison,
    format_control_result,
    format_sweep_result,
    keys_from_numerators,
    queries,
    require_level_guard,
    sweep_ceiling,
    sweep_ceiling_rows,
    sweep_translation,
    translated_key_numerators,
    translated_levels,
    unit_gap_translation,
    mixed_gap_translation,
    extreme_translation,
    value_ranges,
    values,
)
from ._key_translation_path import REDERIVE, verified_translation_path

pytestmark = pytest.mark.gpu


def _subject_case_id(item: tuple[str, KeyTranslationCase]) -> str:
    arch, case = item
    return f"{arch}-{case.case_id}"


def _case_label(arch: str, case: KeyTranslationCase) -> str:
    return (
        f"{arch} key translation {case.dtype} unmasked B{case.batch} "
        f"Sq{case.seqlen_q} Sk{case.seqlen_k} "
        f"H{case.nhead_q}/{case.nhead_k} D{case.head_dim}"
    )


def _artifact_gate(
    label: str, arch: str, case: KeyTranslationCase, subject: ResolvedDenseSubject
) -> int:
    """Check the artifact this case launches and return its key-tile count.

    The tolerance holds for one arithmetic path, one tile count and one
    floating-point mode. They are read from the kernel under test, not from the
    requested shape or from an earlier build. Anything outside the derivation
    fails here, before any launch."""
    from rocke.runtime.comgr import loaded_compiler_info

    artifact = compile_dense_subject(arch, subject)
    spec = subject.tuning_spec.kernel_spec
    key_tiles = verified_translation_path(
        artifact.llvm_text,
        case.dtype,
        seqlen_k=case.seqlen_k,
        block_n=int(spec.block_n),
        head_size=int(spec.head_size),
        code_object=artifact.hsaco,
        kernel_name=artifact.kernel_name,
    )
    compiler = loaded_compiler_info()
    print(
        f"{label} artifact: {artifact.kernel_name} "
        f"sha256={hashlib.sha256(artifact.hsaco).hexdigest()}; "
        f"compiler {'unknown' if compiler is None else compiler.describe()}; "
        f"{key_tiles} key tiles per query row"
    )
    return key_tiles


def _build_fixture(
    arch: str,
    case: KeyTranslationCase,
    subject: ResolvedDenseSubject,
    key_tiles: int,
    scale: float,
) -> dict:
    """Build the fixture inputs, certify them on the host, and prepare the
    bounds and designation before any GPU launch."""
    position_q, position_k = aligned_positions(case)
    q_arr = queries(case, position_q)
    v_arr = values(case, position_k)

    q_bits = encode_bits(q_arr, case.dtype)
    v_bits = encode_bits(v_arr, case.dtype)
    ranges = value_ranges(case, v_arr)

    launches: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    k_bits: dict[str, np.ndarray] = {}

    for baseline in Baseline:
        numerators = baseline_key_numerators(position_k, baseline)
        k_arr = keys_from_numerators(case, numerators)
        certify_score_lattice(case, q_arr, k_arr)
        levels = baseline_levels(position_q, position_k, baseline)
        require_level_guard(case, levels, scale)
        k_bits[baseline.value] = encode_bits(k_arr, case.dtype)
        launches[baseline.value] = (numerators, levels)

    translations = (
        extreme_translation(),
        unit_gap_translation(),
        mixed_gap_translation(),
        *(sweep_translation(factor) for factor in SWEEP_FACTORS),
    )
    for translation in translations:
        numerators = translated_key_numerators(position_k, translation)
        k_arr = keys_from_numerators(case, numerators)
        certify_score_lattice(case, q_arr, k_arr)
        levels = translated_levels(position_q, position_k, translation)
        require_level_guard(case, levels, scale)
        k_bits[translation.name] = encode_bits(k_arr, case.dtype)
        launches[translation.name] = (numerators, levels)

    for control in Control:
        numerators = control_key_numerators(position_k, control)
        k_arr = keys_from_numerators(case, numerators)
        certify_score_lattice(case, q_arr, k_arr)
        levels = control_levels(position_q, position_k, control)
        require_level_guard(case, levels, scale)
        k_bits[control.value] = encode_bits(k_arr, case.dtype)
        launches[control.value] = (numerators, levels)

    ceilings: dict[int, np.ndarray] = {}
    for factor in SWEEP_FACTORS:
        ceilings[factor] = sweep_ceiling(
            case, factor, v_arr, key_tiles=key_tiles, scale=scale
        )

    control_errors: dict[str, np.ndarray] = {}
    designations: dict[str, object] = {}
    for control in Control:
        _, c_levels = launches[control.value]
        errors = control_forward_error(
            case, c_levels, v_arr, key_tiles=key_tiles, scale=scale
        )
        control_errors[control.value] = errors
        designations[control.value] = designate_control(
            case, control, c_levels, v_arr, errors, scale=scale
        )

    return {
        "position_q": position_q,
        "position_k": position_k,
        "q_bits": q_bits,
        "v_bits": v_bits,
        "k_bits": k_bits,
        "launches": launches,
        "ranges": ranges,
        "ceilings": ceilings,
        "control_errors": control_errors,
        "designations": designations,
    }


def _launch(
    arch: str,
    case: KeyTranslationCase,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    subject: ResolvedDenseSubject,
) -> np.ndarray:
    return run_dense_case(arch, case, q, k, v, subject=subject)


@pytest.mark.parametrize(
    "subject_case", KEY_TRANSLATION_SUBJECT_CASES, ids=_subject_case_id
)
def test_key_translation_dense(
    subject_case: tuple[str, KeyTranslationCase],
) -> None:
    """Gate one unmasked dense case on every translation, control and sweep."""
    arch, case = subject_case
    current_device_arch_in((arch,), subject=f"the {arch} dense key-translation gate")
    label = _case_label(arch, case)
    subject = resolve_dense_subject(arch, case)
    scale = softmax_scale(case)
    key_tiles = _artifact_gate(label, arch, case, subject)
    fixture = _build_fixture(arch, case, subject, key_tiles, scale)

    q = fixture["q_bits"]
    v = fixture["v_bits"]
    k_bits = fixture["k_bits"]
    launches = fixture["launches"]
    ranges = fixture["ranges"]
    ceilings = fixture["ceilings"]
    designations = fixture["designations"]
    position_q = fixture["position_q"]
    position_k = fixture["position_k"]

    def run(name: str) -> np.ndarray:
        return _launch(arch, case, q, k_bits[name], v, subject)

    # --- Baselines: Z twice, W twice (reproducibility) -----------------------
    base_z = run("zero")
    base_z2 = run("zero")
    base_w = run("walsh")
    base_w2 = run("walsh")

    z_repeat = compare_bits(case, base_z, base_z2)
    print(f"{label} Z repeat: {format_bit_comparison(z_repeat)}")
    w_repeat = compare_bits(case, base_w, base_w2)
    print(f"{label} W repeat: {format_bit_comparison(w_repeat)}")

    # --- Run A: extreme translation vs Z (bit equality) ----------------------
    out_a = run("extreme")
    _, levels_a = launches["extreme"]
    classes_a = classify_rows(launches["zero"][1], levels_a)
    result_a = compare_bits(case, base_z, out_a)
    print(f"{label} A vs Z: {format_bit_comparison(result_a)}")

    # --- Runs B1, B2: unit gaps and mixed gaps vs W (bit equality) -----------
    out_b1 = run("unit_gaps")
    out_b2 = run("mixed_gaps")
    _, levels_b1 = launches["unit_gaps"]
    _, levels_b2 = launches["mixed_gaps"]
    classes_b1 = classify_rows(launches["walsh"][1], levels_b1)
    classes_b2 = classify_rows(launches["walsh"][1], levels_b2)
    result_b1 = compare_bits(case, base_w, out_b1)
    result_b2 = compare_bits(case, base_w, out_b2)
    print(f"{label} B1 vs W: {format_bit_comparison(result_b1)}")
    print(f"{label} B2 vs W: {format_bit_comparison(result_b2)}")

    # --- Run C: sweep translations vs W (ceiling or bit equality) ------------
    sweep_violations: list[str] = []
    for factor in SWEEP_FACTORS:
        name = f"sweep_{factor}"
        out_c = run(name)
        _, levels_c = launches[name]
        base_levels = launches["walsh"][1]
        ceiling_rows = sweep_ceiling_rows(base_levels, levels_c, factor)
        exact_rows = ~ceiling_rows

        if np.any(exact_rows):
            exact = compare_bits(case, base_w, out_c, exact_rows)
            print(f"{label} {name} exact rows: {format_bit_comparison(exact)}")
            if exact.violations:
                sweep_violations.append(
                    f"{name} exact rows: {format_bit_comparison(exact)}"
                )

        if np.any(ceiling_rows):
            ceiling = ceilings[factor]
            sweep = analyze_sweep(case, base_w, out_c, ceiling, ranges, ceiling_rows)
            print(f"{label} {name} ceiling rows: {format_sweep_result(sweep)}")
            if sweep.violations:
                sweep_violations.append(
                    f"{name} ceiling rows: {format_sweep_result(sweep)}"
                )

    # --- Controls: N1, N2 vs Z (separation) ----------------------------------
    control_violations: list[str] = []
    for control in Control:
        out_n = run(control.value)
        designation = designations[control.value]
        result_n = analyze_control(case, base_z, out_n, designation)
        print(f"{label} {control.value}: {format_control_result(result_n)}")
        if result_n.violations:
            control_violations.append(
                f"{control.value}: {format_control_result(result_n)}"
            )

    # --- Collect all violations and assert at the end ------------------------
    all_violations: list[str] = []
    if z_repeat.violations:
        all_violations.append(f"Z repeat: {format_bit_comparison(z_repeat)}")
    if w_repeat.violations:
        all_violations.append(f"W repeat: {format_bit_comparison(w_repeat)}")
    if result_a.violations:
        all_violations.append(f"A vs Z: {format_bit_comparison(result_a)}")
    if result_b1.violations:
        all_violations.append(f"B1 vs W: {format_bit_comparison(result_b1)}")
    if result_b2.violations:
        all_violations.append(f"B2 vs W: {format_bit_comparison(result_b2)}")
    all_violations.extend(sweep_violations)
    all_violations.extend(control_violations)
    assert not all_violations, f"{label}: " + "; ".join(all_violations)
