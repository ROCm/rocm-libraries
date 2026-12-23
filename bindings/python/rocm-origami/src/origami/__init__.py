# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Origami: Analytical GEMM Solution Selection

Python bindings for the Origami C++ library.
"""

try:
    from ._rocm_init import initialize as _initialize_rocm

    _initialize_rocm()
    del _initialize_rocm

    from ._pyorigami import (
        # Enums
        architecture_t,
        data_type_t,
        transpose_t,
        grid_selection_t,
        reduction_t,
        hybrid_mode_t,
        prediction_modes_t,
        model_t,
        # Data structures
        dim3_t,
        dim4_t,
        tensile_params_t,
        config_t,
        prediction_result_t,
        workgroup_mapping_t,
        staggerU_t,
        problem_t,
        hardware_t,
        context_t,
        # Hardware functions
        get_hardware_for_device,
        get_hardware_for_arch,
        # Data type functions
        int_to_data_type,
        datatype_to_bits,
        string_to_datatype,
        datatype_to_string,
        # Configuration selection functions
        select_config,
        rank_configs,
        select_config_mnk,
        select_topk_configs,
        # Performance functions
        compute_perf_gflops,
        compute_total_latency,
        compute_number_matrix_instructions,
        compute_mt_compute_latency,
        compute_local_read_latency,
        # Memory functions
        check_lds_capacity,
        estimate_l2_hit,
        estimate_mall_hit,
        compute_memory_latency,
        compute_l2_tiles,
        compute_mall_tiles,
        predict_workgroup_mapping,
        wgm_to_grid,
        count_unique_tiles,
        count_unique_tiles_timestep,
        estimate_cache_hit_rates,
        # Latency functions
        compute_tile_latency,
        compute_timestep_latency,
        # Intermediates
        memory_latency_terms_t,
        tile_latency_terms_t,
        gemm_intermediates_t,
        compute_memory_latency_terms,
        compute_tile_latency_terms,
        compute_gemm_intermediates,
        # StreamK functions
        select_grid_size,
        select_reduction,
        select_workgroup_mapping,
        select_cluster_dim,
        select_cluster_dim_excluding_1x1,
        compute_number_of_output_tiles,
        # Reduction functions
        int_to_reduction_t,
        hybrid_mode_to_string,
        # Attention functions
        att_compute_total_latency,
        att_compute_number_matrix_instructions,
        att_compute_mt_compute_latency,
        att_check_lds_capacity,
        att_estimate_l2_hit,
        att_estimate_mall_hit,
        att_compute_memory_latency,
        att_compute_tile_latency,
        att_compute_timestep_latency,
        att_calculate_work_utilization,
        att_calculate_output_utilization,
        att_compute_cu_occupancy,
        att_arithmetic_intensity,
        att_emulated_tf32_arithmetic_intensity,
        att_round_elements_to_128B,
        att_compute_mem_bw_from_occupancy,
        att_compute_l2_hit_rate_global,
    )
except ImportError as e:
    raise ImportError(
        "Failed to import the origami compiled extension or one of its "
        f"native dependencies.\nOriginal error: {e}"
    ) from e

__version__ = "0.1.0"

__all__ = [
    # Version
    "__version__",
    # Enums
    "architecture_t",
    "data_type_t",
    "transpose_t",
    "grid_selection_t",
    "reduction_t",
    "hybrid_mode_t",
    "prediction_modes_t",
    "model_t",
    # Data structures
    "dim3_t",
    "dim4_t",
    "tensile_params_t",
    "config_t",
    "prediction_result_t",
    "workgroup_mapping_t",
    "problem_t",
    "hardware_t",
    "context_t",
    # Hardware functions
    "get_hardware_for_device",
    "get_hardware_for_arch",
    # Data type functions
    "int_to_data_type",
    "datatype_to_bits",
    "string_to_datatype",
    "datatype_to_string",
    # Configuration selection functions
    "select_config",
    "rank_configs",
    "select_config_mnk",
    "select_topk_configs",
    # Performance functions
    "compute_perf_gflops",
    "compute_total_latency",
    "compute_number_matrix_instructions",
    "compute_mt_compute_latency",
    "compute_local_read_latency",
    # Memory functions
    "wgm_to_grid",
    "compute_l2_tiles",
    "compute_mall_tiles",
    "count_unique_tiles",
    "count_unique_tiles_timestep",
    "estimate_cache_hit_rates",
    "check_lds_capacity",
    "estimate_l2_hit",
    "estimate_mall_hit",
    "compute_memory_latency",
    # Latency functions
    "compute_tile_latency",
    "compute_timestep_latency",
    # Intermediates
    "memory_latency_terms_t",
    "tile_latency_terms_t",
    "gemm_intermediates_t",
    "compute_memory_latency_terms",
    "compute_tile_latency_terms",
    "compute_gemm_intermediates",
    # StreamK functions
    "select_grid_size",
    "select_reduction",
    "select_workgroup_mapping",
    "select_cluster_dim",
    "select_cluster_dim_excluding_1x1",
    "compute_number_of_output_tiles",
    # Reduction functions
    "int_to_reduction_t",
    "hybrid_mode_to_string",
    # Attention functions
    "att_compute_total_latency",
    "att_compute_number_matrix_instructions",
    "att_compute_mt_compute_latency",
    "att_check_lds_capacity",
    "att_estimate_l2_hit",
    "att_estimate_mall_hit",
    "att_compute_memory_latency",
    "att_compute_tile_latency",
    "att_compute_timestep_latency",
    "att_calculate_work_utilization",
    "att_calculate_output_utilization",
    "att_compute_cu_occupancy",
    "att_arithmetic_intensity",
    "att_emulated_tf32_arithmetic_intensity",
    "att_round_elements_to_128B",
    "att_compute_mem_bw_from_occupancy",
    "att_compute_l2_hit_rate_global",
]

try:
    # Import the python selectors if possible (requires torch)
    from .selector import OrigamiMatmulSelector, OrigamiAttentionSelector

    __all__.append("OrigamiMatmulSelector")
    __all__.append("OrigamiAttentionSelector")
except ImportError:
    # Do not raise this error if import fails - compiled Origami bindings still
    # work without the dedicated Python selectors
    pass
