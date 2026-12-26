// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <stdint.h>

#include <hip/hip_runtime.h>
#include <hipdnn_plugin_sdk/PluginApi.h>

/**
 * @file EnginePluginApi.h
 * @brief hipDNN Engine Plugin API
 *
 * This file contains the definitions and declarations for the hipDNN Engine Plugin API.
 * The API allows users to create and manage custom plugins for hipDNN.
 */

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup EnginePluginFunctions Engine Plugin API Functions
 * @brief Required and optional functions that engine plugins may implement.
 * @{
 */

/**
 * @brief Retrieves the IDs of all engines available in the engine plugin.
 *
 * @param[out] engine_ids A pointer to an array where the IDs of available engines will be stored. The array must
 *                        have a size of at least `max_engines`.
 * @param[in] max_engines The maximum number of engine IDs that can be stored in the `engine_ids` array.
 * @param[out] num_engines A pointer to a variable where the total number of available engines will be stored.
 *                         When `max_engines` is zero, `num_engines` must be upated with the total number of engines
 *                         the plugin can return. When `max_engines` is non-zero, `num_engines` is set to the number of
 *                         engines stored in the `engine_ids` array.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note The caller is responsible for ensuring that the `engine_ids` array is large enough to hold up to
 *       `max_engines` IDs. If the number of available engines exceeds `max_engines`, only the first
 *       `max_engines` IDs will be returned, and `num_engines` is set to the number of engines stored in
 *       the `engine_ids` array.
 * @note This function will be called with `max_engines = 0` (in this case, `engine_ids` may be `NULL`)
 *       to retrieve the total count of available engines without returning their IDs. In this situation
 *       the plugin must set `num_engines` to the total number of engines available in the plugin.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnEnginePluginGetAllEngineIds(
    int64_t* engine_ids, uint32_t max_engines, uint32_t* num_engines);

/**
 * @brief Creates a new engine plugin handle.
 *
 * @param[out] handle A pointer to a variable where the created engine plugin handle will be stored. The handle is
 *                    used for subsequent operations on the engine plugin.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note The caller is responsible for ensuring that the handle is destroyed properly to avoid resource leaks.
 *
 * @note When this function returns an error status and `handle` is non-null, `*handle` is set to
 *       `NULL` and no handle remains allocated; hipDNN does not call `hipdnnEnginePluginDestroy()`
 *       after a failed call.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginCreate(hipdnnEnginePluginHandle_t* handle);

/**
 * @brief Destroys an engine plugin handle and releases associated resources.
 *
 * @param[in] handle An engine plugin handle to be destroyed.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note The handle becomes invalid and is freed even when this function returns an error status
 *       (for a non-null `handle`); hipDNN does not retry `hipdnnEnginePluginDestroy()` after a
 *       failed call.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginDestroy(hipdnnEnginePluginHandle_t handle);

/**
 * @brief Sets the HIP stream for the specified engine plugin handle.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] stream A HIP stream to be associated with the engine plugin handle.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note The caller must ensure that the provided stream remains valid for the duration of operations performed
 *       using the engine plugin handle.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginSetStream(hipdnnEnginePluginHandle_t handle, hipStream_t stream);

/**
 * @brief Retrieves the IDs of the applicable engines for a given operation graph.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] op_graph A pointer to a structure where the serialized `Graph` from `graph.fbs` is stored.
 * @param[out] engine_ids A pointer to an array where the IDs of the applicable engines will be stored. The array
 *                        must have a size of at least `max_engines`.
 * @param[in] max_engines The maximum number of engine IDs that can be stored in the `engine_ids` array.
 * @param[out] num_engines A pointer to a variable where the total number of applicable engines will be stored.
 *                         This value may exceed `max_engines` if more engines are applicable than the array can
 *                         accommodate.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note A plugin declines a graph for an engine by leaving that engine's ID out of the result and returning
 *       `HIPDNN_PLUGIN_STATUS_SUCCESS`; this is the supported way to decline. On the heuristic path an error
 *       status makes the host log a warning and skip this plugin for the graph; when a caller pins one of this
 *       plugin's engines, the host asks only this plugin and its error is returned to that caller. With the SDK's
 *       engine manager, a `std::exception` thrown from an engine's `isApplicable` is skipped with a warning for
 *       that engine; any other exception type ends this plugin's query and the host skips the plugin.
 * @note The caller is responsible for ensuring that the `engine_ids` array is large enough to hold up to
 *       `max_engines` IDs. If the number of applicable engines exceeds `max_engines`, only the first
 *       `max_engines` IDs will be returned, and the total count will be stored in `num_engines`.
 *       The function can be called with `max_engines = 0` (in this case `engine_ids` may be `NULL`)
 *       to retrieve the total count of applicable engines without returning their IDs.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetApplicableEngineIds(hipdnnEnginePluginHandle_t handle,
                                             const hipdnnPluginConstData_t* op_graph,
                                             int64_t* engine_ids,
                                             uint32_t max_engines,
                                             uint32_t* num_engines);

/**
 * @brief Retrieves the details of a specific engine using its ID and the operation graph.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] engine_id The ID of the engine whose details are to be retrieved.
 * @param[in] op_graph A pointer to a structure where the serialized `Graph` from `graph.fbs` is stored.
 * @param[in,out] engine_details A pointer to a structure where the serialized `EngineDetails` from
 *                               `engine_details.fbs` will be stored.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note The caller provides the `engine_details` structure, and this function fills in its `ptr`
 *       and `size` with memory it allocates for the serialized `EngineDetails`. The plugin owns
 *       that memory. On success, `engine_details` must hold a non-null `ptr` and a non-zero `size`,
 *       or hipDNN reports a plugin error. When `ptr` and `size` are valid, hipDNN calls
 *       hipdnnEnginePluginDestroyEngineDetails() once to free the memory allocated by this
 *       function, passing the same `handle` and the `engine_details` this call filled in. The
 *       memory must remain valid until then. If `ptr` is non-null but `size` is zero, hipDNN does
 *       not call hipdnnEnginePluginDestroyEngineDetails() for that structure.
 *
 * @note The optional `name` field of `EngineDetails` records the engine's name but never confers
 *       one: `EngineDetails` exists only once a graph does, so a name carried there cannot be
 *       validated when the plugin loads. Report the name through hipdnnEnginePluginGetEngineName
 *       instead; filling in this field alone is reported as a plugin defect and ignored.
 *
 * @note When this function returns an error status, the plugin must ensure that no memory it
 *       allocated for `engine_details` remains allocated. hipDNN does not call
 *       hipdnnEnginePluginDestroyEngineDetails() after a failed call.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetEngineDetails(hipdnnEnginePluginHandle_t handle,
                                       int64_t engine_id,
                                       const hipdnnPluginConstData_t* op_graph,
                                       hipdnnPluginConstData_t* engine_details);

/**
 * @brief Optional matched-catalog enumeration (engine plugin API 1.5.0).
 *
 * Explicit knob settings in engine_config restrict the catalog. offset is zero-based and
 * must not exceed total_count; limit must be in [1, 10000]. Candidate order is stable and
 * independent of ranking; candidate ids are non-empty and unique. An absent export or
 * NOT_APPLICABLE means unsupported, not empty.
 * Free a successful response with DestroyEngineDetails.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginEnumerateCandidates(hipdnnEnginePluginHandle_t handle,
                                          const hipdnnPluginConstData_t* engine_config,
                                          const hipdnnPluginConstData_t* op_graph,
                                          uint64_t offset,
                                          uint64_t limit,
                                          hipdnnPluginConstData_t* engine_details);

/**
 * @brief Describes or evaluates an engine UHD prediction (engine API 1.5.0).
 *
 * ENGINE predicts execution with tuning off; CONFIGURATION returns complete knob settings
 * for one configuration. Neither may benchmark, tune, or run GPU work, and a missing
 * prediction never changes applicability. The output `metric` is always
 * engine_config.ranking_metric (empty = "tflops"; RFC 0019 §11.4); an engine with no
 * model for it reports UNAVAILABLE. An unregistered metric is BAD_PARAM.
 *
 * @param[in] evaluate Zero for description only, one to evaluate the prediction.
 * @param[out] prediction Serialized EnginePrediction, freed with
 * hipdnnEnginePluginDestroyEngineDetails; left empty on failure.
 * @return SUCCESS with an AVAILABLE, UNAVAILABLE, or INVALID prediction, or an error.
 * An absent export or NOT_APPLICABLE means unsupported.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetPrediction(hipdnnEnginePluginHandle_t handle,
                                    const hipdnnPluginConstData_t* engine_config,
                                    const hipdnnPluginConstData_t* op_graph,
                                    hipdnnEnginePredictionKind_t kind,
                                    int32_t evaluate,
                                    hipdnnPluginConstData_t* prediction);

/**
 * @brief Destroys the `engine_details` object and releases the associated resources.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in,out] engine_details A pointer to a structure where the serialized `EngineDetails` from
 *                               `engine_details.fbs` is stored.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note hipDNN calls this function once for each successful hipdnnEnginePluginGetEngineDetails()
 *       call that returned a non-null `ptr` and a non-zero `size`, passing the structure that call
 *       filled in. This function must free that memory, and hipDNN does not use it afterwards.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginDestroyEngineDetails(hipdnnEnginePluginHandle_t handle,
                                           hipdnnPluginConstData_t* engine_details);

/**
 * @brief Retrieves the required workspace size for a specific engine configuration and an operation graph.
 *
 * The returned size MUST be at least the workspace of any execution context this plugin creates
 * from the same engine configuration and operation graph. hipDNN filters by this value before it
 * creates an execution context (deselect_workspace_greater_than()). When a workspace limit is
 * set, hipDNN rejects a context its call creates over the limit; otherwise it rejects nothing
 * and logs a WARN when WARN logging is enabled.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] engine_config A pointer to a structure where the serialized `EngineConfig` from `engine_config.fbs`
 *                          is stored.
 * @param[in] op_graph A pointer to a structure where the serialized `Graph` from `graph.fbs` is stored.
 * @param[out] workspace_size A pointer to a variable where the required workspace size (in bytes) will be stored.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetWorkspaceSize(hipdnnEnginePluginHandle_t handle,
                                       const hipdnnPluginConstData_t* engine_config,
                                       const hipdnnPluginConstData_t* op_graph,
                                       size_t* workspace_size);

/**
 * @brief Creates an execution context for a specific engine configuration and an operation graph.
 *
 * An engine that chooses its own kernel here ranks its catalog by
 * engine_config.ranking_metric (empty = "tflops"), within any explicit knob settings.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] engine_config A pointer to a structure where the serialized `EngineConfig` from
 *                          `engine_config.fbs` is stored.
 * @param[in] op_graph A pointer to a structure where the serialized `Graph` from `graph.fbs` is stored.
 * @param[out] execution_context A pointer to a variable where the created execution context will be stored.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note An engine that accepted the graph at applicability must be able to create an execution context for it;
 *       every non-success status here is a failure of the plan, and `HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE` has no
 *       special meaning at this entry point. The frontend's default plan build tolerates such a failure by logging
 *       a warning and trying the other ranked engines, but that is a safety net for a plugin bug, not a way to
 *       decline: an engine that cannot serve a graph declines it at applicability.
 *
 * @note After calling this function, the engine configuration and the operation graph are no longer needed, as
 *       the execution context stores all the required information internally. Internal resources are allocated
 *       for the execution context, and the user is responsible for releasing these resources by calling
 *       `hipdnnEnginePluginDestroyExecutionContext()` when the execution context is no longer needed.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginCreateExecutionContext(
        hipdnnEnginePluginHandle_t handle,
        const hipdnnPluginConstData_t* engine_config,
        const hipdnnPluginConstData_t* op_graph,
        hipdnnEnginePluginExecutionContext_t* execution_context);

/**
 * @brief Destroys an execution context and releases the associated resources.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] execution_context The execution context to be destroyed.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note The execution context becomes invalid after this function is called.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginDestroyExecutionContext(
        hipdnnEnginePluginHandle_t handle, hipdnnEnginePluginExecutionContext_t execution_context);

/**
 * @brief Serializes an execution context into plugin-owned opaque bytes.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] execution_context The execution context to serialize.
 * @param[in,out] serialized_context A pointer to a structure where the plugin-specific serialized execution
 *                                  context bytes will be stored.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note This function is optional. Plugins that do not export it do not support compiled execution plan
 *       serialization.
 * @note The serialized bytes are plugin-specific and are treated as opaque by hipDNN.
 * @note The caller provides the `serialized_context` structure, and this function fills in its
 *       `ptr` and `size` with memory it allocates for the serialized execution context. The plugin
 *       owns that memory. On success, `serialized_context` must hold a non-null `ptr` and a
 *       non-zero `size`, or hipDNN reports a plugin error. When `ptr` and `size` are valid, hipDNN
 *       copies the bytes. In either case hipDNN calls
 *       hipdnnEnginePluginDestroySerializedExecutionContext() once to free the memory allocated by
 *       this function, passing the same `handle` and the `serialized_context` this call filled in.
 *       The memory must remain valid until then.
 * @note When this function returns an error status, the plugin must ensure that no memory it
 *       allocated for `serialized_context` remains allocated. hipDNN does not call
 *       hipdnnEnginePluginDestroySerializedExecutionContext() after a failed call.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginSerializeExecutionContext(
        hipdnnEnginePluginHandle_t handle,
        hipdnnEnginePluginExecutionContext_t execution_context,
        hipdnnPluginConstData_t* serialized_context);

/**
 * @brief Destroys plugin-owned serialized execution context bytes.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in,out] serialized_context A pointer to the serialized execution context bytes returned by
 *                                  hipdnnEnginePluginSerializeExecutionContext().
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note This function is optional. Plugins that export hipdnnEnginePluginSerializeExecutionContext must also
 *       export this function.
 * @note hipDNN calls this function once after each successful
 *       hipdnnEnginePluginSerializeExecutionContext() call, passing the structure exactly as that
 *       call filled it in (including a null `ptr` or a zero `size`). This function must free any
 *       memory allocated for this structure, and hipDNN does not use it afterwards.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginDestroySerializedExecutionContext(
        hipdnnEnginePluginHandle_t handle, hipdnnPluginConstData_t* serialized_context);

/**
 * @brief Creates an execution context from plugin-specific serialized bytes.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] serialized_context A pointer to the plugin-specific serialized execution context bytes.
 * @param[out] execution_context A pointer to a variable where the created execution context will be stored.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 *
 * @note This function is optional. Plugins that export hipdnnEnginePluginSerializeExecutionContext must also
 *       export this function.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginCreateExecutionContextFromSerialized(
        hipdnnEnginePluginHandle_t handle,
        const hipdnnPluginConstData_t* serialized_context,
        hipdnnEnginePluginExecutionContext_t* execution_context);

/**
 * @brief Retrieves the required workspace size for a given execution context.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] execution_context The execution context that encapsulates the operation graph and the engine
 *                             configuration.
 * @param[out] workspace_size A pointer to a variable where the required workspace size (in bytes) will be stored.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetWorkspaceSizeFromExecutionContext(
        hipdnnEnginePluginHandle_t handle,
        hipdnnEnginePluginExecutionContext_t execution_context,
        size_t* workspace_size);

/**
 * @brief Executes an operation graph using a specified execution context.
 *
 * @param[in] handle The engine plugin handle.
 * @param[in] execution_context The execution context that encapsulates the operation graph and the engine
 *                              configuration to be executed.
 * @param[in] workspace A pointer to the workspace memory allocated by the user. The workspace must be large
 *                      enough to meet the requirements of the operation graph.
 * @param[in] device_buffers A pointer to an array of device buffers.
 * @param[in] num_device_buffers The number of device buffers provided in the `device_buffers` array.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the operation.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginExecuteOpGraph(hipdnnEnginePluginHandle_t handle,
                                     hipdnnEnginePluginExecutionContext_t execution_context,
                                     void* workspace,
                                     const hipdnnPluginDeviceBuffer_t* device_buffers,
                                     uint32_t num_device_buffers);

/**
 * @brief Optional override-aware execute entry point for engine plugins.
 *
 * The host selects this entry only when the plugin reports a new enough API
 * version and exports this symbol. If either requirement is missing, the
 * plugin is ineligible for override execution. A plugin that exports this
 * symbol but cannot support overrides for a particular graph should reject
 * that graph during applicability; the execute implementation may then be an
 * empty stub.
 *
 * @param[in] handle             The engine plugin handle.
 * @param[in] execution_context  Execution context produced for this engine
 *                               configuration.
 * @param[in] workspace          User-provided workspace memory; may be NULL
 *                               when the workspace size is zero.
 * @param[in] device_buffers     Tensor unique-id-keyed device pointer table
 *                               (same layout as the existing execute entry).
 * @param[in] num_device_buffers Number of entries in `device_buffers`.
 * @param[in] num_overrides      Number of tensor unique-ids in the override
 *                               selectors. The current host dispatches empty
 *                               override sets through the existing execute
 *                               entry instead of this function.
 * @param[in] override_unique_ids Pointer to an array of length `num_overrides`
 *                                identifying which graph tensors carry an
 *                                override. Each unique id must also appear in
 *                                `device_buffers`.
 * @param[in] override_lengths   Pointer to an array of length `num_overrides`
 *                                holding the rank (number of dimensions) of
 *                                each override tensor's shape and stride
 *                                vectors.
 * @param[in] override_shapes    Pointer to an array of length `num_overrides`
 *                                where the i-th entry points to a buffer of
 *                                `override_lengths[i]` int64 values: the
 *                                runtime shape for the i-th override tensor.
 * @param[in] override_strides   Pointer to an array of length `num_overrides`
 *                                where the i-th entry points to a buffer of
 *                                `override_lengths[i]` int64 values: the
 *                                runtime strides for the i-th override tensor.
 *
 * @return A value of type `hipdnnPluginStatus_t` indicating the status of the
 *         operation.
 *
 * @note **Pointer-lifetime invariant.** All pointers passed via
 *       `override_unique_ids`, `override_lengths`, `override_shapes`,
 *       `override_strides`, and the inner per-tensor buffers reachable
 *       through them are owned by the host and are valid only for the
 *       duration of this call. Plugins must not retain any of these pointers
 *       past return; copy any data that must outlive the call. This matches
 *       the lifetime of `device_buffers` for the existing execute entry.
 *
 * @note The host resolves this symbol through the loader's optional-symbol
 *       mechanism for backward compatibility with pre-1.1 plugins.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginExecuteOpGraphWithOverrides(
        hipdnnEnginePluginHandle_t handle,
        hipdnnEnginePluginExecutionContext_t execution_context,
        void* workspace,
        const hipdnnPluginDeviceBuffer_t* device_buffers,
        uint32_t num_device_buffers,
        uint32_t num_overrides,
        const int64_t* override_unique_ids,
        const uint32_t* override_lengths,
        const int64_t* const* override_shapes,
        const int64_t* const* override_strides);

/**
 * @brief Retrieves the human-readable name of a specific engine.
 *
 * Introduced in engine plugin API 1.4.0 and optional: the host keys off symbol
 * export alone, ignoring the API version the plugin reports. A plugin that does
 * not export it, or that answers HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, has its
 * engines named by the host instead. Any other non-success status is a defect
 * rather than a way to decline, and costs that engine its place: the host drops
 * it from enumeration, routing and dispatch, while the rest of the plugin loads.
 *
 * The host resolves a name from this entry point, then the built-in registry in
 * EngineNames.hpp, then a hexadecimal rendering of the engine ID. Implementing
 * this entry point is the only way a plugin can name its own engines. See
 * "Engine names" in docs/user-guides/how-to/develop-plugins.rst.
 *
 * The name is a key, not just a display label: the engine ID must equal its hash,
 * engineNameToId(name) == engine_id, using the FNV-1a definition in
 * EngineNames.hpp. Deriving both from HIPDNN_REGISTER_ENGINE satisfies this by
 * construction. The host verifies it at load time and drops any engine that
 * fails, logging an error; the rest of the plugin still loads. An engine whose ID
 * an earlier plugin already provides is likewise dropped, which together with the
 * hash rule makes names unique across loaded plugins.
 *
 * @param[in] engine_id Engine ID (must come from hipdnnEnginePluginGetAllEngineIds).
 * @param[out] name Receives a NUL-terminated string owned by the plugin. Must
 *                  remain valid for the lifetime of the loaded library. On any
 *                  status other than HIPDNN_PLUGIN_STATUS_SUCCESS the value is
 *                  unspecified and the host must not read it. NULL or empty
 *                  alongside SUCCESS leaves the engine unnamed, exactly as
 *                  HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE would.
 * @return HIPDNN_PLUGIN_STATUS_SUCCESS on success;
 *         HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE if this plugin supplies no name for
 *         engine_id — the generated default for containers that do not implement
 *         getEngineName, and the answer to give for an engine_id the plugin does
 *         not recognise, since it is the only penalty-free decline;
 *         HIPDNN_PLUGIN_STATUS_BAD_PARAM if name is NULL. The host never passes
 *         NULL, so reaching this is a defect and costs the engine its place.
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetEngineName(int64_t engine_id, const char** name);

/**
 * @brief Reports the revisions of one engine's code (optional, engine plugin API 1.8.0).
 *
 * Introduced in engine plugin API 1.8.0 (hipdnn_plugin_sdk 1.3.0).
 *
 * hipDNN keys cached results on these (RFC 0026 §7.1, §7.4): a selection record or tuning
 * result for an engine is not reused once its revisions change. Two strings, because they
 * invalidate different results:
 *
 * - `selector_revision` changes whenever which kernel or configuration the engine would pick
 *   for a graph can change: its descriptors, knobs, kernel catalog, matchers, dispatch, and the
 *   heuristic models it ranks its own configurations with. A heuristic model result for the
 *   engine is invalid once it changes.
 * - `codegen_revision` changes whenever the code the engine runs can change for the same
 *   choice, such as a compiler rebuild of its kernels. A measured timing (autotune) is invalid
 *   once either string changes.
 *
 * An engine that hands its work to another library (for example a wrapper over MIOpen or
 * hipBLASLt) must fold that library's runtime identity (its build ID or version) into both
 * strings, since upgrading the library under an unchanged plugin can change both.
 *
 * The host queries this lazily, at most once per admitted engine when first needed to key
 * cached results, from any thread while the plugin is loaded. The implementation must be
 * thread-safe and perform host-only work (no GPU context initialization, device queries, or
 * stream synchronization). A plugin without this export, or one that declines an engine, has
 * that engine's revisions taken from the plugin library's build ID (or PE TimeDateStamp/age on
 * Windows), else its SHA-256: safe, but every rebuild of the plugin then invalidates all of its
 * results.
 *
 * @param[in] engine_id Engine ID (must come from hipdnnEnginePluginGetAllEngineIds).
 * @param[out] selector_revision Receives a non-empty NUL-terminated string owned by the
 *                               plugin, valid for the lifetime of the loaded library.
 * @param[out] codegen_revision Same, for the codegen revision.
 * @return HIPDNN_PLUGIN_STATUS_SUCCESS with both strings set and non-empty;
 *         HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE if the plugin reports no revisions for
 *         engine_id (the generated default for containers that do not implement
 *         getEngineRevisions); HIPDNN_PLUGIN_STATUS_BAD_PARAM if an output pointer is NULL.
 *         On any status other than SUCCESS the outputs are unspecified and the host must not
 *         read them; SUCCESS with a NULL or empty string is treated as NOT_APPLICABLE.
 * @since 1.3.0
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnEnginePluginGetEngineRevisions(int64_t engine_id,
                                         const char** selector_revision,
                                         const char** codegen_revision);

/** @} */ // End of EnginePluginFunctions group

#ifdef __cplusplus
}
#endif
// NOLINTEND
