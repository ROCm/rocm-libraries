// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file hipdnn_backend.h
 * @brief hipDNN Backend C API
 *
 * This file defines the public C API for hipDNN backend operations.
 * The backend provides handle management, descriptor operations, and
 * execution of computational graphs.
 *
 * @section backend_usage Basic Usage
 *
 * 1. Create a handle:
 *    @code{.c}
 *    hipdnnHandle_t handle;
 *    hipdnnCreate(&handle);
 *    @endcode
 *
 * 2. Create and configure descriptors:
 *    @code{.c}
 *    hipdnnBackendDescriptor_t graphDesc;
 *    hipdnnBackendCreateAndDeserializeGraph_ext(&graphDesc, serializedGraph, size);
 *    @endcode
 *
 * 3. Execute operations:
 *    @code{.c}
 *    hipdnnBackendExecute(handle, executionPlan, variantPack);
 *    @endcode
 *
 * 4. Clean up:
 *    @code{.c}
 *    hipdnnBackendDestroyDescriptor(graphDesc);
 *    hipdnnDestroy(handle);
 *    @endcode
 *
 * @see hipdnn_frontend.hpp for the C++ frontend API
 */

#pragma once

#include <hip/hip_runtime_api.h>

// Cmake Generated export header.
#include "hipdnn_backend_export.h"

#include "HipdnnBackendAttributeName.h"
#include "HipdnnBackendAttributeType.h"
#include "HipdnnBackendBehaviorNote.h"
#include "HipdnnBackendCacheReport.h"
#include "HipdnnBackendCallbackTypes.h"
#include "HipdnnBackendDescriptorType.h"
#include "HipdnnBackendHeuristicType.h"
#include "HipdnnBackendLimits.h"
#include "HipdnnBackendNumericalNote.h"
#include "HipdnnBackendPluginLoadingMode.h"
#include "HipdnnBackendPluginUnloadingMode.h"
#include "HipdnnConvolutionMode.h"
#include "HipdnnDataType.h"
#include "HipdnnMoeGroupedMatmulMode.h"
#include "HipdnnPaddingMode.h"
#include "HipdnnReduceTensorOp.h"
#include "HipdnnResampleMode.h"
#include "HipdnnStatus.h"

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/*!
* @brief Creates the hipdnnHandle_t type
*/
typedef struct hipdnnHandle* hipdnnHandle_t;

/*!
* @brief Creates the hipdnnBackendDescriptor_t type
*/
typedef struct HipdnnBackendDescriptor* hipdnnBackendDescriptor_t;

/*! @brief Creates a hipdnnHandle_t
 *
 * @param [in] handle        An instance of hipdnnHandle_t
 *
 * @retval HIPDNN_STATUS_SUCCESS            The creation was successful
 * @retval HIPDNN_STATUS_BAD_PARAM          The descriptor is not a valid (NULL) descriptor.
 * @retval HIPDNN_STATUS_ALLOC_FAILED       The memory allocation failed when creating handle object.
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnCreate(hipdnnHandle_t* handle);

/*! @brief Destroyes hipdnnHandle_t
 *
 * @param [in] handle        An instance of hipdnnHandle_t
 *
 * On Linux, a handle destroyed after process exit has begun (for example by the destructor of an
 * object with static storage duration) is not released and the call returns
 * HIPDNN_STATUS_SUCCESS, so that it never calls into plugins whose static objects are already
 * destroyed. On Windows the backend's exit handler runs when the backend DLL detaches, after the
 * caller's static destructors, so such a call releases the handle normally while the plugins are
 * still loaded.
 *
 * @retval HIPDNN_STATUS_BAD_PARAM          The descriptor is not a valid (NULL) descriptor.
 * @retval HIPDNN_STATUS_SUCCESS            The destruction was successful
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnDestroy(hipdnnHandle_t handle);

/*! @brief Sets the stream for the hipdnnHandle_t
 *
 * @param [in] handle        An instance of hipdnnHandle_t
 * @param [in] streamId      The stream to be set
 *
 * @retval HIPDNN_STATUS_BAD_PARAM                  invalid (NULL) handle.
 * @retval HIPDNN_STATUS_SUCCESS                    The creation was successful
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetStream(hipdnnHandle_t handle, hipStream_t streamId);

/**
 * @brief Retrieves the HIP stream associated with the specified hipDNN handle.
 *
 * @param[in] handle The hipDNN handle whose associated stream is to be retrieved.
 * @param[out] streamId Pointer to a hipStream_t where the associated stream ID
 *                      will be stored upon successful execution.
 *
 * @retval HIPDNN_STATUS_BAD_PARAM                  invalid (NULL) handle.
 * @retval HIPDNN_STATUS_SUCCESS                    The creation was successful
 *
 * @note
 * - The handle must be valid and initialized before calling this function.
 * - The streamId pointer must not be null.
 * - This function uses a try-catch mechanism to handle exceptions internally.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetStream(hipdnnHandle_t handle, hipStream_t* streamId);

/*! @brief Creates a backend descriptor
 *
 * Allocates memory for a given descriptorType at the location pointed
 * by the descriptor
 *
 * @param [in]   descriptorType   One among the enumerated hipdnnBackendDescriptor_t
 * @param [out]  descriptor       Pointer to a descriptor
 *
 * @retval  HIPDNN_STATUS_SUCCESS            The creation was successful
 * @retval  HIPDNN_STATUS_NOT_SUPPORTED       Creating a descriptor of a given type is not supported.
 * @retval  HIPDNN_STATUS_ALLOC_FAILED        The memory allocation failed.
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCreateDescriptor(
    hipdnnBackendDescriptorType_t descriptorType, hipdnnBackendDescriptor_t* descriptor);

/*! @brief Destroys an instance of hipdnnBackendDescriptor_t
 *
 * Destroys instances of hipdnnBackendDescriptor_t that were previously created using
 * hipdnnBackendCreateDescriptor(). The value pointed by the descriptor will be undefined after the
 * memory is free and done.
 *
 * **Undefined Behavior** if the descriptor was altered between the 'Create' and 'Destroy
 * Descriptor'
 *
 * @param  [in]  descriptor  Instance of hipdnnBackendDescriptor_t previously created by
 *                           hipdnnBackendCreateDescriptor()
 *
 * On Linux, a descriptor destroyed after process exit has begun is not released and the call
 * returns HIPDNN_STATUS_SUCCESS. On Windows the backend's exit handler runs when the backend DLL
 * detaches, after the caller's static destructors, so such a call releases the descriptor
 * normally while the plugins are still loaded.
 *
 * @retval  HIPDNN_STATUS_SUCCESS       The memory was destroyed successfully
 * @retval  HIPDNN_STATUS_ALLOC_FAILED   The destruction of memory failed.
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendDestroyDescriptor(hipdnnBackendDescriptor_t descriptor);

/*! @brief Executes a graph
 *
 * Executes the given engine_configuration_plan on the variantPack and the finalized executionPlan
 * on the data. The data and the working space are encapsulated in the variantPack.
 *
 * The plan may run on any handle whose stream is on the device the plan was finalized or
 * deserialized for; a handle on another device is rejected with HIPDNN_STATUS_BAD_PARAM, even
 * when both devices have the same properties. To run the plan on another device, serialize it
 * and deserialize it with a handle on that device (see
 * hipdnnBackendCreateAndDeserializeExecutionPlan_ext()).
 *
 * @param  [in]  handle              An instance of hipdnnHandle_t
 * @param  [in]  executionPlan       Descriptor of the finalized executionPlan
 * @param  [in]  variantPack         Descriptor of the finalized variantPack consisting of:
 *                                   * Data pointer for each non-virtual pointer of the operation set in
 *                                     the execution plan.
 *                                   * Pointer to user-allocated workspace in global memory at least as
 *                                     large as the size queried
 *
 * @retval  HIPDNN_STATUS_SUCCESS               The executionPlan was executed successfully
 * @retval  HIPDNN_STATUS_BAD_PARAM             An incorrect or inconsistent value is encountered. For example, a required data pointer is invalid, or the handle's stream is on a different device than the executionPlan.
 * @retval  HIPDNN_STATUS_INTERNAL_ERROR        Some internal errors were encountered, for example the device of the handle's stream could not be queried.
 * @retval  HIPDNN_STATUS_EXECUTION_FAILED      An error was encountered executing the plan with the variantPack.
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendExecute(hipdnnHandle_t handle,
                                                          hipdnnBackendDescriptor_t executionPlan,
                                                          hipdnnBackendDescriptor_t variantPack);

/*! @brief Finalizes a backend descriptor
*
* Finalizes the memory pointed to by the descriptor. The type of finalization is done depending on
* the descriptor_type argument with which the descriptor was created using
* hipdnnBackendCreateDescriptor() or initialized using hipdnnBackendInitialize().
*
* @note An engine descriptor validates its graph and engine applicability here, but loads
* plugin metadata lazily. The first engine-name, knob-info, behavior-note, or numerical-note
* attribute query fetches and validates EngineDetails, including count-only queries. Successful
* finalization does not guarantee that metadata retrieval will succeed; callers requiring eager
* metadata validation should issue such a query after finalization.
*
* @param  [in]  descriptor  Instance of hipdnnBackendDescriptor_t to finalize
*
* @retval  HIPDNN_STATUS_SUCCESS           The descriptor was finalized successfully
* @retval  HIPDNN_STATUS_BAD_PARAM         Invalid descriptor attribute values or combination thereof is encountered.
* @retval  HIPDNN_STATUS_NOT_SUPPORTED     Descriptor attribute values or combinations therefore not supported by the current version of hipDNN are encountered.
* @retval  HIPDNN_STATUS_INTERNAL_ERROR    Some internal errors are encountered.

*/
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendFinalize(hipdnnBackendDescriptor_t descriptor);

/*! @brief Retrieves backend descriptor's attribute
 *
 * This function retrieves the values of an attribute of a descriptor. attributeName is the name of
 * the attribute whose value is requested. attributeType is the type of attribute.
 * requestedElementCount is the number of elements to be potentially retrieved. The number of
 * elements for the requested attribute is stored in elementCount. The retrieved values are stored
 * in arrayOfElements. When the attribute is expected to have a single value, arrayOfElements can be
 * pointer to the output value. This function will return HIPDNN_STATUS_NOT_INTIALIZED if the
 * descriptor has not been successfully finalized using hipdnnBackendFinalize()
 *
 * @note Engine-name, knob-info, behavior-note, and numerical-note queries lazily fetch plugin
 * EngineDetails. Retrieval or validation errors are reported by this call, not engine
 * finalization. A failed metadata load publishes no partial result and can be retried by a later
 * attribute query.
 *
 * @param  [in]   descriptor               Instance of hipdnnBackendDescriptor_t whose attribute to
 *                                         retrieve
 * @param  [in]   attributeName            The name of the attribute being get from the descriptor
 * @param  [in]   attributeType            The type of attribute
 * @param  [in]   requestedElementCount    Number of elements to output to arrayOfElements. Must not
 *                                         be negative
 * @param  [out]  elementCount             Output pointer for the number of elements the descriptor
 *                                         attribute has. Note that hipdnnBackendGetAttribute() will
 *                                         only write the least of this and requestedElementCount
 *                                         elements to arrayOfElements
 * @param  [out]  arrayOfElements          Array of elements of the datatype of the attributeType. The
 *                                         data type of the attributeType is listed in the mapping
 *                                         table of hipdnnBackendAttributeType_t
 *
 * @retval  HIPDNN_STATUS_SUCCESS           The attributeName was retrieved from the descriptor successfully
 * @retval  HIPDNN_STATUS_BAD_PARAM         One or more invalid or inconsistent argument values were encountered. Some examples include:
 *                                              attributeName is not a valid attribute for the descriptor.
 *                                              attributeType is not one of the valid types for the attribute.
 *                                              requestedElementCount is negative.
 * @retval  HIPDNN_STATUS_PLUGIN_ERROR      An engine plugin failed to provide valid metadata.
 * @retval  HIPDNN_STATUS_NOT_INITIALIZED   The descriptor has not been successfully finalized using hipdnnBackendFinalize().
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetAttribute(hipdnnBackendDescriptor_t descriptor,
                              hipdnnBackendAttributeName_t attributeName,
                              hipdnnBackendAttributeType_t attributeType,
                              int64_t requestedElementCount,
                              int64_t* elementCount,
                              void* arrayOfElements);

/*! @brief Sets an attribute of a descriptor
 *
 * This function sets an attribute of a descriptor to values provided as a pointer. descriptor is the descriptor to be set.
 * attributeName is the name of the attribute to be set. attributeType is the type of attribute.
 * The value to which the attribute is set, is pointed by the arrayOfElements. The number of elements is given by elementCount.
 * This function will return HIPDNN_STATUS_NOT_INITIALIZED if the descriptor is already successfully finalized using hipdnnBackendFinalize().
 *
 * @param  [in]  descriptor         Instance of hipdnnBackendDescriptor_t whose attribute is being set
 * @param  [in]  attributeName      The name of the attribute being set on the descriptor
 * @param  [in]  attributeType      The type of attribute
 * @param  [in]  elementCount       Number of elements being set
 * @param  [in]  arrayOfElements    The starting location for an array from where to read the values
 *                                  from. The elements of the array are expected to be of the datatype
 *                                  of the attributeType. The datatype of the attributeType is listed
 *                                  in the mapping table of hipdnnBackendAttributeType_t.
 *
 * @retval  HIPDNN_STATUS_SUCCESS           The attributeName was set to the descriptor
 * @retval  HIPDNN_STATUS_NOT_INITIALIZED   The backend descriptor pointed to by the descriptor is already in the finalized state.
 * @retval  HIPDNN_STATUS_BAD_PARAM         The function is called with arguments that correspond to invalid values. Some examples include:
 *                                              attributeName is not a settable attribute of descriptor.
 *                                              attributeType is incorrect for this attributeName.
 *                                              elementCount value is unexpected, for example negative.
 *                                              arrayOfElements contains values invalid for the attributeType.
 * @retval  HIPDNN_STATUS_NOT_SUPPORTED     The values to which the attributes are being set are not supported by the current version of hipDNN.
 *
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendSetAttribute(hipdnnBackendDescriptor_t descriptor,
                              hipdnnBackendAttributeName_t attributeName,
                              hipdnnBackendAttributeType_t attributeType,
                              int64_t elementCount,
                              const void* arrayOfElements);

/**
 * @brief Converts the hipDNN status code to a NULL terminated static string.
 *
 * This function takes a hipdnnStatus_t status code and returns a pointer to a
 * static, NULL-terminated string describing the error or status.
 *
 * @param status The hipDNN status code to convert.
 * @return A pointer to a static, NULL-terminated string describing the status.
 */
HIPDNN_BACKEND_EXPORT const char* hipdnnGetErrorString(hipdnnStatus_t status);

/**
 * @brief Retrieves the last error message for the calling thread.
 *
 * This function copies the last error message associated with the calling thread into the provided
 * message buffer, up to max_size bytes (including the null terminator).
 * Note the max size for an error message is HIPDNN_ERROR_STRING_MAX_LENGTH characters.
 *
 * After retrieving the error message, this function clears the internal error state.
 * Use hipdnnPeekLastErrorString_ext() if you need to retrieve the error without clearing it.
 *
 * @param[out] message   Pointer to a character buffer where the error message will be copied.
 * @param[in]  maxSize   Maximum number of bytes to copy, including the null terminator.
 */
HIPDNN_BACKEND_EXPORT void hipdnnGetLastErrorString(char* message, size_t maxSize);

/*
 **************************************************************************************************
 *
 *  Extension API Below
 *
 **************************************************************************************************
 */

/**
 * @brief Retrieves the last error message for the calling thread without clearing it.
 *
 * This function copies the last error message associated with the calling thread into the provided
 * message buffer, up to max_size bytes (including the null terminator).
 * Note the max size for an error message is HIPDNN_ERROR_STRING_MAX_LENGTH characters.
 *
 * Unlike hipdnnGetLastErrorString(), this function does NOT clear the internal error state after
 * retrieval. This preserves the pre-existing behavior for cases where the error needs to be
 * queried multiple times.
 *
 * @param[out] message   Pointer to a character buffer where the error message will be copied.
 * @param[in]  maxSize   Maximum number of bytes to copy, including the null terminator.
 */
HIPDNN_BACKEND_EXPORT void hipdnnPeekLastErrorString_ext(char* message, size_t maxSize);

/*!
 * @brief Creates and deserializes a graph into a backend descriptor.
 *
 * This function creates a backend descriptor and deserializes a graph from a serialized byte array
 * into the descriptor. The serialized graph is provided as an input byte array, and the size of
 * the graph in bytes is specified. The created descriptor will encapsulate the deserialized graph.
 *
 * Container-aware: when @p serializedGraph is a graph-and-plan container blob (as produced by
 * hipdnnBackendGetSerializedBinaryGraphAndPlan_ext()), the embedded graph payload is extracted and
 * deserialized; any embedded execution plan is ignored on this path. A legacy bare-graph blob is
 * deserialized directly. The returned graph descriptor is unfinalized in both cases.
 *
 * IMPORTANT: Hipdnn expects that the serialized graph is sorted in topological order, has no cycles,
 * and is fully connected (no orphan nodes). Additionally, all tensors in the graph must have unique uids.
 *
 * @param [out] descriptor        Pointer to a backend descriptor where the deserialized graph will
 *                                be stored.
 * @param [in]  serializedGraph   Pointer to the serialized graph data in a byte array.
 * @param [in]  graphByteSize     Size of the serialized graph in bytes.
 *
 * @retval HIPDNN_STATUS_SUCCESS                The graph was successfully deserialized and stored in the descriptor.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  descriptor or serializedGraph is null.
 * @retval HIPDNN_STATUS_BAD_PARAM               graphByteSize is zero.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED           The graph requires a newer engine plugin API version than
 *                                               this build supports, or a node has a type that no backend
 *                                               descriptor implements.
 * @retval HIPDNN_STATUS_ALLOC_FAILED            Memory allocation for the descriptor or graph failed.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR          An internal error occurred during deserialization.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCreateAndDeserializeGraph_ext(
    hipdnnBackendDescriptor_t* descriptor, const uint8_t* serializedGraph, size_t graphByteSize);

/*!
 * @brief Retrieves the binary-serialized graph from an operation graph descriptor.
 *
 * Uses the standard two-call pattern: call first with @p serializedGraph set to @c nullptr to query
 * the required buffer size, then call again with a caller-allocated buffer to receive the data.
 * The descriptor must be of type HIPDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR. Finalization is not
 * required — if operations are set but the graph is not finalized, serialization builds from
 * operations directly. An empty operations list produces a valid (but empty) serialized graph.
 *
 * @param [in]  descriptor        An operation graph descriptor.
 * @param [in]  requestedByteSize Size of the caller-allocated buffer in bytes.
 *                                Ignored when @p serializedGraph is @c nullptr.
 * @param [out] graphByteSize     Pointer to receive the size of the serialized graph in bytes.
 *                                Always written on success.
 * @param [out] serializedGraph   Caller-allocated buffer to receive the serialized graph data,
 *                                or @c nullptr to query the required size only.
 *
 * @retval HIPDNN_STATUS_SUCCESS              The serialized graph was successfully retrieved,
 *                                            or the size query completed successfully.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  descriptor or graphByteSize is null.
 * @retval HIPDNN_STATUS_BAD_PARAM            The descriptor is not an operation graph descriptor.
 * @retval HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT  The requestedByteSize is smaller than the
 *                                                     serialized graph size.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR       An internal error occurred during serialization.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetSerializedBinaryGraph_ext(hipdnnBackendDescriptor_t descriptor,
                                              size_t requestedByteSize,
                                              size_t* graphByteSize,
                                              uint8_t* serializedGraph);

/*!
 * @brief Retrieves the JSON-serialized graph from an operation graph descriptor.
 *
 * Uses the standard two-call pattern: call first with @p serializedJsonGraph set to @c nullptr to
 * query the required buffer size, then call again with a caller-allocated buffer to receive the
 * data. The descriptor must be of type HIPDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR. An empty
 * operations list produces a valid (but empty) serialized JSON graph.
 *
 * @param [in]  descriptor          An operation graph descriptor.
 * @param [in]  requestedByteSize   Size of the caller-allocated buffer in bytes.
 *                                  Ignored when @p serializedJsonGraph is @c nullptr.
 * @param [out] graphByteSize       Pointer to receive the size of the JSON graph in bytes.
 *                                  The reported size includes the null terminator.
 *                                  Always written on success.
 * @param [out] serializedJsonGraph Caller-allocated buffer to receive the JSON graph data,
 *                                  or @c nullptr to query the required size only.
 *
 * @retval HIPDNN_STATUS_SUCCESS                   The JSON graph was successfully retrieved,
 *                                                 or the size query completed successfully.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER    descriptor or graphByteSize is null.
 * @retval HIPDNN_STATUS_BAD_PARAM                 The descriptor is not an operation graph
 *                                                 descriptor.
 * @retval HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT  The requestedByteSize is smaller than the
 *                                                     JSON graph size.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED            The graph contains a non-finite floating-point
 *                                                 value that JSON cannot represent.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR            An internal error occurred during serialization.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetSerializedJsonGraph_ext(hipdnnBackendDescriptor_t descriptor,
                                            size_t requestedByteSize,
                                            size_t* graphByteSize,
                                            char* serializedJsonGraph);

/*!
 * @brief Retrieves the serialized backend execution plan from a finalized execution plan.
 *
 * Uses the standard two-call pattern: call first with @p serializedPlan set to @c nullptr to query
 * the required buffer size, then call again with a caller-allocated buffer to receive the data.
 * The descriptor must be a finalized HIPDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR. The returned bytes
 * contain a hipDNN FlatBuffer envelope with routing metadata, plan tensor UIDs, and opaque
 * plugin-specific execution context bytes.
 *
 * A plan created by hipdnnBackendCreateAndDeserializeExecutionPlan_ext() is not serialized again:
 * the call returns the plan bytes it was deserialized from, unchanged, and does not call the
 * plugin. When those bytes came from a graph-and-plan container, only the embedded plan is
 * returned. The returned bytes keep their original envelope version, plugin payload and kernel,
 * so upgrading a plugin does not change them; build a new plan to pick up a newer kernel.
 *
 * @param [in]  descriptor        A finalized execution plan descriptor.
 * @param [in]  requestedByteSize Size of the caller-allocated buffer in bytes.
 *                                Ignored when @p serializedPlan is @c nullptr.
 * @param [out] planByteSize      Pointer to receive the size of the serialized plan in bytes.
 * @param [out] serializedPlan    Caller-allocated buffer to receive the serialized plan data,
 *                                or @c nullptr to query the required size only.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendGetSerializedExecutionPlan_ext(hipdnnBackendDescriptor_t descriptor,
                                                size_t requestedByteSize,
                                                size_t* planByteSize,
                                                uint8_t* serializedPlan);

/*!
 * @brief Creates and deserializes a backend execution plan descriptor.
 *
 * Container-aware: when @p serializedPlan is a graph-and-plan container blob (as produced by
 * hipdnnBackendGetSerializedBinaryGraphAndPlan_ext()), the embedded execution plan payload is
 * extracted and deserialized. A container that carries no execution plan is rejected with
 * HIPDNN_STATUS_BAD_PARAM. A bare execution-plan blob (as produced by
 * hipdnnBackendGetSerializedExecutionPlan_ext()) is deserialized directly. The returned execution
 * plan descriptor is finalized in both cases. It keeps a copy of the plan bytes, which can include
 * GPU code objects, for its lifetime; hipdnnBackendGetSerializedExecutionPlan_ext() returns them.
 *
 * The returned plan is bound to the device of @p handle's stream and executes only on handles
 * whose stream is on that device (see hipdnnBackendExecute()). To move a plan to another device,
 * deserialize the same bytes with a handle on that device.
 *
 * @param [in]  handle         A hipDNN handle used to access loaded engine plugins.
 * @param [out] descriptor     Pointer to the created execution plan descriptor.
 * @param [in]  serializedPlan Pointer to bytes produced by hipdnnBackendGetSerializedExecutionPlan_ext()
 *                             or hipdnnBackendGetSerializedBinaryGraphAndPlan_ext().
 * @param [in]  planByteSize   Size of @p serializedPlan in bytes.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendCreateAndDeserializeExecutionPlan_ext(hipdnnHandle_t handle,
                                                       hipdnnBackendDescriptor_t* descriptor,
                                                       const uint8_t* serializedPlan,
                                                       size_t planByteSize);

/*!
 * @brief Bitmask describing the payloads carried by a serialized binary blob.
 *
 * Returned through the @p contentFlags out-parameter of
 * hipdnnBackendGetSerializedBinaryContents_ext(). Values are combined with
 * bitwise OR; a blob that carries a graph and a plan reports
 * (HIPDNN_SERIALIZED_CONTENT_GRAPH | HIPDNN_SERIALIZED_CONTENT_EXECUTION_PLAN).
 */
typedef enum
{
    HIPDNN_SERIALIZED_CONTENT_GRAPH = 1,
    HIPDNN_SERIALIZED_CONTENT_EXECUTION_PLAN = 2
} hipdnnSerializedContentFlags_t;

/*!
 * @brief Serializes a graph together with an optional execution plan into a single binary blob.
 *
 * Frames the graph and (optionally) the execution plan into one self-contained
 * container blob. The graph is always written. When @p executionPlanDescriptor
 * is non-null its serialized execution plan is embedded alongside the graph;
 * when it is null the container carries the graph only (a graph-only container,
 * still tagged with the container identifier). The resulting blob can be
 * inspected with hipdnnBackendGetSerializedBinaryContents_ext(). It is always
 * accepted by hipdnnBackendCreateAndDeserializeGraph_ext(), which reads the
 * embedded graph. It is accepted by
 * hipdnnBackendCreateAndDeserializeExecutionPlan_ext() only when it carries an
 * execution plan; a graph-only container passed to that API fails with
 * HIPDNN_STATUS_BAD_PARAM.
 *
 * Uses the standard two-call pattern: call first with @p serializedBlob set to
 * @c nullptr to query the required buffer size, then call again with a
 * caller-allocated buffer to receive the data.
 *
 * @param [in]  graphDescriptor         An operation graph descriptor (required).
 * @param [in]  executionPlanDescriptor A finalized execution plan descriptor to embed,
 *                                      or @c nullptr to produce a graph-only container.
 * @param [in]  requestedByteSize       Size of the caller-allocated buffer in bytes.
 *                                      Ignored when @p serializedBlob is @c nullptr.
 * @param [out] blobByteSize            Pointer to receive the size of the container blob in bytes.
 *                                      ALWAYS written on success, including when
 *                                      @p serializedBlob is @c nullptr (size query).
 * @param [out] serializedBlob          Caller-allocated buffer to receive the container blob,
 *                                      or @c nullptr to query the required size only.
 *
 * @retval HIPDNN_STATUS_SUCCESS                      The blob was produced, or the size query
 *                                                    completed successfully.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER       graphDescriptor or blobByteSize is null.
 * @retval HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT  requestedByteSize is smaller than the blob size.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR               An internal error occurred during serialization.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendGetSerializedBinaryGraphAndPlan_ext(
    hipdnnBackendDescriptor_t graphDescriptor,
    hipdnnBackendDescriptor_t executionPlanDescriptor,
    size_t requestedByteSize,
    size_t* blobByteSize,
    uint8_t* serializedBlob);

/*!
 * @brief Reports which payloads a serialized binary blob carries.
 *
 * Inspects @p serializedBlob without fully deserializing it and writes a bitmask
 * of hipdnnSerializedContentFlags_t to @p contentFlags. A blob produced by
 * hipdnnBackendGetSerializedBinaryGraphAndPlan_ext() reports
 * HIPDNN_SERIALIZED_CONTENT_GRAPH, and additionally
 * HIPDNN_SERIALIZED_CONTENT_EXECUTION_PLAN when it embeds a non-empty plan.
 *
 * A legacy bare-graph blob (and any blob lacking the container identifier, or
 * any blob shorter than a container header) is reported as
 * HIPDNN_SERIALIZED_CONTENT_GRAPH only. A bare execution-plan blob is therefore
 * also reported as a graph on this path and must not be routed through it; use
 * the standalone plan-deserialize API for bare plan blobs.
 *
 * @param [in]  serializedBlob   Pointer to the serialized blob (required).
 * @param [in]  blobByteSize     Size of @p serializedBlob in bytes.
 * @param [out] contentFlags     Pointer to receive the content bitmask. Always written on success.
 *
 * @retval HIPDNN_STATUS_SUCCESS                 The contents were queried successfully.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  serializedBlob or contentFlags is null.
 * @retval HIPDNN_STATUS_BAD_PARAM               The container failed verification.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendGetSerializedBinaryContents_ext(
    const uint8_t* serializedBlob, size_t blobByteSize, int* contentFlags);

/*!
 * @brief Creates and deserializes a graph from a JSON string into a backend descriptor.
 *
 * This function creates a backend descriptor and deserializes a graph from a JSON string
 * into the descriptor. The JSON is internally converted to binary and processed using the
 * standard deserialization path.
 *
 * @param [out] descriptor    Pointer to a backend descriptor where the deserialized graph will
 *                            be stored.
 * @param [in]  jsonGraph     Pointer to the JSON graph data as a character array. Does not need
 *                            to be null-terminated; the jsonByteSize parameter controls the
 *                            parsing length.
 * @param [in]  jsonByteSize  Size of the JSON graph in bytes.
 *                            May include or exclude the null terminator; the parser
 *                            handles both cases.
 *
 * @retval HIPDNN_STATUS_SUCCESS                The graph was successfully deserialized and stored in
 *                                              the descriptor.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  descriptor or jsonGraph is null.
 * @retval HIPDNN_STATUS_BAD_PARAM               jsonByteSize is zero, the text is not valid JSON, or
 *                                              the graph data is invalid: a required key is
 *                                              missing, an enum value is not a known name, or the
 *                                              version stamp is malformed (a component that is
 *                                              not an integer in the unsigned 32-bit range, or a
 *                                              major component of zero).
 * @retval HIPDNN_STATUS_NOT_SUPPORTED          The version stamp is valid but names an engine
 *                                              plugin API version newer than this build supports,
 *                                              or a node has a type that no backend descriptor
 *                                              implements.
 * @retval HIPDNN_STATUS_ALLOC_FAILED            Memory allocation for the descriptor or graph failed.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR          An internal error occurred during deserialization.
 *
 * A JSON graph without a version stamp is read as the baseline 1.0.0. The version rules above
 * apply to JSON text only: binary graph import compares the stamp against the same newest
 * supported version and does not keep it. The descriptor derives the stamp again from the graph
 * whenever it serializes or finalizes the graph, so binary import does not reject a zero major
 * component.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCreateAndDeserializeJsonGraph_ext(
    hipdnnBackendDescriptor_t* descriptor, const char* jsonGraph, size_t jsonByteSize);

/*!
 * @brief Callback function for logging messages.
 *
 * This function is called by the hipDNN library to log messages. The severity level of the message
 * is provided along with the message itself.
 *
 * @param [in] severity  The severity level of the message.
 * @param [in] msg        The message to be logged.
 */
HIPDNN_BACKEND_EXPORT void hipdnnLoggingCallback_ext(hipdnnSeverity_t severity, const char* msg);

/**
 * @brief Sets the search paths for hipDNN engine plugins.
 *
 * This function configures the search paths for engine plugins and must be called before
 * creating a hipDNN handle, as plugins are loaded during handle creation. With an active
 * handle, a call succeeds only when `pluginPaths` equals the full configured path set
 * (compared as written, ignoring order and duplicates) and `loadingMode` equals the current
 * loading mode; it then changes nothing. This holds in `HIPDNN_PLUGIN_LOADING_ADDITIVE` mode
 * too: adding a path that is already configured fails unless the call lists every
 * configured path.
 *
 * Paths can be either directories or specific plugin files. Relative paths are resolved
 * from the location of the libhipdnn_backend.so file. The backend can resolve
 * platform-agnostic names, allowing users to omit prefixes like `lib` and extensions
 * like `.so` or `.dll`.
 *
 * @param[in] numPaths       The number of paths in the `pluginPaths` array.
 * @param[in] pluginPaths    An array of relative or absolute path strings.
 * @param[in] loadingMode    Specifies whether to add paths to or replace the default search paths.
 *
 * @retval HIPDNN_STATUS_SUCCESS           The operation was successful.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER         `pluginPaths` is nullptr when `numPaths` is greater than 0.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED         Called with an active handle when `pluginPaths`
 *                                             differs from the full configured path set or
 *                                             `loadingMode` differs from the current loading
 *                                             mode.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR    An internal error occurred.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetEnginePluginPaths_ext(
    size_t numPaths, const char* const* pluginPaths, hipdnnPluginLoadingMode_ext_t loadingMode);

/**
 * @brief Sets the search paths for hipDNN heuristic plugins.
 *
 * Mirrors @ref hipdnnSetEnginePluginPaths_ext for the heuristic plugin search domain.
 * Must be called before creating a hipDNN handle, as heuristic plugins are loaded
 * during handle creation. With an active handle, a call succeeds only when `pluginPaths`
 * equals the full configured heuristic path set (compared as written, ignoring order and
 * duplicates) and `loadingMode` equals the current loading mode; it then changes nothing.
 * This holds in `HIPDNN_PLUGIN_LOADING_ADDITIVE` mode too: adding a path that is already
 * configured fails unless the call lists every configured path.
 *
 * Paths can be either directories or specific plugin files. Relative paths are resolved
 * from the location of the libhipdnn_backend.so file.
 *
 * @param[in] numPaths       The number of paths in the `pluginPaths` array.
 * @param[in] pluginPaths    An array of relative or absolute path strings.
 * @param[in] loadingMode    Specifies whether to add paths to or replace the default search paths.
 *
 * @retval HIPDNN_STATUS_SUCCESS                  The operation was successful.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER   `pluginPaths` is nullptr when `numPaths` is greater than 0.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED            Called with an active handle when
 *                                                `pluginPaths` differs from the full
 *                                                configured heuristic path set or
 *                                                `loadingMode` differs from the current
 *                                                loading mode.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR           An internal error occurred.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnSetHeuristicPluginPaths_ext(
    size_t numPaths, const char* const* pluginPaths, hipdnnPluginLoadingMode_ext_t loadingMode);

/**
 * @brief Sets the plugin unloading mode for hipDNN.
 *
 * This function controls when plugins are unloaded from memory. By default, lazy unloading (HIPDNN_PLUGIN_UNLOAD_LAZY)
 * is used, which keeps plugins loaded until the application exits or until
 * hipdnnSetEnginePluginPaths_ext is called. This avoids expensive plugin reloading when
 * handles are frequently created and destroyed.
 *
 * This function can be called at any time. When switching from lazy to eager mode (HIPDNN_PLUGIN_UNLOAD_EAGER) while
 * no handles exist, plugins will be unloaded immediately.
 *
 * @param[in] unloadingMode  Specifies when plugins should be unloaded from memory.
 *
 * @retval HIPDNN_STATUS_SUCCESS    The operation was successful.
 * @retval HIPDNN_STATUS_BAD_PARAM  An invalid unloading mode was specified.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnSetPluginUnloadMode_ext(hipdnnPluginUnloadingMode_ext_t unloadingMode);

/**
 * @brief Gets file paths of loaded engine plugins for a given handle.
 *
 * This function must be called twice:
 * 1. First call: Pass `pluginPaths` as `nullptr` to query the number of plugins and required buffer size.
 *    - Sets `numPluginPaths` to the total number of loaded plugins
 *    - Sets `maxStringLen` to the maximum string length needed (including null terminator)
 *
 * 2. Second call: Pass allocated buffers to retrieve the actual plugin paths.
 *    - Allocate an array of `numPluginPaths` char pointers
 *    - Each char pointer should point to a buffer of at least `maxStringLen` characters
 *    - The function will populate these buffers with the plugin paths
 *
 * @param[in]     handle           A valid hipDNN handle
 * @param[in,out] numPluginPaths   Pointer to number of plugins; updated with actual count.
 * @param[out]    pluginPaths      Array of character pointers for plugin paths, or `nullptr` to query sizes.
 * @param[in,out] maxStringLen     Pointer to max string length; updated with required length.
 *
 * @retval HIPDNN_STATUS_SUCCESS           Success.
 * @retval HIPDNN_STATUS_BAD_PARAM         Invalid handle, null pointers, or insufficient buffer sizes.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR    Internal error.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetLoadedEnginePluginPaths_ext(hipdnnHandle_t handle,
                                                                          size_t* numPluginPaths,
                                                                          char** pluginPaths,
                                                                          size_t* maxStringLen);

/**
 * @brief Callback mode (sync vs async).
 */
typedef enum
{
    HIPDNN_LOG_CALLBACK_SYNC = 0, ///< Callback invoked on logging thread (synchronous)
    HIPDNN_LOG_CALLBACK_ASYNC = 1 ///< Callback invoked on worker thread (asynchronous)
} hipdnnLogCallbackMode_t;

/**
 * @brief Set or update a user log callback.
 *
 * This API allows registering multiple user callbacks with individual log levels and sync/async modes.
 * Each callback is uniquely identified by the composite key (callback, userHandle).
 *
 * @note When a synchronous callback is registered, the synchronous callbacks will delay hipDNN
 *       until the callback returns, regardless of any async log callbacks also being registered.
 *       Synchronous callbacks are recommended only for debugging or testing purposes due to
 *       their blocking nature. Use async callbacks for production workloads.
 *
 * Behavior:
 * - If (callback, userHandle) already registered: UPDATES settings (level and/or sync/async mode)
 * - If (callback, userHandle) new: ADDS new registration
 * - If minLevel == SEV_OFF: REMOVES registration
 * - userHandle must be non-null
 *
 * Callback Removal (minLevel == SEV_OFF):
 * - No further logs will be received on the callback.
 * - Any pending async logs for this callback will be abandoned
 * - After this function returns, user can safely destroy data referenced by userHandle
 *
 * @param[in] callback   The callback function to invoke
 * @param[in] minLevel   Minimum severity level (SEV_OFF removes the callback). Note that
 *                        the logs produced on this callback will be limited by the global log
 *                        level set either by the HIPDNN_LOG_LEVEL environment variable or
 *                        the setGlobalLogLevel() API function.
 * @param[in] mode       Sync or async invocation mode
 * @param[in] userHandle Non-null user data (also serves as unique callback ID)
 *
 * @retval HIPDNN_STATUS_SUCCESS           The callback was set/updated/removed successfully
 * @retval HIPDNN_STATUS_BAD_PARAM         callback is NULL, userHandle is NULL, invalid mode,
 *                                         or attempting to remove non-existent callback
 * @retval HIPDNN_STATUS_NOT_INITIALIZED   Logging system not initialized
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnSetUserLogCallback_ext(hipdnnUserLogCallback_t callback,
                                 hipdnnSeverity_t minLevel,
                                 hipdnnLogCallbackMode_t mode,
                                 hipdnnUserLogCallbackHandle_t userHandle);

/**
 * @brief Set the global log level for the backend.
 *
 * This controls which log messages are output to console/file AND to the global backend log output callback.
 * Valid levels: HIPDNN_SEV_INFO, HIPDNN_SEV_WARN, HIPDNN_SEV_ERROR, HIPDNN_SEV_FATAL, HIPDNN_SEV_OFF.
 *
 * @param[in] level   The severity level to set
 *
 * @retval HIPDNN_STATUS_SUCCESS      The log level was set successfully
 * @retval HIPDNN_STATUS_BAD_PARAM    Invalid log level
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendSetGlobalLogLevel_ext(hipdnnSeverity_t level);

/**
 * @brief Get the global log level for the backend.
 *
 * @param[out] level   Pointer to store the current log level
 *
 * @retval HIPDNN_STATUS_SUCCESS      The log level was retrieved successfully
 * @retval HIPDNN_STATUS_BAD_PARAM    level pointer is NULL
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendGetGlobalLogLevel_ext(hipdnnSeverity_t* level);

/**
 * @brief Gets the number of loaded engines for a given handle.
 *
 * @param[in]  handle       A valid hipDNN handle.
 * @param[out] numEngines   Pointer where the engine count will be stored.
 *
 * @retval HIPDNN_STATUS_SUCCESS           Success.
 * @retval HIPDNN_STATUS_BAD_PARAM         Invalid handle or null pointer.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR    Internal error.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineCount_ext(hipdnnHandle_t handle,
                                                              size_t* numEngines);

/**
 * @brief Gets information about a loaded engine by index.
 *
 * Retrieves the id, name, version, type, and plugin name of the engine at the given index.
 * Valid indices are 0 to numEngines-1 as returned by hipdnnGetEngineCount_ext.
 * Engines are sorted alphabetically by name.
 *
 * This function uses a two-call pattern for string fields:
 * 1. First call: Pass all string buffers as `nullptr` to query required sizes.
 *    - Sets `nameLen`, `versionLen`, `typeLen`, and `pluginNameLen` to the required buffer sizes
 *      (including null terminator). Note: if any string buffer is null, all sizes are updated.
 *
 * 2. Second call: Pass allocated buffers with sizes set from the first call.
 *
 * @param[in]     handle           A valid hipDNN handle.
 * @param[in]     engineIndex      Zero-based index of the engine to query.
 * @param[out]    engineId         Pointer where the engine ID will be stored, or `nullptr` to skip.
 * @param[out]    engineName       Buffer for the engine name, or `nullptr` to query size.
 * @param[in,out] engineNameLen    Pointer to buffer size; updated with required size.
 * @param[out]    pluginName       Buffer for the plugin name, or `nullptr` to query size.
 * @param[in,out] pluginNameLen    Pointer to buffer size; updated with required size.
 * @param[out]    version          Buffer for the engine version, or `nullptr` to query size.
 * @param[in,out] versionLen       Pointer to buffer size; updated with required size.
 * @param[out]    type             Buffer for the engine type string, or `nullptr` to query size.
 * @param[in,out] typeLen          Pointer to buffer size; updated with required size.
 *
 * @retval HIPDNN_STATUS_SUCCESS           Success.
 * @retval HIPDNN_STATUS_BAD_PARAM         Invalid handle, null pointers, or out-of-range index.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR    Internal error.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineInfo_ext(hipdnnHandle_t handle,
                                                             size_t engineIndex,
                                                             int64_t* engineId,
                                                             char* engineName,
                                                             size_t* engineNameLen,
                                                             char* pluginName,
                                                             size_t* pluginNameLen,
                                                             char* version,
                                                             size_t* versionLen,
                                                             char* type,
                                                             size_t* typeLen);

/**
 * @brief Resolves an engine name to the ID of the engine that carries it.
 *
 * This is the inverse of the names reported by hipdnnGetEngineInfo_ext: any name obtained
 * from that enumeration resolves here, and it resolves to exactly one engine.
 *
 * Names are unique across loaded engines. The backend enforces this at load time, dropping
 * any engine whose reported name does not hash to its ID, or whose ID an earlier plugin
 * already provides.
 *
 * @param[in]  handle       A valid hipDNN handle.
 * @param[in]  engineName   Null-terminated engine name to resolve.
 * @param[out] engineId     Pointer where the resolved engine ID will be stored.
 *
 * @retval HIPDNN_STATUS_SUCCESS                  Success.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER   Null handle, name, or output pointer.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED            No loaded engine carries the given name.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR           Internal error.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineIdByName_ext(hipdnnHandle_t handle,
                                                                 const char* engineName,
                                                                 int64_t* engineId);

/**
 * @brief Resolves an engine ID to the name that engine carries.
 *
 * This is the inverse of hipdnnGetEngineIdByName_ext, and reports the same name as
 * hipdnnGetEngineInfo_ext without needing the engine's index. Only loaded engines
 * resolve; any other ID reports HIPDNN_STATUS_NOT_SUPPORTED rather than a synthesized name.
 *
 * Uses the same two-call pattern as hipdnnGetEngineInfo_ext: pass `engineName` as `nullptr`
 * to query the required size, then call again with an allocated buffer.
 *
 * @param[in]     handle         A valid hipDNN handle.
 * @param[in]     engineId       Engine ID to resolve.
 * @param[out]    engineName     Buffer for the engine name, or `nullptr` to query size.
 * @param[in,out] engineNameLen  On the size query, receives the required size. On the fill
 *                               call, supplies the buffer size and is left unchanged.
 *
 * @retval HIPDNN_STATUS_SUCCESS                  Success.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER   Null handle or null `engineNameLen`.
 * @retval HIPDNN_STATUS_BAD_PARAM                Supplied buffer is too small.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED            No loaded engine carries the given ID.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR           Internal error.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetEngineNameById_ext(hipdnnHandle_t handle,
                                                                 int64_t engineId,
                                                                 char* engineName,
                                                                 size_t* engineNameLen);

/**
 * @brief Gets the count of loaded heuristic policies.
 *
 * Returns the number of heuristic policy plugins that have been successfully loaded
 * and validated by the backend. This count includes all policies available for use
 * in the outer loop engine selection.
 *
 * @param[in]  handle       A valid hipDNN handle.
 * @param[out] numPolicies  Pointer where the policy count will be stored.
 *
 * @retval HIPDNN_STATUS_SUCCESS           Success.
 * @retval HIPDNN_STATUS_BAD_PARAM         Invalid handle or null pointer.
 *
 * @see hipdnnGetHeuristicPolicyInfo_ext for retrieving individual policy metadata
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetHeuristicPolicyCount_ext(hipdnnHandle_t handle,
                                                                       size_t* numPolicies);

/**
 * @brief Gets information about a loaded heuristic policy by index.
 *
 * Retrieves metadata for a heuristic policy plugin, including policy ID, policy
 * name, plugin name, plugin version, and API version.
 *
 * @note The enumeration order is unspecified and may change between calls or
 * between backend versions. Callers must not assume a stable ordering across
 * indices; use the returned `policyId` as the identity, not `policyIndex`.
 *
 * This function uses a two-call pattern for string fields:
 * 1. First call: Pass all string buffers as `nullptr` to query required sizes.
 *    - Sets `policyNameLen`, `pluginNameLen`, `pluginVersionLen`, and `apiVersionLen`
 *      to the required buffer sizes (including null terminator). Note: if any
 *      string buffer is null, all sizes are updated.
 *
 * 2. Second call: Pass allocated buffers with sizes set from the first call.
 *
 * @param[in]     handle            A valid hipDNN handle.
 * @param[in]     policyIndex       Zero-based index of the policy to query.
 * @param[out]    policyId          Pointer where the policy ID will be stored, or `nullptr` to skip.
 * @param[out]    policyName        Buffer for the policy name, or `nullptr` to query size.
 * @param[in,out] policyNameLen     Pointer to buffer size; updated with required size.
 * @param[out]    pluginName        Buffer for the plugin name, or `nullptr` to query size.
 * @param[in,out] pluginNameLen     Pointer to buffer size; updated with required size.
 * @param[out]    pluginVersion     Buffer for the plugin version, or `nullptr` to query size.
 * @param[in,out] pluginVersionLen  Pointer to buffer size; updated with required size.
 * @param[out]    apiVersion        Buffer for the API version, or `nullptr` to query size.
 * @param[in,out] apiVersionLen     Pointer to buffer size; updated with required size.
 *
 * @retval HIPDNN_STATUS_SUCCESS           Success.
 * @retval HIPDNN_STATUS_BAD_PARAM         Invalid handle, null pointers, or out-of-range index.
 * @retval HIPDNN_STATUS_INTERNAL_ERROR    Internal error.
 *
 * @see hipdnnGetHeuristicPolicyCount_ext for getting the total policy count
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnGetHeuristicPolicyInfo_ext(hipdnnHandle_t handle,
                                                                      size_t policyIndex,
                                                                      int64_t* policyId,
                                                                      char* policyName,
                                                                      size_t* policyNameLen,
                                                                      char* pluginName,
                                                                      size_t* pluginNameLen,
                                                                      char* pluginVersion,
                                                                      size_t* pluginVersionLen,
                                                                      char* apiVersion,
                                                                      size_t* apiVersionLen);

/*!
 * @brief Outcome of a hipdnnBackendWriteEngineRankingResults_ext() call.
 *
 * Reported through that call's optional @c outcome out-parameter, and meaningful only
 * when the call returns HIPDNN_STATUS_SUCCESS. A decline is not an error.
 */
typedef enum
{
    HIPDNN_AUTOTUNE_CACHE_WRITE_WRITTEN = 0, ///< The ranking was written to the cache.
    HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_DISABLED
    = 1, ///< The exact-match cache is disabled via HIPDNN_DISABLE_EXACT_ENGINE_CACHE.
    HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_UNKEYABLE_OR_UNFINALIZED
    = 2, ///< graphDescriptor is unfinalized, or the graph/device could not be keyed.
    HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_NO_ENGINES
    = 3, ///< engineIdsInRankOrder was null or engineIdCount was 0.
    HIPDNN_AUTOTUNE_CACHE_WRITE_UNCHANGED
    = 4 ///< The cache already held this exact ranking, so nothing was written.
} hipdnnAutotuneCacheWriteOutcome_ext_t;

/*!
 * @brief Writes an exhaustive-tuning engine ranking to the exact-match autotune cache.
 *
 * Keys on @p graphDescriptor's serialized buffer and the handle's current device.
 * @p engineIdsInRankOrder is stored verbatim as both the sampled-engine set and the
 * winning order. Fail-soft: never fails the caller's tuning run over a cache problem;
 * an unfinalized descriptor, an empty ranking, an unkeyable graph, or a disabled cache
 * (`HIPDNN_DISABLE_EXACT_ENGINE_CACHE`) is treated as success-with-no-write.
 *
 * Because one array serves as both sets, the caller owns two obligations this function
 * cannot check. A record violating either is declined on every later lookup, and
 * re-writing an identical record reports UNCHANGED without replacing it, so the record
 * does not repair itself:
 *
 *  - **Each engine id at most once.** The read path filters the stored order to the live
 *    candidates by set membership, which is non-consuming, so a repeated id survives and
 *    makes the order longer than the candidate set. Callers holding several results per
 *    engine (knob variants) must collapse them to one id first.
 *  - **Every applicable engine present.** The read path's candidate list comes from the
 *    pre-compile applicability probe, which knows nothing of compile failures, deselect
 *    filters, or workspace budgets. Omitting an engine that probe reports rejects the
 *    entry. Engines that were measured and failed, and engines that could not be
 *    compiled, therefore belong in the array, ranked last. An engine held out by a
 *    caller-side filter does not: a later run may admit it, so a ranking that never
 *    measured it must not be written at all.
 *
 * @param [in]  handle                Supplies the device identity the ranking is scoped to.
 * @param [in]  graphDescriptor       Backend graph descriptor; its buffer derives the cache key.
 * @param [in]  engineIdsInRankOrder  Engine ids in winning rank order (fastest first), each
 *                                    appearing at most once; see the obligations above.
 * @param [in]  engineIdCount         Number of entries in @p engineIdsInRankOrder.
 * @param [out] outcome               Optional; fail-soft outcome, valid on
 *                                    HIPDNN_STATUS_SUCCESS. See
 *                                    @ref hipdnnAutotuneCacheWriteOutcome_ext_t.
 *
 * @retval HIPDNN_STATUS_SUCCESS                 Written, or fail-soft declined (see above).
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  handle is null.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t
    hipdnnBackendWriteEngineRankingResults_ext(hipdnnHandle_t handle,
                                               hipdnnBackendDescriptor_t graphDescriptor,
                                               const int64_t* engineIdsInRankOrder,
                                               size_t engineIdCount,
                                               hipdnnAutotuneCacheWriteOutcome_ext_t* outcome);

/**
 * @brief Returns hipdnn backend version string. Returns an error if nullptr is passed
 *
 * @deprecated Use hipdnnVersionString_ext instead
 *
 * @param[out] version pointer to where version string will be written
 *
 * @retval HIPDNN_STATUS_SUCCESS                  Success
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER   If version parameter is nullptr
 */
HIPDNN_BACKEND_DEPRECATED_EXPORT hipdnnStatus_t hipdnnGetVersion_ext(const char** version);

/**
 * @brief Returns hipdnn backend version string
 *
 * @return A string in the format "MAJOR.MINOR.PATCH.TWEAK". The returned value has a static lifetime
 */
HIPDNN_BACKEND_EXPORT const char* hipdnnVersionString_ext();

/**
 * @brief Copies unified cache entries from one store into another, such as a shared (L2) cache.
 *
 * Run it at the end of a job so that later jobs on any node find this job's results. Stores
 * are named as in HIPDNN_CACHE_L2: a directory path, a `file://` URL, or a `postgresql://` URL
 * in builds with the PostgreSQL store. A missing destination directory is created, readable by
 * its group. Every entry is verified first. A write-once entry already in the destination is
 * kept (a different one is counted as a conflict), a record goes through its namespace's merge
 * rule, and an entry whose bytes the destination already holds is not rewritten, so publishing
 * twice changes nothing. An interrupted publish leaves only whole entries; run it again to
 * complete it.
 *
 * @param[in]  source       Store to copy from; NULL or "" for this process's node-local cache.
 * @param[in]  destination  Store to copy into; NULL or "" for the shared cache root the
 *                          node-local cache was moved off, when the configured root is on
 *                          shared storage.
 * @param[in]  namespaces   Namespaces to copy, separated by ';', for example
 *                          "selection;plugins/hip_kernel/code"; NULL or "" for every namespace
 *                          this process registered or used.
 * @param[in]  usedOnly     Nonzero to copy only entries this process read or wrote.
 * @param[out] report       What was copied; may be NULL. If not NULL, the caller sets
 *                          report->structSize to sizeof(hipdnnCacheReport_ext_t) first; when
 *                          structSize is valid, fields within structSize are zeroed or populated
 *                          with partial progress even if the call returns a non-SUCCESS status.
 *
 * @since 0.6.0
 * @retval HIPDNN_STATUS_SUCCESS        The copy ran; @p report counts entries that failed.
 * @retval HIPDNN_STATUS_BAD_PARAM      A URL no store handles, no namespaces, no default
 *                                      destination, the same store twice, or a @p report
 *                                      whose structSize is smaller than the first version of
 *                                      hipdnnCacheReport_ext_t. Nothing was copied.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED  A store that is missing, read-only or cannot list its
 *                                      entries, or caching is disabled.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCachePublish_ext(const char* source,
                                                                   const char* destination,
                                                                   const char* namespaces,
                                                                   int usedOnly,
                                                                   hipdnnCacheReport_ext_t* report);

/**
 * @brief Publishes several stores, in order, into one destination.
 *
 * For a job on several nodes: each node publishes into its own staging directory, and one
 * merge writes the shared cache, so no two nodes write the same entry. Behaves as
 * hipdnnBackendCachePublish_ext() once per source.
 *
 * @param[in]  numSources   Number of entries in @p sources; at least 1.
 * @param[in]  sources      Stores to copy from.
 * @param[in]  destination  As for hipdnnBackendCachePublish_ext().
 * @param[in]  namespaces   As for hipdnnBackendCachePublish_ext().
 * @param[out] report       What was copied, over all sources; may be NULL. As for
 *                          hipdnnBackendCachePublish_ext(), set report->structSize first.
 *
 * @since 0.6.0
 *
 * @retval HIPDNN_STATUS_SUCCESS                 Every source was merged.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  @p sources or one of its entries is NULL.
 * @retval HIPDNN_STATUS_BAD_PARAM               As for hipdnnBackendCachePublish_ext(), or no
 *                                               sources.
 * @retval HIPDNN_STATUS_NOT_SUPPORTED           As for hipdnnBackendCachePublish_ext(); sources
 *                                               before the failing one stay merged.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCacheMerge_ext(size_t numSources,
                                                                 const char* const* sources,
                                                                 const char* destination,
                                                                 const char* namespaces,
                                                                 hipdnnCacheReport_ext_t* report);

/**
 * @brief Copies entries from a shared store into this node's cache before work starts.
 *
 * Namespaces whose mode keeps nothing on the node are skipped, and so is code where the node's
 * cache may not hold it. The node's cache is pruned to its limits afterwards.
 *
 * @param[in]  source      Store to copy from; NULL or "" for every shared source, in lookup
 *                         order.
 * @param[in]  namespaces  As for hipdnnBackendCachePublish_ext().
 * @param[out] report      What was copied; may be NULL. As for
 *                         hipdnnBackendCachePublish_ext(), set report->structSize first.
 *
 * @since 0.6.0
 *
 * @retval HIPDNN_STATUS_SUCCESS        The copy ran.
 * @retval HIPDNN_STATUS_BAD_PARAM      A URL no store handles, no namespaces, or a @p report
 *                                      as for hipdnnBackendCachePublish_ext().
 * @retval HIPDNN_STATUS_NOT_SUPPORTED  No usable node-local cache, or a source that cannot list
 *                                      its entries.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCachePrewarm_ext(const char* source,
                                                                   const char* namespaces,
                                                                   hipdnnCacheReport_ext_t* report);

/**
 * @brief Writes the entries of a store to a package file.
 *
 * The package carries the hipDNN version it was written by and every entry with its checksum.
 * It replaces @p packagePath as a whole.
 *
 * @param[in]  source       Store to read; NULL or "" for this process's node-local cache.
 * @param[in]  packagePath  File to write.
 * @param[in]  namespaces   As for hipdnnBackendCachePublish_ext().
 * @param[out] report       report->added counts the entries written; may be NULL. As for
 *                          hipdnnBackendCachePublish_ext(), set report->structSize first.
 *
 * @since 0.6.0
 *
 * @retval HIPDNN_STATUS_SUCCESS                 The package was written.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  @p packagePath is NULL.
 * @retval HIPDNN_STATUS_BAD_PARAM               A URL no store handles, no namespaces, or a
 *                                               @p report as for
 *                                               hipdnnBackendCachePublish_ext().
 * @retval HIPDNN_STATUS_NOT_SUPPORTED           The store cannot list its entries, or the file
 *                                               cannot be written.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCacheExport_ext(const char* source,
                                                                  const char* packagePath,
                                                                  const char* namespaces,
                                                                  hipdnnCacheReport_ext_t* report);

/**
 * @brief Copies the entries of a package file into a store.
 *
 * Every entry is verified before any reaches the destination, so a damaged package adds
 * nothing, and importing the same package twice changes nothing. To make a package's entries
 * appear all at once, import it into a new directory and then add that directory to
 * HIPDNN_CACHE_L2.
 *
 * @param[in]  packagePath  Package written by hipdnnBackendCacheExport_ext().
 * @param[in]  destination  As for hipdnnBackendCachePublish_ext().
 * @param[out] report       What was copied; may be NULL. As for
 *                          hipdnnBackendCachePublish_ext(), set report->structSize first.
 *
 * @since 0.6.0
 *
 * @retval HIPDNN_STATUS_SUCCESS                 The package was imported.
 * @retval HIPDNN_STATUS_BAD_PARAM_NULL_POINTER  @p packagePath is NULL.
 * @retval HIPDNN_STATUS_BAD_PARAM               The package is missing or damaged, a URL no
 *                                               store handles, or a @p report as for
 *                                               hipdnnBackendCachePublish_ext().
 * @retval HIPDNN_STATUS_NOT_SUPPORTED           As for hipdnnBackendCachePublish_ext().
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCacheImport_ext(const char* packagePath,
                                                                  const char* destination,
                                                                  hipdnnCacheReport_ext_t* report);

/**
 * @brief Removes least recently used entries from a store until it is within the given limits.
 *
 * Rotating entries (code objects and the like) go first. Pinned records (selections and tuning
 * results) go only beyond a quarter of each limit. A shared cache is never pruned while
 * processes run; this call is how it is kept in bounds.
 *
 * @param[in]  store       Store to prune; NULL or "" for this process's node-local cache.
 * @param[in]  maxBytes    Size limit; 0 for the node-local cache's limit (2 GiB by default).
 * @param[in]  maxEntries  Entry limit; 0 for the node-local cache's limit (100,000 by default).
 * @param[out] report      report->removedEntries and report->removedBytes; may be NULL. As for
 *                         hipdnnBackendCachePublish_ext(), set report->structSize first.
 *
 * @since 0.6.0
 *
 * @retval HIPDNN_STATUS_SUCCESS        The store is within the limits, pinned entries aside.
 * @retval HIPDNN_STATUS_BAD_PARAM      A URL no store handles, or a @p report as for
 *                                      hipdnnBackendCachePublish_ext().
 * @retval HIPDNN_STATUS_NOT_SUPPORTED  The store is read-only, cannot list its entries, or is
 *                                      being pruned by another process.
 */
HIPDNN_BACKEND_EXPORT hipdnnStatus_t hipdnnBackendCachePrune_ext(const char* store,
                                                                 uint64_t maxBytes,
                                                                 uint64_t maxEntries,
                                                                 hipdnnCacheReport_ext_t* report);

#ifdef __cplusplus
}
#endif
// NOLINTEND
