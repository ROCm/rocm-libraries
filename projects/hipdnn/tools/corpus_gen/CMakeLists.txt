# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# Corpus generation for UHD training (RFC 0019.13 §5).
#
# The library is the search over an injected predicate and links no backend, so it is testable
# against known regions; the executable puts a live engine behind the predicate.
add_library(hipdnn_corpus_gen INTERFACE)

target_include_directories(hipdnn_corpus_gen
    INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

# Reuses the shared §6.2 expression parser/interpreter rather than a second evaluator. The
# search runs on threads of its own (exploreProblemSpace, `--threads`).
find_package(Threads REQUIRED)
target_link_libraries(hipdnn_corpus_gen INTERFACE hipdnn_plugin_sdk hipdnn_flatbuffers_sdk hipdnn_tools_common Threads::Threads)

if(HIPDNN_BUILD_FRONTEND AND HIPDNN_BUILD_BACKEND)
    add_executable(hipdnn_corpus_gen_tool CorpusGen.cpp)
    # Prefer adjacent build/install tree libraries ahead of ROCm toolchain paths so installed or
    # wheel-bundled hipDNN libraries cannot shadow freshly built dependencies.
    set(_hipdnn_corpus_gen_build_with_install_rpath FALSE)
    if(CMAKE_INSTALL_RPATH_USE_LINK_PATH AND NOT DEFINED THEROCK_SUBPROJECT_TARGET)
        set(_hipdnn_corpus_gen_build_with_install_rpath TRUE)
    endif()
    set_target_properties(
        hipdnn_corpus_gen_tool
        PROPERTIES
            OUTPUT_NAME hipdnn_corpus_gen
            INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
            BUILD_WITH_INSTALL_RPATH ${_hipdnn_corpus_gen_build_with_install_rpath}
    )
    target_compile_options(hipdnn_corpus_gen_tool PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})
    target_link_libraries(hipdnn_corpus_gen_tool
        PRIVATE hipdnn_corpus_gen hipdnn_tools_common hipdnn_backend hipdnn_frontend hipdnn_data_sdk)
    clang_tidy_check(hipdnn_corpus_gen_tool)
    install(TARGETS hipdnn_corpus_gen_tool RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

    # The shipped declarations travel with the tool, so an installed hipdnn_corpus_gen runs
    # without a source checkout: --operations defaults to them, found from the binary. The
    # build tree keeps the same offset.
    set(_operations_install_dir "${CMAKE_INSTALL_DATADIR}/hipdnn/corpus_gen/operations")
    file(RELATIVE_PATH _operations_reldir "/${CMAKE_INSTALL_BINDIR}" "/${_operations_install_dir}")
    target_compile_definitions(hipdnn_corpus_gen_tool
        PRIVATE HIPDNN_CORPUS_GEN_DEFAULT_OPERATIONS_RELDIR="${_operations_reldir}")
    file(GLOB _shipped_operations CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/operations/*.json")
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/StageFiles.cmake)
    hipdnn_tools_stage_files(hipdnn_corpus_gen_operations
        "${CMAKE_BINARY_DIR}/${_operations_install_dir}"
        FILES ${_shipped_operations}
        INSTALL_DESTINATION "${_operations_install_dir}")
    add_dependencies(hipdnn_corpus_gen_tool hipdnn_corpus_gen_operations)

    # 0 for --help, 1 for arguments it cannot use.
    if(NOT HIPDNN_SKIP_TESTS)
        include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CliExitTests.cmake)
        hipdnn_add_cli_exit_tests(hipdnn_corpus_gen_cli hipdnn_corpus_gen_tool
            "help|--help|0|Usage:"
            # --help after it: a tool that only warned would print the help and exit 0.
            "unknown_flag|--operations,.,--no-such-flag,--help|1|Unknown argument: --no-such-flag"
            "flag_as_value|--operations,.,--output,--count,5|1|--output needs a value"
            "trailing_flag|--without-engine,--operations|1|--operations needs a value"
            "count_not_a_number|--without-engine,--operations,.,--count,abc|1|--count needs a number"
            "share_not_a_number|--without-engine,--operations,.,--sweep-share,x|1|--sweep-share needs a number"
            "count_empty|--without-engine,--operations,.,--count,{empty}|1|--count needs a number, not ''"
            "ceiling_zero|--without-engine,--operations,.,--ceiling,0|1|--ceiling needs a number of at least 1, not '0'"
            "form_floor_negative|--without-engine,--operations,.,--form-floor,-1|1|--form-floor needs a number of at least 0"
            "restarts_zero|--without-engine,--operations,.,--restarts,0|1|--restarts needs a number of at least 1"
            "share_negative|--without-engine,--operations,.,--model-share,-0.5|1|--model-share needs a number of at least 0"
            "seed_negative|--without-engine,--operations,.,--seed,-1|1|--seed needs a number of at least 0"
            "threads_zero|--without-engine,--operations,.,--threads,0|1|--threads needs a number of at least 1"
            "threads_too_many|--without-engine,--operations,.,--threads,257|1|--threads needs a number of at most 256, not '257'"
            "kdp_root_missing|--without-engine,--operations,${CMAKE_CURRENT_SOURCE_DIR}/operations,--operation,matmul,--kdp-root,no-such-dir|1|does not exist"
            "model_shapes_missing|--without-engine,--operations,${CMAKE_CURRENT_SOURCE_DIR}/operations,--operation,matmul,--model-shapes,no-such.csv|1|cannot be read"
            "engine_id_unsigned|--engine-id,17768770578713086094,--help|0|Usage:"
            "engine_id_past_int64|--engine-id,18446744073709551616,--help|1|--engine-id needs a number")

        # Two host-only test plugins, one engine each, in one directory, so a run that asks one
        # engine has another to leave out of the load. Copied, not linked, so it builds on
        # Windows too.
        set(_two_plugins_dir "${CMAKE_CURRENT_BINARY_DIR}/two_test_plugins")
        add_custom_target(hipdnn_corpus_gen_two_test_plugins ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_two_plugins_dir}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:${TEST_GOOD_DEFAULT_PLUGIN_NAME}>"
                    "$<TARGET_FILE:${TEST_HASHED_NAME_PLUGIN_NAME}>" "${_two_plugins_dir}"
            DEPENDS ${TEST_GOOD_DEFAULT_PLUGIN_NAME} ${TEST_HASHED_NAME_PLUGIN_NAME}
            COMMENT "Staging two test plugins for hipdnn_corpus_gen's engine runs"
            VERBATIM)

        # A whole run: what it writes, and exit 2 when it generates nothing.
        set(_operations_dir "${CMAKE_CURRENT_SOURCE_DIR}/operations")
        set(_model_shapes "${CMAKE_CURRENT_BINARY_DIR}/model_shapes.csv")
        file(WRITE "${_model_shapes}"
             "name,q.batch,q.heads,q.heads_kv,q.seqlen_q,q.seqlen_k,q.head_dim,q.is_causal,"
             "q.alignment,q.generate_stats,q.dtype,q.form\n"
             "llama3-70b prefill,1,64,8,4096,4096,128,true,top_left,false,bf16,plain\n")
        # Six of matmul's bert_base_projection points, recorded workloads in
        # fp16 row-major.
        set(_bert_shapes "${CMAKE_CURRENT_BINARY_DIR}/bert_shapes.csv")
        file(WRITE "${_bert_shapes}"
             "name,q.M,q.N,q.K,q.dtype,q.a_layout,q.b_layout\n"
             "bert4,1024,768,768,fp16,row,row\n"
             "bert16,1024,3072,768,fp16,row,row\n"
             "bert28,4096,768,768,fp16,row,row\n"
             "bert40,4096,3072,768,fp16,row,row\n"
             "bert52,16384,768,768,fp16,row,row\n"
             "bert64,16384,3072,768,fp16,row,row\n")
        # pointwise without its regime_label: a declaration that spells no regime, as a user's
        # own may, for which --regime-floor asks nothing.
        set(_unlabelled_operations_dir "${CMAKE_CURRENT_BINARY_DIR}/unlabelled_operations")
        file(READ "${_operations_dir}/pointwise.opmeta.json" _pointwise)
        string(JSON _pointwise REMOVE "${_pointwise}" regime_label)
        file(WRITE "${_unlabelled_operations_dir}/pointwise.opmeta.json" "${_pointwise}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                     "${_operations_dir}/pointwise.opmeta.json")
        # matmul with two archetypes that name one and the same point: whichever is drawn first
        # takes it, and every draw of the other repeats a point its combination already judged.
        set(_twin_operations_dir "${CMAKE_CURRENT_BINARY_DIR}/twin_operations")
        file(READ "${_operations_dir}/matmul.opmeta.json" _matmul)
        string(JSON _archetype_count LENGTH "${_matmul}" archetypes)
        foreach(_twin IN ITEMS twin_first twin_second)
            string(JSON _matmul SET "${_matmul}" archetypes ${_archetype_count}
                   "{\"name\": \"${_twin}\", \"values\": {\"M\": [3000], \"N\": [3000], \"K\": [3000]}}")
            math(EXPR _archetype_count "${_archetype_count} + 1")
        endforeach()
        file(WRITE "${_twin_operations_dir}/matmul.opmeta.json" "${_matmul}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                     "${_operations_dir}/matmul.opmeta.json")
        foreach(_run IN ITEMS
                "without_engine|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,4|0|4"
                # No --operations: the declarations staged beside the tool.
                "default_operations|--without-engine,--operation,matmul,--count,4|0|4"
                "empty|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,4,--keep,q.M=-7|2|0"
                # With quotas and no --count, the corpus is the quotas alone. The first pass still
                # runs before the quota is filled, and the forward's default one is about 7300
                # problems (50 for each of about 146 live combinations of the unweighted
                # parameters, the form and the bias's dtype and shape among them), seconds to
                # tens of seconds depending on the host: --per-combination 10 shortens it to
                # about 1500 problems.
                "regime_quota|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--per-combination,10,--regime-quota,decode_short_mha=3|0|3"
                # One form axis of ten labels: one graph under each, and nothing else. Each
                # label is a value of the manifest's own `form` column and a reported quota. The
                # small --per-combination is as for regime_quota.
                "form_floor|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--per-combination,10,--form-floor,1|0|10|plain,scale_unset,scale_tensor,dropout,padded,ragged,bias,sink,alibi,paged"
                # The backward declares eleven: no paging, and the gradients of a learned bias
                # and sink. One graph of each form needs no full first pass; --per-combination 2
                # delivers all eleven at the default seed and at seeds 2 to 6.
                "form_floor_sdpa_bwd|--without-engine,--operations,${_operations_dir},--operation,sdpa_bwd,--per-combination,2,--form-floor,1|0|11|plain,scale_unset,scale_tensor,dropout,padded,ragged,bias,dbias,sink,dsink,alibi"
                # Both floors at once, narrowed to one form so that the nine other forms are
                # short: one graph fills a regime's floor and the form's, so `requested` is the
                # graphs plus the larger of the two shortfalls (CorpusGenRun.cmake), 24 + 9, not
                # the floors' sum, 24 + 10. All 24 regimes are served, cross attention (more
                # queries than keys) among them. The bias's dtype and shape are kept at their
                # defaults: padded reads neither, so a constraint empties every other variant, but
                # the product the search's bound samples is ten times as large without the keeps.
                "regime_and_form_floor|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--regime-floor,1,--form-floor,1,--keep,q.form=padded,--keep,q.bias_dtype=same,--keep,q.bias_shape=plane|0|24|padded"
                # A sweep with no share still delivers the regimes the quotas name.
                "regime_quota_without_sweep|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--regime-quota,decode_short_mha=3,--sweep-share,0|0|3"
                # A keep on enum facets narrows the categorical combinations before the search's
                # bound: of sdpa_fwd's product, the 8 of is_causal x alignment x generate_stats, 2 of
                # them empty by the declaration and none left unexplored, as manifest.json reports
                # them (total:constraint_empty:not_explored), and the declared weights of the
                # weighted facets.
                "keep_narrows_combinations|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--count,20,--keep,q.form=plain,--keep,q.layout=bshd,--keep,q.scale=inv_sqrt_d,--keep,q.window=none,--keep,q.dtype=fp16,--keep,q.value_head_dim=same,--keep,q.sink_dtype=fp32,--keep,q.bias_dtype=same,--keep,q.bias_shape=plane|0|20||8:2:0|reports.categorical_weights.sdpa_fwd.layout.bshd=2.0,reports.categorical_weights.sdpa_fwd.scale.inv_sqrt_d=2.0,reports.categorical_weights.sdpa_fwd.window.none=3.0"
                # Past the bound of 1024 the sample holds combinations that can hold a problem
                # only: of the 3628800, 3461392 are empty by the declaration, and 166384 of the
                # 167408 that are not are left out.
                "combinations_past_the_bound|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--per-combination,2,--count,20|0|20||3628800:3461392:166384"
                # The cut to --count holds every form at about an even share (a tenth), though
                # fewer combinations can hold some forms than others. The weighted dtype splits
                # the first pass's budget rather than multiplying it; the unweighted bias_dtype
                # and bias_shape multiply it, but only under the bias form, whose ten variants
                # are left as the pool carries them so that the form stays even (weighGroups).
                # --per-combination 30 gives the cut a first pass of about 4400 problems. At the
                # default seed the cut held 30 to 51 of 400 per form (scale_unset fewest, bias
                # 41); the 7% floor (28) keeps it from resting on that seed's margin.
                "count_cut_keeps_forms_even|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--per-combination,30,--count,400|0|400|||||7:plain:scale_unset:scale_tensor:dropout:padded:ragged:bias:sink:alibi:paged"
                # Anchor scaling, the default, holds the declared mixture (80% archetypes and
                # neighbourhood) at a count far above the first pass; --no-anchor-scaling leaves
                # the first pass's fixed quotas to be diluted by exploration. anchored_share
                # reports the delivered corpus.
                "anchor_scaling_holds_the_mixture|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,2000|0|2000|||reports.anchored_share.matmul.anchor_scaling=ON|>=60"
                "anchor_scaling_off_dilutes_the_mixture|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,2000,--no-anchor-scaling|0|2000|||reports.anchored_share.matmul.anchor_scaling=OFF|<=30"
                # A --count far below the first pass cuts it, and anchored_share counts what is
                # left: the corpus's sweep graphs, not the problems explored before the cut.
                "anchored_share_counts_the_delivered_corpus|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,100|0|100|||reports.anchored_share.matmul.delivered=100"
                # anchored_share accounts for each archetype: GPT-3's
                # projections are past the default --max-bytes at every declared
                # size, refused by the oracle and never admitted, and the run
                # says why; the square benchmark fits and is.
                "each_archetype_is_accounted_for|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,100|0|100|||reports.anchored_share.matmul.archetypes.gpt3_175b_projection.admitted=0,reports.anchored_share.matmul.archetypes.gpt3_175b_projection.refused_by_oracle>=1,reports.anchored_share.matmul.archetypes.gpt3_175b_projection.refused_by_constraints=0,reports.anchored_share.matmul.archetypes.gpt3_175b_projection.held=0,reports.anchored_share.matmul.archetypes.square_benchmark.admitted>=1|||archetype gpt3_175b_projection was never admitted .[0-9]+ drawn.: of [0-9]+ refused points kept. [0-9]+ over --max-bytes"
                # A --keep can leave out every combination an archetype fits: kept to 2-D, the
                # 3-D convolution archetypes are never admitted, and the reason says the keep
                # may be why.
                "keep_leaves_out_an_archetype|--without-engine,--operations,${_operations_dir},--operation,conv_fwd,--keep,q.spatial=2d,--keep,q.dtype=fp32,--count,20|0|20|||reports.anchored_share.conv_fwd.archetypes.video_3x3x3.admitted=0|||archetype video_3x3x3 was never admitted .[0-9]+ drawn.: every draw broke a declared constraint .--keep may have left out every combination it fits."
                # Two archetypes name one point in the one combination the keeps leave: the seed
                # draws twin_first first, so it is admitted and every draw of twin_second repeats
                # a point already judged. The manifest counts the repeats outside `drawn`, and
                # the warning says that is why, not that no combination fits it.
                "an_archetype_whose_point_another_drew|--without-engine,--operations,${_twin_operations_dir},--operation,matmul,--keep,q.dtype=fp16,--keep,q.a_layout=row,--keep,q.b_layout=row,--count,20|0|20|||reports.anchored_share.matmul.archetypes.twin_first.admitted=1,reports.anchored_share.matmul.archetypes.twin_second.admitted=0,reports.anchored_share.matmul.archetypes.twin_second.drawn=0,reports.anchored_share.matmul.archetypes.twin_second.repeated>=1|||archetype twin_second was never admitted .0 drawn.: every draw repeated a point its combination had already judged"
                # An archetype whose draws the recorded shapes already hold is
                # in the corpus under them: counted held, not admitted. The
                # search starts from the recorded shapes as well as its
                # skeleton: they reach it as pooled shapes, which only a
                # --model-shapes or --kdp-root input gives
                # (TestProblemSpace.TheWalkStartsFromThePointsOtherSourcesHold
                # covers what the walk does with them). reports.search splits
                # the oracle queries. Anchor scaling is off so the sweep's search
                # runs: scaled quotas fill this one combination from the
                # archetypes and their neighbourhoods, and nothing is searched.
                "archetype_held_by_model_shapes|--without-engine,--operations,${_operations_dir},--operation,matmul,--keep,q.dtype=fp16,--keep,q.a_layout=row,--keep,q.b_layout=row,--model-shapes,${_bert_shapes},--count,100,--no-anchor-scaling|0|100|||reports.anchored_share.matmul.archetypes.bert_base_projection.admitted=0,reports.anchored_share.matmul.archetypes.bert_base_projection.held>=1,reports.search.matmul.searched=1,reports.search.matmul.pooled_shapes=6,reports.search.matmul.seeds_accepted>=1,reports.search.matmul.walk_checks>=1,reports.search.matmul.oracle_queries>=1"
                # A quota and a small --count: the archetypes kept through
                # the cut fit in the room the quota leaves, so the corpus is
                # --count and the quota is delivered. Five graphs need no full
                # first pass: --per-combination 2, as for combinations_past_the_bound.
                "quota_within_a_small_count|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--per-combination,2,--regime-quota,decode_short_mha=4,--count,5|0|5|||reports.regime_quota.sdpa_fwd.decode_short_mha.delivered=4"
                # The cut keeps a graph of every admitted archetype: at
                # --count 12 each of the 11 matmul archetypes the size
                # ceiling admits keeps one, decode_gemv and
                # llama3_70b_projection among them.
                "the_cut_keeps_each_admitted_archetype|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,12|0|12|||reports.anchored_share.matmul.archetypes.decode_gemv.delivered>=1,reports.anchored_share.matmul.archetypes.llama3_70b_projection.delivered>=1,reports.anchored_share.matmul.archetypes.weight_gradient.delivered>=1"
                # A focused search that stops without proof reports the regime not reached, not
                # saturated, and the short quota exits 3: with the sweep off and 100 oracle calls a
                # combination, this seed's search finds none of cross_long_gqa, a sliver (more
                # than 2048 keys, then more queries).
                "regime_not_reached|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--regime-quota,cross_long_gqa=1,--regime-quota,decode_short_mha=3,--sweep-share,0,--seed,1,--budget,100|3|3|||reports.regime_quota.sdpa_fwd.cross_long_gqa.saturated=OFF,reports.regime_quota.sdpa_fwd.cross_long_gqa.delivered=0,reports.regime_quota.sdpa_fwd.decode_short_mha.delivered=3"
                # --focus-queries is split evenly over the regimes still to search, and what one
                # leaves unspent is carried to the next: of 6000, deep_k fills its quota with 2457
                # of its 3000, and regular, which could spend any number, is given the 3543 left.
                # Without the carry regular gets 3000. matmul's focused searches take a fraction
                # of a second where sdpa_fwd's take most of one each.
                "focus_queries_split_and_carried|--without-engine,--operations,${_operations_dir},--operation,matmul,--sweep-share,0,--regime-quota,deep_k=1,--regime-quota,regular=100,--focus-queries,6000|3|21|||reports.regime_quota.matmul.deep_k.delivered=1,reports.regime_quota.matmul.deep_k.focus_queries<=3000,reports.regime_quota.matmul.regular.focus_queries>=3500,reports.regime_quota.matmul.regular.focus_query_limit_reached=ON"
                # One query over two short regimes: the first's share rounds to none, so it is
                # short without asking the engine (a limit of 0 would be no limit), says so, and
                # the second gets the query. Without the split the first would take it.
                "focus_queries_too_few_for_a_share|--without-engine,--operations,${_operations_dir},--operation,matmul,--count,5,--regime-quota,deep_k=500,--regime-quota,skinny=500,--focus-queries,1|3|149|||reports.regime_quota.matmul.deep_k.focus_queries=0,reports.regime_quota.matmul.deep_k.focus_query_limit_reached=ON,reports.regime_quota.matmul.skinny.focus_queries=1|||deep_k: [0-9]+ of 500 .focused search spent its share of --focus-queries .0 engine queries"
                # A regime floor on a declaration that spells no regime asks for nothing: the run
                # is the one without the floor.
                "regime_floor_without_labels|--without-engine,--operations,${_unlabelled_operations_dir},--operation,pointwise,--per-combination,2,--count,10,--regime-floor,1|0|10"
                # The model shapes file carries no column for layout, scale, window, value_head_dim,
                # bias_dtype or bias_shape, so its one row takes the declared defaults, and the
                # report counts them.
                "model_shapes|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--model-shapes,${_model_shapes},--count,1,--model-share,1,--sweep-share,0|0|1|||reports.model_shapes.0.rows=1,reports.model_shapes.0.defaulted.layout=1,reports.model_shapes.0.defaulted.scale=1,reports.model_shapes.0.defaulted.window=1,reports.model_shapes.0.defaulted.value_head_dim=1,reports.model_shapes.0.defaulted.bias_dtype=1,reports.model_shapes.0.defaulted.bias_shape=1"
                # The engine path, host-only: every problem is offered to the test plugin's
                # engine, which serves matmul without a device.
                "engine|--plugin-dir,${HIPDNN_TEST_PLUGIN_DIR}/default,--engine-name,TEST_GOOD_DEFAULT_ENGINE,--operations,${_operations_dir},--operation,matmul,--count,3|0|3"
                # The same beside a second plugin's engine, which the run leaves out of the
                # load: it reloads the plugins with TEST_HASHED_NAME_ENGINE in
                # HIPDNN_DISABLE_ENGINES (which test plugins do not read), and the asked engine
                # must still be there to serve.
                "engine_beside_another_plugin|--plugin-dir,${_two_plugins_dir},--engine-name,TEST_GOOD_DEFAULT_ENGINE,--operations,${_operations_dir},--operation,matmul,--count,3|0|3")
            string(REPLACE "|" ";" _fields "${_run}")
            list(GET _fields 0 _name)
            list(GET _fields 1 _args)
            list(GET _fields 2 _exit)
            list(GET _fields 3 _graphs)
            list(LENGTH _fields _field_count)
            # The optional fields, in the order CorpusGenRun.cmake names them: forms, combinations,
            # manifest checks, anchored percent, form mix, stderr.
            foreach(_index IN ITEMS 4 5 6 7 8 9)
                set(_field_${_index} "")
                if(_field_count GREATER ${_index})
                    list(GET _fields ${_index} _field_${_index})
                endif()
            endforeach()
            set(_test hipdnn_corpus_gen_cli_run_${_name})
            add_test(NAME ${_test}
                COMMAND ${CMAKE_COMMAND} "-DTOOL=$<TARGET_FILE:hipdnn_corpus_gen_tool>"
                        "-DCLI_ARGS=${_args}" "-DEXPECTED_EXIT=${_exit}"
                        "-DEXPECTED_GRAPHS=${_graphs}" "-DEXPECTED_FORMS=${_field_4}"
                        "-DEXPECTED_COMBINATIONS=${_field_5}"
                        "-DEXPECTED_MANIFEST=${_field_6}"
                        "-DEXPECTED_ANCHORED_PERCENT=${_field_7}"
                        "-DEXPECTED_FORM_MIX=${_field_8}"
                        "-DEXPECTED_STDERR=${_field_9}"
                        "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/${_test}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CorpusGenRun.cmake")
            set_tests_properties(${_test} PROPERTIES TIMEOUT 120)
            if(DEFINED TEST_ENVIRONMENT_MODIFICATION)
                set_tests_properties(${_test} PROPERTIES
                    ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
            endif()
            _apply_hipdnn_test_category_labels(${_test})
        endforeach()

        # The engine runs need no device: the engine's applicability is asked of the plugin,
        # not of a device-ranked list, so they must pass where none is visible.
        foreach(_test IN ITEMS hipdnn_corpus_gen_cli_run_engine
                               hipdnn_corpus_gen_cli_run_engine_beside_another_plugin)
            set_property(TEST ${_test} APPEND PROPERTY
                ENVIRONMENT_MODIFICATION "HIP_VISIBLE_DEVICES=set:-1")
        endforeach()

        # Corpora compared by content key: an excluded corpus shares no graph with the one
        # excluding it, and a seed reproduces its corpus. And compared byte for byte: one
        # search at --threads 1 and 4, without an engine (sdpa_fwd's many combinations) and
        # with the test plugin's (a handle per thread).
        set(_matmul_args "--without-engine,--operations,${_operations_dir},--operation,matmul,--count,6")
        foreach(_pair IN ITEMS
                "exclude|exclude|${_matmul_args}"
                "seed|seed|${_matmul_args}"
                "threads_without_engine|threads|--without-engine,--operations,${_operations_dir},--operation,sdpa_fwd,--per-combination,2,--count,40"
                "threads_engine|threads|--plugin-dir,${HIPDNN_TEST_PLUGIN_DIR}/default,--engine-name,TEST_GOOD_DEFAULT_ENGINE,--operations,${_operations_dir},--operation,matmul,--budget,200,--count,40")
            string(REPLACE "|" ";" _fields "${_pair}")
            list(GET _fields 0 _name)
            list(GET _fields 1 _mode)
            list(GET _fields 2 _args)
            set(_test hipdnn_corpus_gen_cli_${_name})
            add_test(NAME ${_test}
                COMMAND ${CMAKE_COMMAND} "-DTOOL=$<TARGET_FILE:hipdnn_corpus_gen_tool>"
                        "-DCLI_ARGS=${_args}"
                        "-DMODE=${_mode}"
                        "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/${_test}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CorpusGenPair.cmake")
            set_tests_properties(${_test} PROPERTIES TIMEOUT 120)
            if(DEFINED TEST_ENVIRONMENT_MODIFICATION)
                set_tests_properties(${_test} PROPERTIES
                    ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
            endif()
            _apply_hipdnn_test_category_labels(${_test})
        endforeach()
        set_property(TEST hipdnn_corpus_gen_cli_threads_engine APPEND PROPERTY
            ENVIRONMENT_MODIFICATION "HIP_VISIBLE_DEVICES=set:-1")

        # These tests run CMake driver scripts, not a gtest executable, so add_hipdnn_test()
        # does not track their run-time prerequisites: the tool and, for the engine runs, the
        # test plugins whose engines it is offered. Build-tree only, as
        # hipdnn_list_engines_smoke.
        set(CHECK_DEPENDS_GLOBAL ${CHECK_DEPENDS_GLOBAL} hipdnn_corpus_gen_tool
            ${TEST_GOOD_DEFAULT_PLUGIN_NAME} hipdnn_corpus_gen_two_test_plugins
            CACHE INTERNAL "Accumulated global dependencies for test name validation" FORCE
        )
    endif()
endif()

if(NOT HIPDNN_SKIP_TESTS)
    add_subdirectory(tests)
endif()
