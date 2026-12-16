# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --optimization-pipeline=fmha-minimal --emit-asm 2>&1
# XFAIL
#
# fmha-minimal runs none of the passes KeepAuthored gates, so it takes only a KeepAuthored that
# names nop, mov and reuse. stinkytofu-opt does not fill that in: without --keep-authored the
# module's KeepAuthored is empty, the gfx1250 pipeline builder refuses it and the process aborts
# (exit status 134 from the shell), which XFAIL notes but does not check.
#
# CHECK: FATAL ERROR: OptimizationPipeline 'fmha-minimal' refused: KeepAuthored is '', must name nop, mov and reuse. Unset OptimizationPipeline to run the full gfx1250 pipeline.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text

optimization_pipeline:
    s_endpgm
