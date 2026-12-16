# RUN: %stinkytofu-opt --arch gfx1250 %s -O1 --keep-authored=nop,mov,reuse --optimization-pipeline=fmha-minimal --emit-asm 2>&1
# XFAIL
#
# fmha-minimal runs only at OptLevel 0, since it drops the passes -O1 adds. As for any caller,
# the gfx1250 pipeline builder refuses the module with every reason in one message and aborts
# (exit status 134 from the shell), which XFAIL notes but does not check. No tile flags are
# needed: the refusal comes before Backend's tile check.
#
# CHECK: FATAL ERROR: OptimizationPipeline 'fmha-minimal' refused: OptLevel is 1, must be 0. Unset OptimizationPipeline to run the full gfx1250 pipeline.

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text

optimization_pipeline:
    s_endpgm
