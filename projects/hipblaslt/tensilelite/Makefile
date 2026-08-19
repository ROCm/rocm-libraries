# ########################################################################
# Copyright (C) 2024 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# ########################################################################

# ------------------------------------------------------------------------
#
# Usage:
#
# Assuming one runs the following TensileLite command:
#
#   python -m tensilelite run <yaml> tensile-out
#
# One can invoke make from the directory containing this Makefile as follows:
#
# make co TENSILE_OUT=tensile-out
#
# where TENSILE_OUT is the relative path to the tensile output directory.
#
# The Makefile will set the target based on the name of the co files in
# the library directory and sets a default wavefront flag but each of
# these can be customized as follows:
#
# make co TENSILE_OUT=tensile-out ARCH="gfx942:xnack-" WAVEFRONTSIZE="-mno-wavefrontsize64"
#
# In addition, we provide AS and ASM_ARGS, and LD and LINK_ARGS as customization
# points for the assemble and link step respectively.
# ------------------------------------------------------------------------

ROCM_PATH ?= /opt/rocm
AS := $(ROCM_PATH)/bin/amdclang++
LDD := $(ROCM_PATH)/bin/amdclang++
WAVE ?= 64
WAVEFRONTSIZE ?= $(if $(WAVE:32=),-mwavefrontsize64, -mno-wavefrontsize64)

# Enable true16 on all gfx11*/gfx12* (NoSDWA); gfx10* stays fake16.
TRUE16_FEATURE :=
ifneq ($(filter gfx11% gfx12%,$(TARGET_ARCH)),)
	TRUE16_FEATURE += -Xclangas -target-feature -Xclangas +real-true16
endif

# One directory up, without the trailing slash $(dir) leaves, so it composes.
# Used to walk from a file back to the caches/<key>/source holding it, one per
# architecture. When two architectures share an ISA both trees sit under one
# caches/ and their assembly carries the same basenames -- only the machine code
# differs -- so a wildcard would assemble one architecture's kernels for the
# other and link both into each code object.
up = $(patsubst %/,%,$(dir $(1)))

.SECONDEXPANSION:
co: COFILES = $(shell find ${TENSILE_OUT}/1_BenchmarkProblems/*/00_Final/caches/*/source/library -name '*.co')
co: $$(COFILES)

.SECONDEXPANSION:
# $@ is <...>/caches/<key>/source/library/<arch>/TensileLibrary_<arch>.co
${TENSILE_OUT}/1_BenchmarkProblems%.co: PROBLEM  = $(firstword $(subst /, ,$*))
                                        SOURCEDIR = $(call up,$(call up,$(call up,$@)))
                                        SRCFILES = $(shell find $(SOURCEDIR)/build_tmp -path '*/assembly/*' -name '*.s')
                                        OBJFILES = $(patsubst %.s,%.o,$(SRCFILES))
${TENSILE_OUT}/1_BenchmarkProblems%.co: $$(OBJFILES)
	@echo relinking $(PROBLEM) $(lastword $(subst /, ,$@))
	@$(LDD) -target amdgcn-amd-amdhsa -Xlinker --build-id=sha1 ${TRUE16_FEATURE} ${LINK_ARGS} -o $@ $^

# $@ is <...>/caches/<key>/source/build_tmp/<scratch>/assembly/<kernel>.o
%.o: SOURCEDIR = $(call up,$(call up,$(call up,$(call up,$@))))
     COFILE = $(shell find $(SOURCEDIR)/library -name '*.co')
     ARCH ?= $(subst .co,,$(subst TensileLibrary_,,$(lastword $(subst /, ,$(COFILE)))))
%.o: %.s
	@echo rebuilding $(lastword $(subst /, ,$@)) for $(ARCH)
	$(AS) -x assembler -target amdgcn-amd-amdhsa -mcode-object-version=$(if $(filter gfx1250%,$(ARCH)),5,4) -mcpu=$(ARCH) ${WAVEFRONTSIZE} ${ASM_ARGS} ${TRUE16_FEATURE} -c -o $@ $^
