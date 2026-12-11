# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from .KernelWriterBase import KernelWriterBase

COMM_WAIT_KERNEL_NAME = "CommWait_GemmA2A"


class KernelWriterCommWait(KernelWriterBase):

    def __init__(self):
        super().__init__()

        self.language = "HIP"
        self.kernelName = self.getKernelName()

    @staticmethod
    def kernelName():
        return COMM_WAIT_KERNEL_NAME

    def getKernelName(self):
        return KernelWriterCommWait.kernelName()

    def functionSignature(self):
        from .Components.Signature import FUSED_A2A_MAX_RANKS

        sig = 'extern "C" __global__ void __launch_bounds__(%d)\n' % FUSED_A2A_MAX_RANKS
        sig += "%s(unsigned int* flagBlock, unsigned int world, unsigned int skip)" % self.kernelName
        return sig

    def kernelBody(self):
        from .Components.Signature import FUSED_A2A_OUTBOUND_OFFSET

        poll = "while(__hip_atomic_load(%s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) %s)"
        clear = "__hip_atomic_store(%s, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);"
        kStr = "{\n"
        kStr += "    if(skip != 0u)\n"
        kStr += "        return;\n"
        kStr += "    const unsigned int lane = threadIdx.x;\n"
        kStr += "    if(lane < world)\n"
        kStr += "    {\n"
        kStr += "        " + poll % ("flagBlock + lane", "!= 1u") + ";\n"
        kStr += "        " + clear % "flagBlock + lane" + "\n"
        kStr += "    }\n"
        kStr += "    if(lane == 0u)\n"
        kStr += "    {\n"
        kStr += "        unsigned int* outbound = flagBlock + %du;\n" % (FUSED_A2A_OUTBOUND_OFFSET // 4)
        kStr += "        " + poll % ("outbound", "!= world") + ";\n"
        kStr += "        " + clear % "outbound" + "\n"
        kStr += "    }\n"
        kStr += "}\n"
        return kStr

    def getHeaderFileString(self):
        return self.functionSignature() + ";\n"

    def getSourceFileString(self):
        return (0, "\n" + self.functionSignature() + "\n" + self.kernelBody())
