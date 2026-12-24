// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <rocRoller/GPUArchitecture/GPUInstructionInfo.hpp>
#include <rocRoller/Scheduling/Observers/WaitState/MFMA/CMPXWriteExec.hpp>

namespace rocRoller
{
    namespace Scheduling
    {
        void CMPXWriteExec::observeHazard(Instruction const& inst)
        {
            if(trigger(inst))
            {
                // Keep EXEC alive while the generator runs: it holds only `this`.
                auto exec = m_context.lock()->getEXEC();
                for(auto const& regId : exec->getRegisterIds())
                {
                    (*m_hazardMap)[regId].push_back(
                        WaitStateHazardCounter(getMaxNops(inst), writeTrigger()));
                }
            }
        }

        int CMPXWriteExec::getMaxNops(Instruction const& inst) const
        {
            return m_maxNops;
        }

        bool CMPXWriteExec::trigger(Instruction const& inst) const
        {
            return GPUInstructionInfo::isVCMPX(inst.getOpCode());
        };

        int CMPXWriteExec::getNops(Instruction const& inst) const
        {
            if(GPUInstructionInfo::isMFMA(inst.getOpCode())
               || (m_checkACCVGPR && GPUInstructionInfo::isACCVGPRWrite(inst.getOpCode())))
            {
                return checkRegister(m_context.lock()->getEXEC()).value_or(0);
            }
            return 0;
        }
    }
}
