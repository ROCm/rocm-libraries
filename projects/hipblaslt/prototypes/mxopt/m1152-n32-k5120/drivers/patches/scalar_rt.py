# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Validate non-unit scalar scale pointers through the existing strict replay."""
from pathlib import Path
import json,runpy,struct,sys,yaml
import torch,lab,replay
original=replay.check_variant
values=(1.25,-0.5)
def check(v,ref,golden,repeat):
    assert v.source is not None
    metadata=yaml.safe_load(v.source.read_text().split('.amdgpu_metadata',1)[1].split('.end_amdgpu_metadata',1)[0])
    args={a['.name']:a for a in metadata['amdhsa.kernels'][0]['.args']}
    tensors=[torch.tensor([x],device='cuda',dtype=torch.float32) for x in values]
    prior=v.kernarg
    def kernarg(slot,y,tmps):
        ka=bytearray(prior(slot,y,tmps))
        for name,tensor in zip(('AddressScaleA','AddressScaleB'),tensors):struct.pack_into('<Q',ka,args[name]['.offset'],tensor.data_ptr())
        return bytes(ka)
    v.kernarg=kernarg
    v.scalar_scale_keep=tensors
    result=original(v,ref*(values[0]*values[1]),golden,repeat)
    result['scalar_scale_values']=values
    return result
replay.check_variant=check
runpy.run_path(str(Path(__file__).with_name('rt.py')),run_name='__main__')
