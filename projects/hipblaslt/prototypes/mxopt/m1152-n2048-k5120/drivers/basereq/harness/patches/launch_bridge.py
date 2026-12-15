# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reconstruct a generated prototype launch from a fresh production capture.

Copy common arguments by their AMDGPU metadata names, retain captured pointers,
and replace only explicitly recorded launch/StreamK settings. No assembly edit.
"""
import copy
import struct
from pathlib import Path
import msgpack
import yaml


def elf_metadata(path):
    data = Path(path).read_bytes()
    assert data[:5] == b'\x7fELF\x02'
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum = struct.unpack_from('<HH', data, 0x3a)
    kernels = []
    for i in range(shnum):
        sec = struct.unpack_from('<IIQQQQIIQQ', data, shoff+i*shentsize)
        if sec[1] != 7:
            continue
        pos, end = sec[4], sec[4]+sec[5]
        while pos < end:
            namesz, descsz, typ = struct.unpack_from('<III', data, pos)
            pos += 12
            name = data[pos:pos+namesz].rstrip(b'\0')
            pos += (namesz+3)//4*4
            desc = data[pos:pos+descsz]
            pos += (descsz+3)//4*4
            if name == b'AMDGPU' and typ == 32:
                kernels.extend(msgpack.unpackb(desc, raw=False, strict_map_key=False).get('amdhsa.kernels', []))
    if kernels:
        return {'amdhsa.kernels': kernels}
    raise ValueError(f'No AMDGPU metadata: {path}')


def canonical(name):
    key = name.lower().replace(' ', '').replace('_', '')
    # UseBeta=False keeps the same four-byte ABI slot under the name betapad.
    # DataParallel names the same persistent workgroup-stride argument PersistentGrid.
    return {'betapad':'beta', 'persistentgrid':'skgrid'}.get(key, key)


def adapt(original, code, settings):
    source = Path(code).read_text()
    text = source.split('.amdgpu_metadata', 1)[1].split('.end_amdgpu_metadata', 1)[0]
    new = yaml.safe_load(text)['amdhsa.kernels'][0]
    old = next(k for k in elf_metadata(original.elf)['amdhsa.kernels']
               if k['.name'] == original.meta['name'])
    oldargs = {canonical(a['.name']):a for a in old['.args']}
    newargs = {canonical(a['.name']):a for a in new['.args']}
    size = max(a['.offset']+a['.size'] for a in newargs.values())
    ka = bytearray(size)
    for name, arg in newargs.items():
        previous = oldargs[name]
        assert arg['.size'] == previous['.size'], (name, arg, previous)
        ka[arg['.offset']:arg['.offset']+arg['.size']] = original.kernarg[previous['.offset']:previous['.offset']+previous['.size']]
    patches = dict(settings.get('args', {}))
    if settings.get('streamk'):
        sk = settings['streamk']
        m, n, k, mt0, mt1, du, grid = (sk[key] for key in ('m','n','k','mt0','mt1','du','grid'))
        tiles = ((m+mt0-1)//mt0)*((n+mt1-1)//mt1)
        iters = (k+du-1)//du
        # Exact MagicDivision.hpp Algorithm 2 results for the case-study divisors.
        if iters in (10, 20, 40):
            magic, shift = {10:(0xcccccccd,3),20:(0xcccccccd,4),40:(0xcccccccd,5)}[iters]
        else:   # coverage: same round-up rule as the table (shift = ceil(log2 d) - 1, magic = ceil(2^(32+shift) / d))
            shift = max(0, (iters - 1).bit_length() - 1); magic = min(0xffffffff, -(-(1 << (32 + shift)) // iters))
        sktiles = min(grid, tiles) if tiles%grid else grid
        patches.update(ItersPerTile=iters, MagicNumberItersPerTile=magic,
                       MagicShiftItersPerTile=shift | ((1<<29) if sk.get('uniform',False) else 0),
                       SKItersPerWG=(sktiles*iters//grid)//max(1,256//du)*max(1,256//du), skGrid=grid, skTiles=sktiles)
    for name, value in patches.items():
        arg = newargs[canonical(name)]
        assert arg['.size'] == 4, (name,arg)
        struct.pack_into('<I', ka, arg['.offset'], value)
    cap = copy.copy(original)
    cap.kernarg = bytes(ka)
    cap.words = []
    for off,kind,key,delta in original.words:
        previous = next(a for a in oldargs.values() if a['.offset']<=off<a['.offset']+a['.size'])
        name = canonical(previous['.name'])
        if name in newargs:
            cap.words.append((newargs[name]['.offset']+off-previous['.offset'],kind,key,delta))
    cap.meta = dict(original.meta, name=new['.name'], kernarg_size=size,
                    block=settings['block'], grid=settings['grid'], params_launch=False, args=[])
    cap.reconstructed_launch = dict(settings=settings, argument_patches=patches,
                                   original_kernel=original.meta['name'], prototype_kernel=new['.name'])
    return cap
