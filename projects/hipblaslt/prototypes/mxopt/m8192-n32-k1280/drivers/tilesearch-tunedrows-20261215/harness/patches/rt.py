# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Full-CI paired replay with per-slot activations/scales/weights, strict FP32 checks, deterministic repeats, stress and guard probes.

PyTorch Y[N,M] = X[N,K] @ W[M,K].T; the reported hipBLASLt descriptor dimensions are M=output features, N=tokens, K=input features. Fresh captures come from the complete CI ROCm prefix. Unmodified stock assembly uses metadata-name argument bridging, with source-specific launch settings. The comparator is the plain AITER FlyDSL call with its shipped vLLM config table. Each private container exposes one assigned physical GPU as logical GPU 0; RT_BUS selects its telemetry device.
"""
import os, sys, json, time, threading, argparse
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture, lab, replay
from launch_bridge import adapt
from aiter.ops.shuffle import shuffle_weight

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['check', 'time', 'once', 'dump', 'tstamp', 'ptime'])
p.add_argument('cap'); p.add_argument('--out', required=True)
p.add_argument('--v', action='append', default=[]); p.add_argument('--fly', action='append', default=[])
p.add_argument('--flyk', action='append', default=[]); p.add_argument('--num', type=int, default=30)
p.add_argument('--negative', action='store_true'); p.add_argument('--quick', action='store_true')
p.add_argument('--no-real', action='store_true'); p.add_argument('--iters', type=int, default=12)
p.add_argument('--bus', default=os.environ.get('RT_BUS', 'e8'))
a = p.parse_args()
if a.fly or a.flyk: raise ValueError('casefix measurements require the plain AITER FlyDSL call with its shipped vLLM config')


class Monitor:
    def __init__(self, bus):
        self.root = Path('/sys/bus/pci/devices') / f'0000:{bus}:00.0'; self.samples = []; self.stop = threading.Event()
    def sample(self):
        hw = next((self.root / 'hwmon').glob('hwmon*')); row = {'t': time.time()}
        for k, f in (('power_uw', hw / 'power1_input'), ('cap_uw', hw / 'power1_cap'), ('sclk_hz', hw / 'freq1_input'),
                     ('mclk_hz', hw / 'freq2_input'), ('busy', self.root / 'gpu_busy_percent'), ('temp_mc', hw / 'temp1_input')):
            try: row[k] = int(f.read_text())
            except (OSError, ValueError): row[k] = None
        self.samples.append(row)
    def run(self):
        while not self.stop.is_set(): self.sample(); self.stop.wait(float(os.environ.get('RT_MON_DT', 0.2)))
    def __enter__(self): self.th = threading.Thread(target=self.run, daemon=True); self.th.start(); return self
    def __exit__(self, *x): self.stop.set(); self.th.join()
    def summary(self):
        def st(k, s=1.0):
            v = sorted(r[k] / s for r in self.samples if r.get(k) is not None)
            return {'n': len(v), 'min': v[0], 'median': v[len(v) // 2], 'max': v[-1]} if v else None
        return {'power_w': st('power_uw', 1e6), 'cap_w': st('cap_uw', 1e6), 'sclk_mhz': st('sclk_hz', 1e6),
                'mclk_mhz': st('mclk_hz', 1e6), 'busy_pct': st('busy'), 'temp_c': st('temp_mc', 1e3)}


GUARD_KEEP = []
def guard_copy(t, pad):
    """hazsweep: copy t into a buffer whose last byte + pad + 1 is the first byte of a reserved but UNMAPPED virtual range
    (hipMemAddressReserve + hipMemCreate/hipMemMap of only the leading part), so any read more than pad bytes past the
    end of t faults ("Memory access fault"). pad = 0: the tensor ends exactly at the unmapped boundary."""
    import ctypes
    hip = ctypes.CDLL('libamdhip64.so')
    class Loc(ctypes.Structure): _fields_ = [('type', ctypes.c_int), ('id', ctypes.c_int)]
    class Prop(ctypes.Structure):
        _fields_ = [('type', ctypes.c_int), ('requestedHandleType', ctypes.c_int), ('location', Loc), ('win32HandleMetaData', ctypes.c_void_p),
                    ('compressionType', ctypes.c_ubyte), ('gpuDirectRDMACapable', ctypes.c_ubyte), ('usage', ctypes.c_ushort), ('reserved', ctypes.c_ubyte * 4)]
    class Desc(ctypes.Structure): _fields_ = [('location', Loc), ('flags', ctypes.c_int)]
    dev = torch.cuda.current_device()
    prop = Prop(); prop.type = 1; prop.location = Loc(1, dev)   # hipMemAllocationTypePinned, hipMemLocationTypeDevice
    gran = ctypes.c_size_t(); assert hip.hipMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0) == 0
    G = gran.value; n = t.numel() * t.element_size(); size = -(-(n + pad) // G) * G
    res = ctypes.c_void_p(); assert hip.hipMemAddressReserve(ctypes.byref(res), ctypes.c_size_t(size + 128 * G), ctypes.c_size_t(0), ctypes.c_void_p(0), ctypes.c_ulonglong(0)) == 0
    ptr = ctypes.c_void_p(res.value + 64 * G)   # unmapped reserved ranges on both sides of the mapping
    h = ctypes.c_void_p(); assert hip.hipMemCreate(ctypes.byref(h), ctypes.c_size_t(size), ctypes.byref(prop), ctypes.c_ulonglong(0)) == 0
    assert hip.hipMemMap(ptr, ctypes.c_size_t(size), ctypes.c_size_t(0), h, ctypes.c_ulonglong(0)) == 0
    desc = Desc(Loc(1, dev), 3)   # read/write
    assert hip.hipMemSetAccess(ptr, ctypes.c_size_t(size), ctypes.byref(desc), ctypes.c_size_t(1)) == 0
    class Arr:
        def __init__(s, p, nb): s.__cuda_array_interface__ = {'shape': (nb,), 'typestr': '|u1', 'data': (p, False), 'version': 2}
    # RT_GUARD_HEAD=1: the tensor starts pad bytes after the mapped start (reads BEFORE the tensor fault)
    start = ptr.value + pad if os.environ.get('RT_GUARD_HEAD') else ptr.value + size - pad - n
    g = torch.as_tensor(Arr(start, n), device='cuda')
    assert g.data_ptr() == start
    g.copy_(t.contiguous().view(torch.uint8).flatten()); torch.cuda.synchronize()
    GUARD_KEEP.append((ptr, h, g))
    print('GUARD', f'{n} bytes at {start:#x}, mapped end {ptr.value + size:#x}, pad {pad}, granularity {G}', flush=True)
    return g.view(t.dtype).view(t.shape)

fixture.setup_environment()
original = fixture.logical_inputs; saved = {}
def logical(data, backend):
    x, w, sw = original(data, 'flydsl'); saved.update(x=x, w=w, sw=sw); return x, w, sw
fixture.logical_inputs = logical  # 32x32-block weight scale exponents for every backend (close512 probe)
realhip, roles, ref, info = fixture.build('hipbmm', 'probe', 1)
r = roles(0); w = saved['w']
cap = lab.Capture(a.cap); assert tuple(cap.roles['Y']['shape']) == (fixture.T, fixture.H2)
cap.ref = ref; cap.golden = realhip[0](); torch.cuda.synchronize()
_slot_bytes = r['W'].numel() * r['W'].element_size() + r['SW'].numel() * r['SW'].element_size() + \
    ((r['X'].numel() * r['X'].element_size() + r['SX'].numel() * r['SX'].element_size()) if os.environ.get('RT_XROT') else 0)
ns = int(os.environ.get('RT_SLOTS') or (4 if a.mode == 'check' else min(96, max(4, -(-400 * 2**20 // _slot_bytes)))))
plain = [{'W': r['W'].view(torch.uint8).clone(), 'SW': r['SW'].view(torch.uint8).clone()} for _ in range(ns)]
pre = [{'W': shuffle_weight(w, (16, 16)).view(torch.uint8).clone(), 'SW': plain[i]['SW']} for i in range(ns)]
XROT = bool(os.environ.get('RT_XROT'))   # coverage: every slot also has its own activation + activation-scale copy
if XROT:
    for i in range(ns):
        xs = {'X': r['X'].view(torch.uint8).clone(), 'SX': r['SX'].view(torch.uint8).clone()}
        plain[i].update(xs); pre[i].update(xs)
functions, validators = {}, {}
# coverage: FlyDSL fixture built once up front; its per-slot compact 32x32 weight-scale tensors are the SW of 'pc' variants
# (hipBLASLt-side kernels that read FlyDSL's scale format) and of the FlyDSL calls (same tensors).
fcalls, froles, fref, finfo = fixture.build('flydsl', 'probe', ns)
compact = [froles(i)['SW'].contiguous().view(torch.uint8) for i in range(ns)]
record = {'shape': [fixture.T, fixture.H2, fixture.H1], 'mode': a.mode, 'slots': ns, 'argv': sys.argv, 'check': {}, 'variants': {}}
import hashlib as _hash, importlib.metadata as _metadata
record['software'] = dict(torch=torch.__version__,torch_hip=torch.version.hip,flydsl=_metadata.version('flydsl'),aiter='78f416704fa989cc9db3765bcdccc10f89e8afb8',physical_gpu=os.environ.get('DEVBASE_GPU'),script_sha256={str(p):_hash.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(fixture.__file__),Path(replay.__file__),Path(lab.__file__)]})
record['software']['mapped_hipblaslt'] = sorted({str(Path(l.split()[-1]).resolve()) for l in Path('/proc/self/maps').read_text().splitlines() if 'libhipblaslt.so' in l})
record['software']['mapped_hipblaslt_sha256'] = {p:_hash.sha256(Path(p).read_bytes()).hexdigest() for p in record['software']['mapped_hipblaslt']}
from aiter.ops import gemm_op_a8w8 as _op
record['flydsl_config'] = _op.get_mxscale_bpreshuffle_config(fixture.T,fixture.H2,fixture.H1,'32x32')

def assert_check(out, reference):
    res = fixture.strict_check(out, reference); assert res['ok'], res
for spec in a.v:
    if os.environ.get('RT_DEBUG_PROD'):
        pv = lab.Variant('prod', cap, None, nslots=1); pv.launch(0); torch.cuda.synchronize(); print('DBG prod ok', flush=True)
    label, rest = spec.split('=', 1); layout, code, grid, word, *xo = rest.split(':')
    # coverage: optional 5th field, comma-separated k=v: block=N, relayout=1|2 (skinny custom-kernel captures: no metadata
    # bridge; the custom 96-byte kernarg is reordered), p32=OFF/VAL (patch a kernarg dword), info0=, nosk=1
    xo = dict(kv.split('=', 1) for kv in xo[0].split(',')) if xo and xo[0] else {}
    # kernel info0 = GSU | StaggerU << 16: the production SK capture carries 0; these non-SK kernels need GSU = 1
    # (GSU != 1 skips the epilogue argument loads and takes the GSU workspace paths).
    vcap = lab.Capture(xo['cap']) if 'cap' in xo else cap
    vcap.ref, vcap.golden = cap.ref, cap.golden
    if code == 'prod':   # the captured production launch itself (code object and kernarg as captured)
        c, code, c.reconstructed_launch = vcap, None, None
    elif xo.get('asis'):   # code object replaced, the captured production launch (kernarg, grid, block) kept as is
        import copy; c = copy.copy(vcap); c.reconstructed_launch = dict(asis=True)
        if xo.get('asisgrid'):
            import struct
            c.meta = dict(c.meta, grid=[int(grid),1,1], block=[int(xo.get('block',64)),1,1])
            ka_ = bytearray(c.kernarg)
            for pv in xo.get('p32','').split('+'):
                if pv:
                    off_, val_ = pv.split('/'); struct.pack_into('<I',ka_,int(off_),int(val_,0))
            c.kernarg = bytes(ka_)
    elif 'relayout' in xo:
        import copy, struct, relayout
        c = copy.copy(cap); c.meta = dict(cap.meta, grid=[int(grid), 1, 1], block=[int(xo.get('block', 64)), 1, 1])
        relayout.apply(c, int(xo['relayout'])); c.reconstructed_launch = dict(relayout=xo)
        if 'p32' in xo:
            ka_ = bytearray(c.kernarg)
            for pv in xo['p32'].split('+'):
                o_, v_ = pv.split('/'); struct.pack_into('<I', ka_, int(o_), int(v_, 0))
            c.kernarg = bytes(ka_)
    else:
        st_ = {}
        if 'sk' in xo:   # StreamK launch fields (launch_bridge): sk=m/n/k/mt0/mt1/du/uniform
            m_, n_, k_, a_, b_, du_, u_, *g_ = xo['sk'].split('/')   # optional 8th field: StreamK grid if it differs from the launch grid
            st_ = {'streamk': dict(m=int(m_), n=int(n_), k=int(k_), mt0=int(a_), mt1=int(b_), du=int(du_), grid=int(g_[0]) if g_ else int(grid), uniform=u_ == '1')}
        argp_ = {k_[4:].replace('_', ' '): int(v_, 0) for k_, v_ in xo.items() if k_.startswith('arg.')}
        import yaml as _y
        _an = {a_['.name'].lower().replace(' ', '').replace('_', '') for a_ in _y.safe_load(Path(code).read_text().split('.amdgpu_metadata', 1)[1].split('.end_amdgpu_metadata', 1)[0])['amdhsa.kernels'][0]['.args']}
        if 'skgrid' not in _an: xo['nosk'] = '1'   # non-StreamK kernel: no skGrid / skTiles arguments
        c = adapt(vcap, code, {**st_, 'block': [int(xo.get('block', 256)), 1, 1], 'grid': [int(grid), 1, 1],
                              'args': {'numWG': int(grid), 'kernel info1': int(word, 0), 'kernel info0': int(xo.get('info0', os.environ.get('RT_INFO0', '0')), 0),
                                       **({} if (os.environ.get('RT_NOSK') or xo.get('nosk') or st_) else {'skGrid': int(grid), 'skTiles': int(grid)}), **argp_}})
    c.ref, c.golden = cap.ref, cap.golden
    v = lab.Variant(label, c, code, nslots=1)
    if label == 'prod': prod_variant = v
    if code is None:
        # Preserve every per-invocation reset recorded in the production call.
        import re as _re, ctypes as _ct
        resets = []
        armed_trace = (vcap.dir/'launches.log').read_text().split('# armed=1',1)[1].split('# armed=0',1)[0]
        for line in armed_trace.splitlines():
            match = _re.search(r'memset(?:D32)?Async ptr=(0x[0-9a-f]+) val=(\d+) (?:bytes|count)=(\d+)',line)
            if not match: continue
            address,value,length = int(match[1],16),int(match[2]),int(match[3])
            is32 = 'memsetD32Async' in line
            for j,b in enumerate(vcap.meta['buffers']):
                if j in v.bufs and b['base'] <= address < b['base']+b['size']:
                    resets.append((j,address-b['base'],value,length,is32));break
        original_launch = v.launch
        def with_resets(slot=0, v=v, resets=resets, original_launch=original_launch):
            for j,offset,value,length,is32 in resets:
                fn = lab._hip.hipMemsetD32Async if is32 else lab._hip.hipMemsetAsync
                error = fn(_ct.c_void_p(v.bufs[j].data_ptr()+offset),_ct.c_int(value),_ct.c_size_t(length),_ct.c_void_p(torch.cuda.current_stream().cuda_stream))
                lab._chk(error,'captured per-call reset')
            return original_launch(slot)
        v.launch = with_resets
        record['variants'].setdefault(label,{})['captured_resets'] = resets
    v.shared = {} if XROT else {'X': r['X'].view(torch.uint8), 'SX': r['SX'].view(torch.uint8)}
    v.slots = [dict(s) for s in (pre if layout in ('p', 'pc') else plain)]
    if layout in ('pc', 'plc', 'c'):
        for i_, s_ in enumerate(v.slots): s_['SW'] = compact[i_]
    if a.negative:
        for s in v.slots: s['SW'] = torch.roll(s['SW'], 1)
    if os.environ.get('RT_GUARD'):   # hazsweep: out-of-bounds read probe (see guard_copy)
        roles_, pad_ = os.environ['RT_GUARD'].split(':'); pad_ = int(pad_)
        for d_ in [v.shared] + v.slots:
            for k_ in roles_.split(','):
                if k_ in d_:
                    print('GUARD_ROLE',label,k_,flush=True)
                    d_[k_] = guard_copy(d_[k_], pad_)
    if os.environ.get('RT_DEBUG'):
        for k, t in {**v.shared, **v.slots[0]}.items():
            print('DBG', k, hex(t.data_ptr()), tuple(t.shape), t.stride(), t.is_contiguous(), t.numel() * t.element_size(), cap.roles[k]['nbytes'], cap.roles[k]['shape'], flush=True)
        y = torch.empty(v.y['nbytes'], dtype=torch.uint8, device='cuda'); ka = v.kernarg(0, y, {})
        print('DBG Y', hex(y.data_ptr()), 'ka', ka.hex(), 'meta', {k: c.meta[k] for k in ('grid', 'block', 'shmem', 'api', 'flags', 'kernarg_size')}, v.hsaco, flush=True)
        print('DBG v.cap is c', v.cap is c, v.cap.meta['grid'], len(v.template), flush=True)
        v.launch(0); torch.cuda.synchronize(); print('DBG launch ok', flush=True)
    record['variants'][label] = dict(v.info(), layout=layout, grid=int(grid), wgm_word=hex(int(word, 0)),
                                     reconstructed=c.reconstructed_launch)
    if code is None: record['variants'][label]['captured_resets'] = resets
    if code is not None and not str(code).endswith('.s'):
        import hashlib
        record['variants'][label]['source_sha256'] = hashlib.sha256(Path(code).read_bytes()).hexdigest()
        record['variants'][label]['source_file'] = str(code)
    # every timed call reads its own weight slot: distinct W/SW pointers in the kernargs of all slots (n2048b check)
    import struct as _st
    _y = torch.empty(v.y['nbytes'], dtype=torch.uint8, device='cuda'); _wp = set(); _sp = set()
    for _i in range(len(v.slots)):
        _ka = v.kernarg(_i, _y, {})
        for off, kind, key, _d in c.words:
            if key == 'W': _wp.add(_st.unpack_from('<Q', _ka, off)[0])
            if key == 'SW': _sp.add(_st.unpack_from('<Q', _ka, off)[0])
    _xp = set(); _sxp = set()
    for _i in range(len(v.slots)):
        _ka = v.kernarg(_i, _y, {})
        for off, kind, key, _d in c.words:
            if key == 'X': _xp.add(_st.unpack_from('<Q', _ka, off)[0])
            if key == 'SX': _sxp.add(_st.unpack_from('<Q', _ka, off)[0])
    record.setdefault('slot_check', {})[label] = {'slots': len(v.slots), 'distinct_W_ptrs': len(_wp), 'distinct_SW_ptrs': len(_sp), 'distinct_X_ptrs': len(_xp), 'distinct_SX_ptrs': len(_sxp),
        'W_bytes_per_slot': int(v.slots[0]['W'].numel()),
        'rotation_MiB': len(v.slots) * sum(v.slots[0][k].numel() for k in v.slots[0]) / 2**20 + sum(t.numel() for t in v.shared.values()) / 2**20}
    del _y
    if label == 'prod' or (label in ('sacL','sacR') and code == 'prod'):
        # Keep the complete production invocation, including heuristics and all
        # GPU launches, on the same guarded and rotated tensors as every variant.
        _scale_mode = __import__('aiter').HipblasLtMatmulScaleMode.BLK32_UE8M0_32_8_EXT
        def full_hipb(slot=0,v=v,mode=_scale_mode):
            d={**v.shared,**v.slots[slot]}
            x=d['X'].view(r['X'].dtype).view(r['X'].shape)
            sx=d['SX'].view(r['SX'].dtype).view(r['SX'].shape)
            w=d['W'].view(r['W'].dtype).view(r['W'].shape)
            sw=d['SW'].view(r['SW'].dtype).view(r['SW'].shape)
            return torch.ops.aiter.hipb_mm(x,w.mT,solution_index=-1,bias=None,out_dtype=torch.bfloat16,scaleA=sx,scaleB=sw,scaleA_mode=mode,scaleB_mode=mode)
        v.launch=full_hipb
        record['variants'][label]['invocation']='full live torch.ops.aiter.hipb_mm, heuristic per call'
    if a.mode == 'dump':  # diagnostic: one launch, raw Y bytes to OUT.LABEL.bin
        y = v.launch(0); torch.cuda.synchronize()
        Path(f'{a.out}.{label}.bin').write_bytes(y.contiguous().view(torch.uint8).cpu().numpy().tobytes()); print('dumped', label, flush=True)
        continue
    if a.mode in ('once', 'tstamp'):
        functions[label] = v.calls(); continue
    if label.startswith('dg'):   # diagnostic variant (wrong output by construction): timed without validation
        functions[label] = v.calls(); validators[label] = lambda out: None; record['check'][label] = 'diagnostic'; continue
    chk = replay.check_variant(v, ref, cap.golden, int(os.environ.get('RT_REPEAT', 20))); record['check'][label] = chk; print(label, chk, flush=True)
    if os.environ.get('RT_STRESS'):   # bitwise stress: N launches cycling over the slots, each compared to the production capture
        # reference: the production output when the variant is bitwise equal to it, else the variant's own slot-0 output
        g16 = cap.golden.contiguous().view(torch.int16) if chk.get('bitwise_equal_capture') else v.launch(0).contiguous().view(torch.int16).clone(); bad = 0
        chk['stress_reference'] = 'production' if chk.get('bitwise_equal_capture') else 'own slot-0 output'
        for k_ in range(int(os.environ['RT_STRESS'])):
            o_ = v.launch(k_ % len(v.slots)); bad += int(not torch.equal(o_.contiguous().view(torch.int16), g16)); del o_
        chk['stress_launches'] = int(os.environ['RT_STRESS']); chk['stress_mismatches'] = bad; print(label, 'stress', bad, 'mismatches', flush=True)
    if chk['ok'] and chk['deterministic']:
        functions[label] = v.calls(); validators[label] = lambda out: assert_check(out, ref)
if os.environ.get('RT_BITWISE_BASE') and not a.negative:
    for pair in os.environ['RT_BITWISE_BASE'].split(','):
        fixed_,base_=pair.split('=')
        equal_=True
        assert len(functions[fixed_]) == len(functions[base_])
        for f_,b_ in zip(functions[fixed_],functions[base_]):
            fo_,bo_=f_(),b_();torch.cuda.synchronize()
            equal_ &= bool(torch.equal(fo_.contiguous().view(torch.int16),bo_.contiguous().view(torch.int16)))
        record['check'][fixed_]['bitwise_equal_frozen']=equal_
        assert equal_,(fixed_,base_,'not bitwise equal')
for spec in a.fly:
    label, d = spec.split('=', 1); d, *fcode = d.split(':'); fc = lab.Capture(d)
    v = lab.Variant(label, fc, fcode[0] if fcode else None, neg='scale' if a.negative else None, nslots=ns)
    record['variants'][label] = v.info()
    if a.mode in ('once', 'tstamp'):
        functions[label] = v.calls(); continue
    fref = torch.load(Path(d) / 'ref.pt').cuda(); fgold = torch.load(Path(d) / 'out.pt').cuda()
    chk = replay.check_variant(v, fref, fgold, 20); record['check'][label] = chk; print(label, chk, flush=True)
    if chk['ok'] and chk['deterministic']:
        functions[label] = v.calls(); validators[label] = (lambda fr: (lambda out: assert_check(out, fr)))(fref)
if (not a.no_real or a.flyk) and a.mode in ('time', 'once', 'check', 'ptime'):
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8
    import types, aiter
    rb = types.SimpleNamespace(_aiter_gemm=lambda x,xs,w,ws,out: aiter.gemm_a8w8_blockscale_bpreshuffle(x,w,xs.view(torch.float8_e8m0fnu),ws.view(torch.float8_e8m0fnu),out.dtype,out=out))
    f0 = froles(0); X = r['X'].view(torch.uint8)
    same_x = torch.equal(f0['X'].view(torch.uint8), X)
    same_w = all(torch.equal(froles(i)['W'].contiguous().view(torch.uint8).flatten(), pre[i]['W'].flatten()) for i in range(ns))
    record['flydsl_binding'] = {'same_X_bytes': same_x, 'same_W_bytes': same_w}
    assert same_x and same_w, record['flydsl_binding']
    xq = X.view(f0['X'].dtype).view(f0['X'].shape); fxs = f0['SX']
    xq0, fxs0 = xq, fxs
    fxs_slots = [fxs.clone() for _ in range(ns)] if XROT else None
    e8 = torch.float8_e8m0fnu
    fly_operands = {}
    def mk(i, name):
        wt = pre[i]['W'].view(froles(i)['W'].dtype).view(froles(i)['W'].shape); ws = froles(i)['SW']
        if a.negative: ws = torch.roll(ws.contiguous().view(torch.uint8), 1).view(ws.dtype).view(ws.shape)
        xq, fxs = xq0, fxs0
        if XROT:
            xq = pre[i]['X'].view(f0['X'].dtype).view(f0['X'].shape); fxs = fxs_slots[i]
        if os.environ.get('RT_GUARD'):
            guarded_roles, pad = os.environ['RT_GUARD'].split(':'); pad = int(pad)
            if 'X' in guarded_roles.split(','): xq = guard_copy(xq, pad)
            if 'SX' in guarded_roles.split(','): fxs = guard_copy(fxs, pad)
            if 'W' in guarded_roles.split(','): wt = guard_copy(wt, pad)
            if 'SW' in guarded_roles.split(','): ws = guard_copy(ws, pad)
        fly_operands.setdefault(name, []).append(dict(X=xq, SX=fxs, W=wt, SW=ws))
        m, k = xq.shape; n = wt.shape[0]
        def call():
            out = torch.empty((fixture.T, fixture.H2), dtype=torch.bfloat16, device='cuda')
            if name is None:
                rb._aiter_gemm(xq, fxs, wt, ws, out)
            elif name.startswith('flydsl_mxfp8_8w_') or name.startswith('flydsl_mxpsh_'):
                from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950
                run_gemm_a8w8_mxfp8_gfx950(xq, wt, fxs, ws, out, kernel_name=name)
            else:
                run_bmm_a8w8_mxfp8(xq.view(m, 1, k), wt.view(1, n, k), fxs.view(e8).view(m, 1, fxs.shape[-1]),
                                   ws.view(e8).view(1, *ws.shape), out.view(m, 1, n), kernel_name=name, x_scale_transposed=False)
            return out
        return call
    specs = ([] if a.no_real else [('flydsl', None)]) + [tuple(x.split('=', 1)) for x in a.flyk]
    for label, name in specs:
        if name is not None and name.startswith('8w_'): name = 'flydsl_mxfp8_8w_256x256x128_F8_F8_B16_' + name[3:]
        elif name is not None and not name.startswith('flydsl_'): name = 'flydsl_bmm_mxfp8_mfma_' + name
        try:
            fly = [mk(i, name) for i in range(ns)]
            fo = fly[0](); torch.cuda.synchronize(); fchk = fixture.strict_check(fo, fref)
            fchk['equal_to_unbound_fixture'] = bool(torch.equal(fo, fcalls[0]()))
            for i_ in range(ns):
                c_ = fixture.strict_check(fly[i_](), fref)
                if not c_['ok']: fchk.update(ok=False, failing_slot=i_, slot_result=c_); break
            outs = [fly[0]() for _ in range(20)]; torch.cuda.synchronize()
            fchk['deterministic'] = all(torch.equal(o, outs[0]) for o in outs)
            if os.environ.get('RT_STRESS'):
                count = int(os.environ['RT_STRESS']); gold = outs[0].clone()
                bad = sum(not torch.equal(fly[k_%ns](), gold) for k_ in range(count))
                fchk.update(stress_launches=count, stress_mismatches=bad)
        except Exception as ex:
            fchk = {'ok': False, 'error': repr(ex)[:300]}
        fchk['kernel_name'] = name
        actual = fly_operands[name]
        slot_audit = {'slots': ns, **{'distinct_'+key+'_ptrs':len({r_[key].data_ptr() for r_ in actual}) for key in ['X','SX','W','SW']},
                      'bytes_per_slot':sum(t.numel()*t.element_size() for t in actual[0].values()),
                      'rotation_MiB':sum(t.numel()*t.element_size() for r_ in actual for t in r_.values())/2**20}
        record.setdefault('slot_check', {})[label] = slot_audit
        if a.mode in ('time','ptime'):
            assert XROT and slot_audit['rotation_MiB']>=400, slot_audit
            assert all(slot_audit['distinct_'+k_+'_ptrs']==ns for k_ in ['X','SX','W','SW']), slot_audit
        record['check'][label] = fchk; print(label, fchk, flush=True)
        if fchk['ok'] or a.mode == 'once':
            functions[label] = fly; validators[label] = lambda out: assert_check(out, fref)
    record['flydsl_fixture'] = finfo
if a.mode == 'tstamp':   # tstamp.py records, graph of back-to-back launches (as the graph timer)
    import statistics
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]
    res = {}
    for label, fs in functions.items():
        for f in fs[:4]: f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = [fs[i % len(fs)]() for i in range(a.iters)]
        g.replay(); g.replay(); torch.cuda.synchronize()
        runs, first, last = [], [], []
        for o in outs[4:]:
            b = o.contiguous().view(torch.uint8).view(fixture.T, fixture.H2 * 2).cpu()
            recs = []
            for t1 in range(11):
                for t0 in range(18):
                    for w in range(4):
                        r = b[t1 * 48, t0 * 128 + 32 * w: t0 * 128 + 32 * w + 32].contiguous().view(torch.int32).long() & 0xffffffff
                        recs.append(dict(t1=t1, t0=t0, w=w, st=int(r[0] | (r[1] << 32)), en=int(r[2] | (r[3] << 32)),
                                         hw=int(r[4]), xcc=int(r[5]) & 15, p0=int(r[6]), p1=int(r[7])))
            t0_ = min(r['st'] for r in recs); first.append(t0_); last.append(max(r['en'] for r in recs))
            for r in recs:
                r['st'] = (r['st'] - t0_) * 10; r['en'] = (r['en'] - t0_) * 10
                r['p0'] = ((r['p0'] - (t0_ & 0xffffffff)) % (1 << 32)) * 10 if r['p0'] else None
                r['p1'] = ((r['p1'] - (t0_ & 0xffffffff)) % (1 << 32)) * 10 if r['p1'] else None
            runs.append(recs)
        med = lambda f: statistics.median(f(rs) for rs in runs)
        life = lambda rs: [r['en'] - r['st'] for r in rs]
        out = dict(n=len(runs), start_max=med(lambda rs: max(r['st'] for r in rs)), start_p50=med(lambda rs: q([r['st'] for r in rs], .5)),
                   start_p90=med(lambda rs: q([r['st'] for r in rs], .9)),
                   life_p10=med(lambda rs: q(life(rs), .1)), life_p50=med(lambda rs: q(life(rs), .5)), life_max=med(lambda rs: max(life(rs))),
                   end_p50=med(lambda rs: q([r['en'] for r in rs], .5)), end_p90=med(lambda rs: q([r['en'] for r in rs], .9)),
                   end_max=med(lambda rs: max(r['en'] for r in rs)),
                   period=statistics.median((b_ - a_) * 10 for a_, b_ in zip(first, first[1:])),
                   gap_lastend_to_nextstart=statistics.median((b_ - a_) * 10 for a_, b_ in zip(last, first[1:])))
        if runs[0][0]['p0'] is not None:
            out.update(first_mfma_p50=med(lambda rs: q([r['p0'] for r in rs], .5)), last_mfma_p50=med(lambda rs: q([r['p1'] for r in rs], .5)),
                       last_mfma_max=med(lambda rs: max(r['p1'] for r in rs)))
        # slowest workgroups: which tiles end last (median rank over runs)
        endrank = {}
        for rs in runs:
            for r in rs:
                endrank.setdefault((r['t1'], r['t0']), []).append(r['en'])
        out['latest_tiles'] = sorted(((statistics.median(v), k) for k, v in endrank.items()), reverse=True)[:8]
        out['run0'] = runs[0]
        res[label] = out; print('TSTAMP', label, json.dumps({k: v for k, v in out.items() if k != 'run0'}), flush=True)
    record['tstamp'] = res
    Path(a.out).write_text(json.dumps(record, indent=2, default=str)); sys.exit(0)
if a.mode in ('once', 'dump'):
    for label, fs in functions.items():
        for i in range(a.iters): fs[i % len(fs)]()
        torch.cuda.synchronize(); print('once', label, a.iters, flush=True)
    Path(a.out).write_text(json.dumps(record, indent=2)); sys.exit(0)
if os.environ.get('RT_ORDER'):
    order = os.environ['RT_ORDER'].split(',')
    assert set(order) == set(functions), (order, list(functions), record['check'])
    functions = {k: functions[k] for k in order}
    record['order'] = order
    record['pass_orders'] = [order if i % 2 == 0 else order[::-1] for i in range(int(os.environ.get('RT_PASSES', 4)))]
    for order_ in record['pass_orders']:
        i = order_.index('prod')
        assert i + 1 == len(order_) or order_[i + 1].startswith('sac'), order_
if a.mode == 'time' and len(functions) > 1:
    with Monitor(a.bus) as mon:
        raw = replay.graph_timer(functions, validators, 3 if a.quick else a.num, int(os.environ.get('RT_PASSES', 4)),warmups=1 if a.quick else 5,replays=1 if a.quick else 5)
    record['timer_settings'] = dict(samples=3 if a.quick else a.num,passes=int(os.environ.get('RT_PASSES',4)),warmups=1 if a.quick else 5,replays=1 if a.quick else 5)
    record['timing'] = replay.summarize(raw); record['raw'] = raw; record['telemetry'] = mon.summary()
    record['telemetry_samples'] = mon.samples
    print({k: round(v['median_us'], 3) for k, v in record['timing'].items()}, flush=True)
    print('telemetry', json.dumps(record['telemetry']), flush=True)
    print('slots', json.dumps(record.get('slot_check')), flush=True)
if a.mode == 'ptime':
    # sustained per-variant power/clock: each variant's graph replayed back to back for RT_PT_SEC seconds
    # (forward then reverse order); us per call from events, power/clock medians over the last 2/3 of the window.
    import statistics
    sec = float(os.environ.get('RT_PT_SEC', 3)); os.environ['RT_MON_DT'] = '0.05'
    graphs = {}
    for name, calls in functions.items():
        for c_ in calls: validators[name](c_())
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = [c_() for _ in range(2) for c_ in calls]
        g.replay(); torch.cuda.synchronize()
        for o in outs: validators[name](o)
        graphs[name] = (g, 2 * len(calls))
    res = {}
    with Monitor(a.bus) as mon:
        for pas, order in enumerate([list(graphs), list(graphs)[::-1]]):
            for name in order:
                g, ncall = graphs[name]; per = []
                t0 = time.time()
                while time.time() - t0 < sec:
                    s_, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s_.record()
                    for _ in range(5): g.replay()
                    e_.record(); e_.synchronize(); per.append((time.time(), s_.elapsed_time(e_) * 1000 / (5 * ncall)))
                t1 = time.time(); tw = t0 + (t1 - t0) / 3
                us = statistics.median(v for t, v in per if t >= tw)
                smp = [r for r in mon.samples if tw <= r['t'] <= t1]
                md = lambda k, s=1.0: statistics.median(r[k] / s for r in smp if r.get(k) is not None)
                r_ = dict(us=us, power_w=md('power_uw', 1e6), sclk_mhz=md('sclk_hz', 1e6), n=len(smp))
                r_['energy_mj_per_call'] = r_['power_w'] * us * 1e-3
                res.setdefault(name, []).append(r_)
                print('PTIME', pas, name, json.dumps({k: round(v, 3) for k, v in r_.items()}), flush=True)
    record['ptime'] = res
    record['timing'] = {name: {'median_us': statistics.median(r_['us'] for r_ in windows)} for name, windows in res.items()}
    record['telemetry'] = mon.summary()
    record['telemetry_samples'] = mon.samples
Path(a.out).write_text(json.dumps(record, indent=2))
