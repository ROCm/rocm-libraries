# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
import runpy,json,re
from pathlib import Path
ns=dict(__name__='__main__',__file__='patches/rt.py')
try:exec(compile(Path('patches/rt.py').read_text(),'patches/rt.py','exec'),ns)
except SystemExit as ex:
 if ex.code not in (None,0):raise
torch=ns['torch'];result={}
import ctypes,collections
hip=ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')
hip.hipGraphGetNodes.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_size_t)]
hip.hipGraphNodeGetType.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int)]
for label,calls in ns['functions'].items():
 g=torch.cuda.CUDAGraph(keep_graph=True)
 with torch.cuda.graph(g):out=calls[0]()
 handle=ctypes.c_void_p(g.raw_cuda_graph());n=ctypes.c_size_t();assert hip.hipGraphGetNodes(handle,None,ctypes.byref(n))==0
 nodes=(ctypes.c_void_p*n.value)();assert hip.hipGraphGetNodes(handle,nodes,ctypes.byref(n))==0;types=[]
 for node in nodes:
  kind=ctypes.c_int();assert hip.hipGraphNodeGetType(node,ctypes.byref(kind))==0;types.append(kind.value)
 result[label]=dict(nodes=n.value,type_counts=dict(collections.Counter(types)),kernels_per_call=types.count(0))
Path(ns['a'].out).with_suffix('.nodes.json').write_text(json.dumps(result,indent=2));print('NODE_AUDIT',result)
