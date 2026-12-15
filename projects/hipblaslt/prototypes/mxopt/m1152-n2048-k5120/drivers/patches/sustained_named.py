# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Record the unchanged retime48 3-second sustained timer in the common result schema."""
import runpy,json,sys,statistics as st
from pathlib import Path
p=Path(__file__).with_name('rt_named.py');sys.argv[0]=str(p);ns=runpy.run_path(str(p),run_name='__main__');record=ns['record'];mon=ns['mon']
record['telemetry']=mon.summary();record['telemetry_samples']=mon.samples
record['timing']={k:dict(median_us=st.median(x['us'] for x in v),min_us=min(x['us'] for x in v),max_us=max(x['us'] for x in v)) for k,v in record['ptime'].items()}
record['pass_orders']=record['pass_orders'][:2] # existing ptime executes forward and reverse once
record['window_method']='sustained3s';record['window_requested_s']=3.0;record['measurement_tail_s']=2.0
Path(ns['a'].out).write_text(json.dumps(record,indent=2)+'\n')
print({k:round(v['median_us'],3) for k,v in record['timing'].items()},flush=True)
print('telemetry',json.dumps(record['telemetry']),flush=True)
