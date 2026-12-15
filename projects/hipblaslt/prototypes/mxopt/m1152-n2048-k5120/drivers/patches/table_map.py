"""Explicit row-to-source associations for the read-only published case-study inventory."""
import json
from pathlib import Path
W=Path(__file__).resolve().parents[1]
mp=json.loads((W/'specs/chain-label-map.json').read_text());inv=json.loads((W/'specs/report-inventory.json').read_text());out=[]
def labels(key,ss):return [mp[key].get(s,'MISSING:'+key+':'+s) if s!='prod' else 'prod' for s in ss.split()]
def table(ci,ti,ll,shape=None):
 rows=inv[ci]['tables'][ti][2:];assert len(ll)<=len(rows),(ci,ti,len(ll),len(rows))
 rec=[]
 for i,line in enumerate(rows):
  cols=[v.strip() for v in line.strip('|').split('|')]
  if i>=len(ll):
   if 'FlyDSL' in cols[0]:continue
   if 'hipBLASLt default' in cols[0]:label='prod'
   else:label=None
  else:label=ll[i]
  rec.append(dict(original_description=cols[0],original_produced_by=cols[1],label=label,original_row=i))
 rec.append(dict(original_description='FlyDSL (vLLM config)',original_produced_by='AITER shipped config',label='flydsl',original_row=None))
 out.append(dict(case=ci,table=ti,shape=shape,rows=rec))
a=labels('0-initial','prod tuned base reduce early xcd fast ring lean p dtv4');table(0,0,a+[a[-1]]+labels('m32','sp kp pss pr prs')+labels('s5','s5ds s5ds')+labels('nt32','d-alt'))
a=labels('1-initial','prod tuned base ring4 reduce parallel fast lean arrival early lookahead2 p special xcd');table(1,0,a+[a[-1]]+labels('m128b','sp pss kp la spre pk rbi own pm wd wd')+labels('m128c','xf x5 po ed pq'))
table(2,0,labels('2-initial','tuned prod base ring reduce early lean fast p arrival wide special'))
table(2,1,labels('b512','ref '+' '.join('c%02d'%i for i in range(19))))
table(2,2,labels('cont512','c18 a1 a2 a3 a4 a5 w5 w5c'))
table(3,0,labels('n2048b-original-chain','prod base Pdtv Psp Pspl Px4')+labels('n2048b-final1','x4 d ds e2t e2d e3 e3ws')+labels('rotgap-timex1-chain-n2048','b0 b2 c7')+labels('widerow-JN-fwd','c7 w1 w1f w1fc')+labels('nt2048-r1-2048_5120_1152','nt'))
table(4,0,labels('4-initial','prod tuned base reduce early xcd fast ring lean p')+labels('m1792','dtv4 sp kp pss pr prs prs')+labels('nt1792','p-alt'))
table(5,0,['prod']+labels('s4096','tuned w2 d3 d3l d3lfeh d3lfehr d3lfehrab')+labels('s4096b','r7 c1 c2 c3 c4 c5 c6 c7 c8'))
for key,sh,fin in [('short4096','32_1280_4096','vp2d'),('short8192','32_1280_8192','vp2c')]:table(5,1,['prod']+labels(key,'v0 vlb3 vlb3x '+fin),shape=sh)
table(6,0,['prod']+labels('m4096n128','gb2d256n4 ga2d256n4 c3_fp c4_kpl c5_cs c6_sp c7_st c8_ep c9_lg c10_xm c11_ws c12_fin'))
table(7,0,['prod']+labels('s5120','t512n4p2 w2n4 c1_fp c2_kpl c3_cs c4_sp c5_st c6_ep c7_lg c8_fin'))
table(7,1,['prod']+labels('short5120','base alook xlds'))
table(8,0,['prod']+labels('n25600','tuned ring3 pre dtv3 lean cs dec early spre look order wide spro spread'))
(W/'specs/report-table-map.json').write_text(json.dumps(out,indent=2)+'\n')
print('Mapped',sum(len(t['rows']) for t in out),'rows',len(out),'tables')
