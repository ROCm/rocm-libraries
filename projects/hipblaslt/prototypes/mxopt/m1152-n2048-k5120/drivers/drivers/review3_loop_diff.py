"""Count main-loop operations, with explicit dynamic hand-loop expansion."""
from pathlib import Path
import re,json,collections,hashlib,os
w=Path(__file__).resolve().parents[1]
def parse(p,native):
 text=p.read_text();ls=text.splitlines();marks=[(i,int(m[1])) for i,l in enumerate(ls) if (m:=re.search(r'/\* (?:consume )?K tile (\d+) \*/',l))];marks=marks[:20] if native else marks
 tiles={}
 for j,(start,k) in enumerate(marks):
  stop=marks[j+1][0] if j+1<len(marks) else len(ls);count=0;events=[];ops=collections.Counter()
  for i in range(start+1,stop):
   l=ls[i];t=l.split('//',1)[0].strip()
   if not re.match(r'^(s_|v_|ds_|buffer_)\S*',t):continue
   op=t.split()[0];ops[op]+=1
   if op.startswith('v_mfma_scale'):
    count+=1
    # Terminal code contains alternative fused/unfused paths. Record the first
    # complete linear 24-MFMA sequence only, without claiming a selected CFG.
    if k==19 and count==24:break
    continue
   kind=None
   if op in ('s_waitcnt','s_barrier'):kind=op
   elif op.startswith('buffer_load'):kind='global_scale' if 'MXSA' in l or 'MXSB' in l or 'scaleMX' in l else 'global_B' if ' lds' in l else 'global_W'
   elif op.startswith('ds_read'):kind='lds_scale' if op in ('ds_read_b32','ds_read_u8') else 'lds_B'
   elif op=='v_add_u32':kind='address_VALU'
   if kind:events.append(dict(kind=kind,after_mfmas=count,line=i+1,text=l.strip()))
  tiles[k]=dict(mfmas=count,opcounts=dict(ops),events=events,counts=dict(collections.Counter(e['kind'] for e in events)),terminal_linear_only=k==19)
 reps=1 if native else 18//len([k for k in tiles if k<18]);dynamic=[k for _ in range(reps) for k in tiles if k<18]+[18,19];assert sum(tiles[k]['mfmas'] for k in dynamic)==480,(p,dynamic)
 total=int(re.search(r'\.amdhsa_next_free_vgpr (\d+)',text)[1]);accum=int(re.search(r'\.amdhsa_accum_offset (\d+)',text)[1])
 return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),tiles=tiles,dynamic_tile_sequence=dynamic,dynamic_mfmas=480,lds_bytes=int(re.search(r'\.amdhsa_group_segment_fixed_size (\d+)',text)[1]),total_register_allocation=total,vgprs=accum,agprs=total-accum)
pairs=[('row5','decoupled','2048_5120_1152-decoupled_barriers.s',1),('row6','lookahead','2048_5120_1152-n2048b-final1_e2t.s',2),('row8','ring_barrier','2048_5120_1152-n2048b-final1_e2d.s',2),('row23','cross_tile','direct_entry_trim_byte.s',2)]
rs=[];lines=['# Review 3 main-loop pipeline diff','','Positions count preceding MFMAs in the current tile. Native bodies0–19 execute once; hand row5 repeats two bodies nine times, rows6/8 repeat six bodies three times, and hand row23 has twenty bodies. Each expands to480computeMFMAs. Terminal tile19 has alternative fused/unfused paths: its entry and first linear24MFMAs are shown; terminal store control flow is not inferred by this parser. Detailed instructions and line references are in evidence/review3-loop-diff.json.','','Both sides use the same FP32 scale contract and total400-register allocation (256VGPR/144AGPR). Weight banks: row5 two, rows6/8/23 three; weight prefetch distance: row5 one K tile, rows6/8/23 two. Activation global prefetch distance is two tiles at rows5/6/8 and four at row23; B LDS operands are read one tile ahead, with two alternating VGPR/AGPR operand banks. Native scales occupy one current bank through row22 and two prefetched banks at row23; hand scales use two banks throughout. Native pre-ring B stages are64KiB apart; hand B stages24KiB apart. Native row23 and hand row23 both have four24KiB activation stages. The native allocated LDS footprint is131072bytes at rows5/6/8 and163840at row23; hand reserves139264and163840respectively.','','| Row | Side | Tile | MFMA | Wait positions | Barrier positions | W global | B global | Scale global | B LDS | Scale LDS |','| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |']
for label,n,h,distance in pairs:
 d=dict(row=label,weight_distance=distance,native=parse(w/os.environ.get('CONV_LOOP_KERNELS','develop-kernels')/f'{n}-plsin1.s',True),hand=parse(w/'reference-hand'/h,False));rs.append(d)
 for side in ('native','hand'):
  v=d[side]
  for tile in (0,1,2,5,18,19):
   a=v['tiles'].get(tile)
   if not a:continue
   def pos(kind):return ','.join(str(e['after_mfmas'])+(':'+e['text'].split('//')[0].strip().removeprefix('s_waitcnt ') if kind=='s_waitcnt' else '') for e in a['events'] if e['kind']==kind) or '—'
   lines.append('| '+ ' | '.join([label,side,str(tile),str(a['mfmas']),*[pos(k) for k in ('s_waitcnt','s_barrier','global_W','global_B','global_scale','lds_B','lds_scale')]])+' |')
lines+=['','Observed differences and disposition:','','- B request grouping: row6 issues six independent requests in hand slots with SA/SB first; later scale-preload rows retain the burst because spreading is measured slower. Both choices belong to the guarded prefetch-lookahead emitter. row23 matches the hand interior request positions.','- Activation request order: native0,3,1,4,2,5 versus hand0,1,2,3,4,5. Hand probes e2t/e2d-b-order preserve the issue positions and all six request triples.','- Scale reads: native current scales after publication and a separateDS0drain; hand reads next scales during the previous tile MFMAs. Hand probes e2t/e2d-serial-scales change only that scheduling difference (with the panel address advance moved as required to preserve values). row23 scale-read positions match.','- WAR barriers: native row6 retains one per refill tile for correctness; hand probe e2t-war adds exactly18dynamic barriers. row8 retains only startup WAR; e2d-startup-war adds one barrier outside the repeated loop. Native cannot remove the startup barrier because tile0 B reads follow publication.','- Loop body footprint: native unrolls20tiles; hand row6/8 uses a six-body runtime loop. e2t/e2d-unroll measures expansion without changing the dynamic compute/load stream.','- Startup publication: native row6/8 has a full global drain followed by current operands; hand publishes early B/scales before the loop and usesvm8+DS0at loop entry. This remains a separate startup scheduling difference; no cost is inferred from counts.','- Native row23 and hand row23 match every interior global/LDS issue position. Native still has its guarded generic prologue and terminal publication barrier; hand has a preloop publication barrier. Instruction counts alone do not establish their costs.']
(w/'evidence/review3-loop-diff.json').write_text(json.dumps(rs,indent=2)+'\n');(w/'REVIEW3-LOOP-DIFF.md').write_text('\n'.join(lines)+'\n');print('WROTE',len(rs),'pairs; all480MFMA expansions pass')
