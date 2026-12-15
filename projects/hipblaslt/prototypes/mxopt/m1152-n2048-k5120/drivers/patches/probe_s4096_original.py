from pathlib import Path
import subprocess as sp,json,time,shutil
W=Path(__file__).resolve().parents[1];C="rkayaith-aiter-custom-hipblaslt-image-proto-fullci-casefix"
for role in ["original-combined"]:
 assert shutil.disk_usage("/").free>=100*2**30
 b=Path("/sys/bus/pci/devices/0000:98:00.0")
 while int((b/"gpu_busy_percent").read_text()) or int((b/"mem_info_vram_used").read_text())>400000000:time.sleep(2)
 env=dict(ASMLAB_T=32,ASMLAB_H1=1280,ASMLAB_H2=4096,RT_XROT=1,RT_SLOTS=4,RT_REPEAT=20,RT_STRESS=300,RT_GUARD="X,SX,W,SW:0",HSA_COREDUMP_PATTERN="/venv/casefix-cores/gpucore.%p.gpu")
 cmd=["docker","exec"]+sum((["-e",k+"="+str(v)] for k,v in env.items()),[])+[C,"bash","-c","source patches/env.sh; python patches/rt.py check results/cap/hipbmm-32_1280_4096 --out results/s4096-probe-"+role+".json --v c3=p:/workspace/kernels/hazard-fixed/32_1280_4096-s4096b_c3.s:256:1073807361:block=64,info0=0,arg.skGrid=256,arg.skTiles=256,cap=/prototypes/round7/s4096/results/cap/w2n4 --v c4=pc:/workspace/kernels/hazard-fixed/32_1280_4096-s4096b_c4.s:256:1073807361:block=64,info0=0,arg.skGrid=256,arg.skTiles=256,cap=/prototypes/round7/s4096/results/cap/w2n4"]
 with (W/"results"/("s4096-probe-"+role+".log")).open("w") as f:r=sp.run(cmd,stdout=f,stderr=sp.STDOUT)
 print(role,r.returncode,flush=True)
