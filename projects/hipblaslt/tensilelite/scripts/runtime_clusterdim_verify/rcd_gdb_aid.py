# rocgdb script: the AID remap result of every wave of an uninstrumented kernel.
#
#   rocgdb -batch -x rcd_gdb_aid.py --args mcast_host <co> <kernel> <kernarg> 0 ... <one problem>
#
# At rcd_aid_xcc (kernels with ClusterAIDRemap) a wave's raw SE_AID_ID value is
# read from the SGPR the remap itself received it in. At rcd_aid_done (label_WGM)
# the wave's WorkGroup0/1/2, WaveIdx and ttmp6/7/9 are read, and the wave is sent
# to the kernel's own s_endpgm. A wave that skips the remap reports aidmsg
# 0xffffffff.
#
# Environment: RCD_INFO (prep_gdb_aid.py json), RCD_OUT (csv), RCD_PROBLEM
# ("M,N,K,GSU,WGM,gridX,gridY", copied into every row). Rows use the
# RCD_AID=1 mcast_host csv format.
import json
import os

import gdb

info = json.load(open(os.environ["RCD_INFO"]))
problem = os.environ["RCD_PROBLEM"]
sg = info["sgprs"]
state = {"done": None, "xcc": None, "exit": None}


def kernel_entry():
    try:
        return int(gdb.parse_and_eval("(long)&'%s'" % info["kernel"]))
    except gdb.error:
        return None


def on_new_objfile(event):
    if state["done"] is not None:
        return
    entry = kernel_entry()
    if entry is None:
        return
    state["done"] = entry + info["bp_offset"]
    state["exit"] = entry + info["exit_offset"]
    gdb.Breakpoint("*0x%x" % state["done"], internal=False)
    if info["xcc_offset"] is not None:
        state["xcc"] = entry + info["xcc_offset"]
        gdb.Breakpoint("*0x%x" % state["xcc"], internal=False)
    print("rcd: kernel entry 0x%x, done 0x%x, xcc %s, exit 0x%x" % (
        entry, state["done"], state["xcc"] and hex(state["xcc"]), state["exit"]))


def reg(name):
    return int(gdb.parse_and_eval("$" + name)) & 0xffffffff


gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.execute("set breakpoint pending on")
gdb.execute("set non-stop off")
gdb.events.new_objfile.connect(on_new_objfile)

rows = []
aidmsg = {}
other_stops = 0
gdb.execute("run")
while gdb.selected_inferior().pid != 0:
    th = gdb.selected_thread()
    pc = int(gdb.parse_and_eval("$pc")) if th is not None else None
    if pc is not None and pc == state["xcc"]:
        aidmsg[th.global_num] = reg("s%d" % info["xcc_sgpr"])
    elif pc is not None and pc == state["done"]:
        rows.append("%s,%u,%u,%u,%u,0x%x,0x%x,0x%x,0x%x" % (
            problem, reg("s%d" % sg["WorkGroup0"]), reg("s%d" % sg["WorkGroup1"]),
            reg("s%d" % sg["WorkGroup2"]), reg("s%d" % sg["WaveIdx"]),
            aidmsg.pop(th.global_num, 0xffffffff), reg("ttmp7"), reg("ttmp9"), reg("ttmp6")))
        gdb.execute("set $pc = 0x%x" % state["exit"])
    else:
        other_stops += 1
        print("rcd: unexpected stop #%d" % other_stops)
        if other_stops > 20:
            gdb.execute("kill")
            break
    try:
        gdb.execute("continue")
    except gdb.error as e:
        print("rcd: continue failed: %s" % e)
        break

with open(os.environ["RCD_OUT"], "w") as f:
    f.write("M,N,K,GSU,WGM,gridX,gridY,wg0,wg1,wg2,wave,aidmsg,ttmp7,ttmp9,ttmp6\n")
    f.write("\n".join(rows) + ("\n" if rows else ""))
print("rcd: %d waves recorded, %d xcc reads unmatched" % (len(rows), len(aidmsg)))
