# rocgdb script: read the multicast mask SGPRs of every wave of an
# uninstrumented kernel at the end of the mask block, then send the wave to
# the kernel's own s_endpgm.
#
#   rocgdb -batch -x rcd_gdb.py --args mcast_host <co> <kernel> 168 0 ... <one problem>
#
# Environment: RCD_INFO (prep_gdb.py json), RCD_OUT (csv), RCD_PROBLEM
# ("M,N,K,GSU,gridX,gridY", copied into every row).
# Rows use the mcast_host csv format, so compare scripts treat both alike.
import json
import os

import gdb

info = json.load(open(os.environ["RCD_INFO"]))
problem = os.environ["RCD_PROBLEM"]
sg = info["sgprs"]
if "MulticastMask" in sg:
    maskNames = ("MulticastMask", None, "MulticastMaskMetadata")
else:
    maskNames = ("MulticastMaskA", "MulticastMaskB", "MulticastMaskMetadata")

state = {"bp": None, "exit": None}


def kernel_entry():
    try:
        return int(gdb.parse_and_eval("(long)&'%s'" % info["kernel"]))
    except gdb.error:
        return None


def on_new_objfile(event):
    if state["bp"] is not None:
        return
    entry = kernel_entry()
    if entry is None:
        return
    state["bp"] = entry + info["bp_offset"]
    state["exit"] = entry + info["exit_offset"]
    gdb.Breakpoint("*0x%x" % state["bp"], internal=False)
    print("rcd: kernel entry 0x%x, breakpoint 0x%x, exit 0x%x" % (entry, state["bp"], state["exit"]))


def reg(name):
    return int(gdb.parse_and_eval("$" + name)) & 0xffffffff


def sgpr(name):
    return reg("s%d" % sg[name]) if name in sg else 0xffffffff


gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.execute("set breakpoint pending on")
gdb.execute("set non-stop off")
gdb.events.new_objfile.connect(on_new_objfile)

rows = []
other_stops = 0
gdb.execute("run")
while gdb.selected_inferior().pid != 0:
    th = gdb.selected_thread()
    if th is not None and state["bp"] is not None and int(gdb.parse_and_eval("$pc")) == state["bp"]:
        masks = [sgpr(n) if n else 0xffffffff for n in maskNames]
        rows.append("%s,%u,%u,%u,%u,0x%x,0x%x,0x%x,0x%x" % (
            problem, sgpr("WorkGroup0"), sgpr("WorkGroup1"), sgpr("WorkGroup2"), sgpr("WaveIdx"),
            masks[0], masks[1], masks[2], reg("ttmp6")))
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
    f.write("M,N,K,GSU,gridX,gridY,wg0,wg1,wg2,wave,mask0,mask1,mask2,ttmp6\n")
    f.write("\n".join(rows) + ("\n" if rows else ""))
print("rcd: %d waves recorded" % len(rows))
