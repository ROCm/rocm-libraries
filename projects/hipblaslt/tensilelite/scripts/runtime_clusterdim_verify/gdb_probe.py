# rocgdb probe: print registers at given kernel offsets for the first few hits.
#   RCD_KERNEL=<symbol> RCD_PROBES="0x264:s0 s1 s2 s3 v12;0x274:v14" RCD_MAX=8 \
#   rocgdb -batch -x gdb_probe.py --args <host> ...
import os

import gdb

kernel = os.environ["RCD_KERNEL"]
probes = {}
for item in os.environ["RCD_PROBES"].split(";"):
    off, regs = item.split(":", 1)
    probes[int(off, 0)] = regs.split()
maxHits = int(os.environ.get("RCD_MAX", "8"))
addrs = {}


def on_new_objfile(event):
    if addrs:
        return
    try:
        entry = int(gdb.parse_and_eval("(long)&'%s'" % kernel))
    except gdb.error:
        return
    for off in probes:
        addrs[entry + off] = probes[off]
        gdb.Breakpoint("*0x%x" % (entry + off))


gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.events.new_objfile.connect(on_new_objfile)
gdb.execute("run")
hits = 0
while gdb.selected_inferior().pid != 0 and hits < maxHits:
    pc = int(gdb.parse_and_eval("$pc"))
    if pc in addrs:
        hits += 1
        vals = []
        for r in addrs[pc]:
            try:
                v = gdb.parse_and_eval("$" + r)
                vals.append("%s=0x%x" % (r, int(v) & 0xffffffff))
            except gdb.error as e:
                vals.append("%s=<%s>" % (r, e))
        print("PROBE pc+0x%x %s" % (pc - min(addrs) + min(probes), " ".join(vals)))
    try:
        gdb.execute("continue")
    except gdb.error:
        break
if gdb.selected_inferior().pid != 0:
    gdb.execute("kill")
