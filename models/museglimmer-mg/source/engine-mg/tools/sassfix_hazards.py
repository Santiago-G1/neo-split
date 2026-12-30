"""sassfix_hazards.py: are a Pascal kernel's registers safe under its own control words? Own check beside sassfix.py's proof, which knows only the order of the instructions (26 Dec 2026).
On the P100 the f16 instructions (HFMA2, HADD2, HMUL2), memory accesses and conversions finish later than they are issued: the control word names a barrier for the result (wb) and one for the sources (rb), later instructions
wait for barriers by a mask. A register may be written only when every earlier reader has read it and every earlier late result for it has landed, and read only when the late result has landed. An instruction with only a wb has
read its sources when its result lands. One with neither that is not of fixed latency (stores): its registers are taken as read once ptxas itself writes them again.
check(new, old, lo, hi): the faults in instructions lo .. hi (a stretch without jumps) of new; old: the same code with ptxas's registers."""
import re
R = re.compile(r"\bR(\d+)\b")
FIX = {"FADD", "FADD32I", "FMUL", "FMUL32I", "FFMA", "FFMA32I", "FMNMX", "FSETP", "FCMP", "LOP", "LOP32I", "LOP3", "SHR", "SHL", "SHF", "MOV", "MOV32I", "IADD", "IADD32I", "IADD3", "ISCADD", "ISCADD32I", "LEA", "BFE", "BFI", "SEL",
       "IMNMX", "XMAD", "ISETP", "ICMP", "PSETP", "PSET", "PRMT", "NOP", "RRO", "FCHK", "CSET", "CSETP", "MOV32I", "VMAD", "HMUL2", "HFMA2", "HADD2"}
MAYBE = {"HMUL2", "HFMA2", "HADD2"}   # late when they carry a barrier; without any barrier: not known, no proof
def rw(txt):   # (operation, registers written, registers read)
    t = re.sub(r"^@!?P\w+\s+", "", txt); op, _, rest = t.partition(" "); b = op.split(".")[0]; a = [x.strip() for x in rest.split(",")] if rest.strip() else []; g = [[int(x) for x in R.findall(y)] for y in a]
    wd = 4 if ".128" in op else 3 if ".96" in op else 2 if re.search(r"\.[USF]?64", op) else 1; w, r = [], []
    if b in ("STS", "STG", "ST", "STL", "ATOM", "RED", "SUST"):
        for x, q in zip(a, g):
            for y in q: r += ([y, y + 1] if ".E" in op else [y]) if "[" in x else list(range(y, y + wd))
        return b, w, r
    if not a or b in ("BRA", "SSY", "PBK", "BRK", "SYNC", "EXIT", "RET", "CAL", "BAR", "MEMBAR", "DEPBAR", "NOP"): return b, w, [x for q in g for x in q]
    k = 0
    if re.match(r"^!?P\w+$", a[0]):
        while k < len(a) and re.match(r"^!?P\w+$", a[k]): k += 1
    else:
        for y in g[0]: w += list(range(y, y + (wd if b in ("LDS", "LDG", "LD", "LDC", "LDL") else 1)))
        k = 1
    for x, q in zip(a[k:], g[k:]):
        for y in q: r += [y, y + 1] if "[" in x and ".E" in op else [y]
    if "MRG" in txt: r += w
    return b, w, r
def bars(c): return (c >> 5) & 7, (c >> 8) & 7, (c >> 11) & 63   # wb, rb, wait mask
def late(txt, c):   # how the instruction's sources are known to be read: "now", a barrier, or None
    b = rw(txt)[0]; wb, rb, _ = bars(c)
    return rb if rb < 6 else wb if wb < 6 else "now" if b in FIX and b not in MAYBE else None
def check(new, old, lo, hi):
    out, W, S, F, T = [], {}, {}, {}, 0   # W: late results under way; S: late readers; F: the cycle at which a fixed result was issued
    for k in range(lo, hi + 1):
        i = new[k]; wb, rb, wait = bars(i["ctl"]); b, w, r = rw(i["txt"]); ow = rw(old[k]["txt"])[1]
        for D in (W, S):
            for x in list(D):
                D[x] = [q for q in D[x] if not (q[1] is not None and (wait >> q[1]) & 1)]
                if not D[x]: del D[x]
        for x in r:
            if x in W and x != 255: out.append((k, "reads R%d, the result of %d still under way" % (x, W[x][0][0])))
        for x in w:
            if x in W: out.append((k, "writes R%d, the result of %d still under way" % (x, W[x][0][0])))
            for q in S.get(x, []):
                if x in ow and x in rw(old[q[0]]["txt"])[2]: continue   # ptxas's own pair (an LDS's address: read in the first cycles)
                if q[1] is not None or x not in ow: out.append((k, "writes R%d, which %d (%s) may not have read yet" % (x, q[0], new[q[0]]["txt"])))
            if x in F and T - F[x] < 6 and wb > 5: out.append((k, "writes R%d twice within 6 cycles" % x))
        for x in ow:   # what ptxas writes itself it knows to be free
            if x in S: S[x] = [q for q in S[x] if q[1] is not None]; S[x] or S.pop(x)
        if k > lo:   # the operand cache: a register flagged .reuse, written by that very instruction and read by the next one
            for x in {int(y) for y in re.findall(r"\bR(\d+)(?:\.H\d_H\d)?\.reuse", new[k - 1]["txt"])} & set(rw(new[k - 1]["txt"])[1]) & set(r): out.append((k, "reads R%d, written and cached by the instruction before" % x))
        g = late(i["txt"], i["ctl"])
        if g != "now":
            for x in r: x != 255 and S.setdefault(x, []).append((k, g))
        for x in w:
            if wb < 6: W.setdefault(x, []).append((k, wb)); F.pop(x, None)
            elif b in FIX: F[x] = T
        T += i["ctl"] & 15
    return out



def main():   # sassfix_hazards.py BEFORE.cubin AFTER.cubin: every kernel that sassfix.py renamed, checked against ptxas's own code
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sassfix as Q
    old, new = (Q.functions(Q.dump(f)) for f in sys.argv[1:3])
    kernels = faulty = 0
    for name, b in old.items():
        a = new[name]
        if all(x["hex"] == y["hex"] for x, y in zip(a, b)):
            continue
        kernels += 1
        own, bad = [], []
        for ks in Q.stretches(b):
            if sum(b[k]["txt"].startswith("HFMA2") for k in ks) >= 64:
                own += check(b, b, ks[0], ks[-1])
                bad += check(a, b, ks[0], ks[-1])
        faulty += bool(bad)
        print(f"{name[:90]}: {len(bad)} faults (ptxas's own code: {len(own)})")
        for k, what in bad[:2]:
            print(f"    {a[k]['at']:#x} {a[k]['txt']}: {what}")
    print(f"{kernels} renamed kernels, {faulty} with a fault")
    return faulty > 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
