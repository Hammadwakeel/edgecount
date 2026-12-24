"""Summarise tegrastats logs: mean VDD_IN power, GPU (GR3D) and CPU load, peak RAM (first/last sixth dropped)."""

import re
import statistics as st
import sys

for f in sys.argv[1:]:
    P, G, R, C = [], [], [], []
    for line in open(f):
        m = re.search(r"VDD_IN (\d+)mW", line)
        g = re.search(r"GR3D_FREQ (\d+)%", line)
        r = re.search(r"RAM (\d+)/", line)
        c = re.search(r"CPU \[([^\]]+)\]", line)
        if m:
            P.append(int(m.group(1)))
        if g:
            G.append(int(g.group(1)))
        if r:
            R.append(int(r.group(1)))
        if c:
            C.append(st.mean(int(x.split("%")[0]) for x in c.group(1).split(",") if "%" in x))
    n = len(P)
    k = slice(n // 6, n - n // 6)  # drop start-up / shutdown sixth
    print(
        f.split("/")[-1],
        "samples",
        n,
        "VDD_IN mW mean",
        round(st.mean(P[k])),
        "GR3D% mean",
        round(st.mean(G[k])),
        "CPU% mean",
        round(st.mean(C[k])),
        "RAM MB max",
        max(R),
    )
