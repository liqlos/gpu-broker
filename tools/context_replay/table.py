import json,os,collections
D=os.path.dirname(os.path.abspath(__file__))
O=json.load(open(D+"/results2.json"))
idx={(o["name"],o["curve"],o["rework"],o["mode"]):o for o in O}
names=[]
for o in O:
    if o["name"] not in names: names.append(o["name"])
for curve in ("pess","mid","opt"):
    print(f"\n=== curve {curve}: SATURATED (all 384 queued at t=0). tasks/h (10-90%) for rework 0/2/5/10 min | svc min | comp(forced) | no-comp% | lost Mtok  [rw=0]")
    for n in names:
        r=[idx[(n,curve,rw,"sat")] for rw in (0,120,300,600)]
        o=r[0]
        print(f"{n:9s} tph {' '.join(f'{x['tph']:5.1f}' for x in r)} | svc {o['svc']:5.1f} | comp {o['comp']:4d}({o['forced']:4d}) | nocomp {o['nocomp']:.0%} | lost {o['lostM']:5.1f} | over {o['over']}")
    for mode in ("x1","x2"):
        print(f"--- curve {curve} open-loop {mode}: e2e min (arrival->finish) | start wait | svc | comp | nocomp")
        for n in names:
            o=idx[(n,curve,0,mode)]
            print(f"{n:9s} e2e {o['e2e']:6.1f} wait {o['wait']:6.1f} svc {o['svc']:5.1f} comp {o['comp']:4d}({o['forced']:4d}) nocomp {o['nocomp']:.0%}")
