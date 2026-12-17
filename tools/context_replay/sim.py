import pickle,heapq,sys,statistics as st,itertools
K=1024;PAGE=512
def up(x): return -(-int(x)//PAGE)*PAGE
POOL=1290240;BATCH=64*K;G=32*K;POST=40*K;BUF=80*K;COOL=600;MAXREC=3;DEADLINE=30
runs0=pickle.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"runs.pkl"),"rb"))

def sim(policy,M=128*K,C=320*K,load=1.0,human=0,FIX=215040):
    PA=POOL-BATCH-human
    t0=runs0[0]["arrive"]
    runs=[dict(r,arrive=t0+(r["arrive"]-t0)/load) for r in runs0]
    seq=itertools.count();ev=[]
    for i,r in enumerate(runs): heapq.heappush(ev,(r["arrive"],next(seq),"arrive",i))
    S={};queue=[];res=[]
    def free(): return PA-sum(s["W"] for s in S.values())
    def budget_used():
        if policy=="hard": return sum(M for s in S.values())
        if policy=="soft": return sum(min(M,s["U"]+G) for s in S.values())
        return 0
    def s0(i):
        return FIX if policy=="fixed" else up(runs[i]["reqs"][0][2]+64*K)
    def head_admissible(i):
        if policy=="fixed": return True
        need=M if policy=="hard" else min(M,s0(i))
        return budget_used()+need<=PA
    def try_admit(t):
        while queue:
            i=queue[0];need=s0(i)
            if not head_admissible(i): return
            if free()<need:
                reclaim(t,need-free()); 
                if free()<need: return
            queue.pop(0)
            S[i]={"W":need,"U":0,"k":0,"busy":False,"T":None,"rec":0,"lastrec":-1e18,"idle_since":t,"comp_pool":0,"comp_ceil":0,"comp_target":0,"start":t,"wait":t-runs[i]["arrive"],"conc":[]}
            heapq.heappush(ev,(t,next(seq),"req",i))
    def floor_of(s):
        return max(M if policy=="hard" else 0, up(s["U"]+2*G))
    def reclaim(t,short):
        if policy=="fixed": return
        for s in S.values():
            if not s["busy"] and s["U"]>0:
                s["W"]=min(s["W"],max(floor_of(s),up(s["U"]+2*G)))
        need=short-max(0,free()) if free()<short else 0
        need=short-free()
        if need<=0: return
        prot=lambda s:(M if policy=="hard" else min(M,up(s["U"]+G)))
        cands=[(s["W"]-max(prot(s),up(POST+64*K)),j) for j,s in S.items()
               if s["T"] is None and s["rec"]<MAXREC and t-s["lastrec"]>=COOL]
        cands=[c for c in cands if c[0]>0];cands.sort(reverse=True)
        if sum(c[0] for c in cands)<need: return
        for amt,j in cands:
            if need<=0: break
            take=min(amt,max(need,64*K))
            S[j]["T"]=S[j]["W"]-take;S[j]["tset"]=t;need-=take
    def deadline(t,force=False):
        for s in S.values():
            if s["T"] is not None and not s["busy"] and (force or t-s["tset"]>=DEADLINE) and t-s["idle_since"]>=120 and s["W"]>s["T"]:
                s["W"]=s["T"]
    def compact(s,cause):
        s["U"]=min(s["U"],POST);s["comp_"+cause]+=1
    while ev:
        t,_,kind,i=heapq.heappop(ev)
        if kind=="arrive":
            queue.append(i);try_admit(t)
            if queue: heapq.heappush(ev,(t+10,next(seq),"tick",-1))
            continue
        if kind=="tick":
            deadline(t);try_admit(t)
            if queue: heapq.heappush(ev,(t+10,next(seq),"tick",-1))
            continue
        s=S[i];reqs=runs[i]["reqs"]
        if kind=="req":
            k=s["k"];gap,dur,need=reqs[k]
            inc=need-(reqs[k-1][2] if k else 0)
            if s["T"] is not None:
                if s["U"]+inc+G>s["T"] and s["U"]>POST: compact(s,"target")
                s["W"]=max(min(s["W"],s["T"]),up(s["U"]+inc+G)) if s["U"]+inc+G>s["T"] else min(s["W"],s["T"])
                s["T"]=None;s["rec"]+=1;s["lastrec"]=t
            Un=s["U"]+inc
            if policy=="fixed":
                if Un+G>s["W"]:
                    compact(s,"ceil");Un=s["U"]+inc
            else:
                blocked=bool(queue) and head_admissible(queue[0]) and free()<s0(queue[0])
                if Un+2*G>s["W"] and s["W"]<C:
                    d=min(max(64*K,s["W"]//4),C-s["W"])
                    within=s["W"]+d<=M
                    if free()>=d and (within or (not blocked and free()-d>=BUF)): s["W"]+=d
                if Un+G>s["W"]:
                    want=min(C,up(Un+G))
                    if s["W"]<M and want<=max(M,s["W"]):
                        if free()>=want-s["W"]: s["W"]=want
                        else:
                            reclaim(t,want-s["W"]);deadline(t,force=True)
                            if free()>=want-s["W"]: s["W"]=want
                            elif s.get("gwcur",0)<DEADLINE:
                                s["gw"]=s.get("gw",0)+5;s["gwcur"]=s.get("gwcur",0)+5
                                heapq.heappush(ev,(t+5,next(seq),"req",i));continue
                            else:
                                s["gwfail"]=s.get("gwfail",0)+1
                    elif free()>=want-s["W"] and not blocked and s["W"]<C:
                        s["W"]=want
                    if Un+G>s["W"]:
                        cause="ceil" if s["W"]>=C else "pool"
                        if s["U"]>POST: compact(s,cause)
                        Un=s["U"]+inc
                        if Un+G>s["W"]: s["W"]=up(Un+G)
                if s["W"]-up(Un+64*K)>=64*K and Un<=POST+inc:
                    s["W"]=up(Un+64*K)
            s["U"]=Un;s["busy"]=True;s["gwcur"]=0
            heapq.heappush(ev,(t+dur,next(seq),"done",i))
        elif kind=="done":
            s["busy"]=False;s["idle_since"]=t;s["k"]+=1
            if s["k"]>=len(reqs):
                res.append((i,s,t));del S[i];try_admit(t)
            else:
                heapq.heappush(ev,(t+reqs[s["k"]][0],next(seq),"req",i))
            if queue: try_admit(t)
    return runs,res

def report(name,runs,res):
    waits=sorted(s["wait"] for _,s,_ in res)
    cp=[s["comp_pool"]+s["comp_target"] for _,s,_ in res];cc=[s["comp_ceil"] for _,s,_ in res]
    evs=[]
    for i,s,te in res: evs+= [(s["start"],1),(te,-1)]
    evs.sort();n=0;area=0;last=evs[0][0];busy=0;mx=0
    for t,d in evs:
        if n>0: area+=n*(t-last);busy+=t-last
        n+=d;last=t;mx=max(mx,n)
    span=max(te for _,_,te in res)-min(r["arrive"] for r in runs)
    print(f"{name:34s} runs {len(res)} | forced-by-pool {sum(cp):4d} ({sum(1 for x in cp if x)/len(cp):.0%} runs) | by-ceiling {sum(cc):4d} | no compaction {sum(1 for a,b in zip(cp,cc) if a+b==0)/len(cp):.0%} | wait mean {st.mean(waits)/60:5.1f}m gw {sum(s.get("gw",0) for _,s,_ in res)/len(res):3.0f}s/run gfail {sum(s.get("gwfail",0) for _,s,_ in res):4d} p90 {waits[int(.9*len(waits))]/60:5.1f}m max {waits[-1]/60:5.0f}m | agents avg {area/busy:4.1f} max {mx:2d} | span {span/3600:5.1f}h")

if __name__=="__main__":
    for load in (1,2,4):
        print(f"--- load x{load}")
        for name,kw in [("fixed 215K",dict(policy="fixed")),
                        ("fixed 128K",dict(policy="fixed",FIX=131072)),
                        ("hard M128 C320",dict(policy="hard")),
                        ("hard M96 C320",dict(policy="hard",M=96*K)),
                        ("soft M128 C320",dict(policy="soft")),
                        ("soft M128 C200",dict(policy="soft",C=200*K)),
                        ("soft M128 C512",dict(policy="soft",C=512*K)),
                        ("hard M200 C320",dict(policy="hard",M=200*K)),]:
            r,res=sim(load=load,**kw);report(name,r,res)
