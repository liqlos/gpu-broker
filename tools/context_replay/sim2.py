import pickle,heapq,sys,os,statistics as st,itertools,bisect
K=1024;PAGE=512
def up(x): return -(-int(x)//PAGE)*PAGE
POOL=1290240;BATCH=64*K;G=32*K;POST=32*K;BUF=80*K;COOL=600;MAXREC=3;DEADLINE=30
SUMTOK=6000;REPRE=22000;PRATE=3200.0
runs0=pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"runs2.pkl"),"rb"))
def lin(a,b): return lambda n: a+b*n
def pw(pts):
    xs=[p[0] for p in pts];ys=[p[1] for p in pts]
    def f(n):
        if n<=xs[0]: return ys[0]
        if n>=xs[-1]: return ys[-1]+(ys[-1]-ys[-2])/(xs[-1]-xs[-2])*(n-xs[-1])
        j=bisect.bisect_right(xs,n);x0,x1,y0,y1=xs[j-1],xs[j],ys[j-1],ys[j]
        return y0+(y1-y0)*(n-x0)/(x1-x0)
    return f
CURVES={"pess":lin(3.66,2.04),
        "mid":pw([(1,5.4),(2,6.9),(3,8.3),(4,9.5),(5,11.5),(8,14.0),(12,17.3),(16,20.6),(32,25.8)]),
        "opt":lin(5.13,0.586)}
def sim(policy,M=128*K,C=320*K,load=1.0,FIX=215040,curve="mid",rework=0.0,sat=False,human=0):
    ms=CURVES[curve]
    PA=POOL-BATCH-human
    t0=runs0[0]["arrive"]
    runs=[dict(r,arrive=(t0 if sat else t0+(r["arrive"]-t0)/load)) for r in runs0]
    seq=itertools.count();ev=[]
    for i,r in enumerate(runs): heapq.heappush(ev,(r["arrive"],next(seq),"arrive",i))
    S={};queue=[];res=[];act={}
    def free(): return PA-sum(s["W"] for s in S.values())
    def budget_used(): return sum(M for s in S.values()) if policy=="hard" else 0
    def s0(i): return FIX if policy=="fixed" else up(runs[i]["reqs"][0][3]+64*K)
    def head_admissible(i):
        if policy=="fixed": return True
        return budget_used()+M<=PA
    def try_admit(t):
        while queue:
            i=queue[0];need=s0(i)
            if not head_admissible(i): return
            if free()<need:
                reclaim(t,need-free())
                if free()<need: return
            queue.pop(0)
            S[i]={"W":need,"U":0,"k":0,"busy":False,"T":None,"rec":0,"lastrec":-1e18,"idle_since":t,"comp_pool":0,"comp_ceil":0,"comp_target":0,"start":t,"wait":t-runs[i]["arrive"],"lost":0,"pend":0,"t_last":t,"dec_since":0}
            heapq.heappush(ev,(t,next(seq),"req",i))
    def floor_of(s): return max(M if policy=="hard" else 0, up(s["U"]+2*G))
    def reclaim(t,short):
        if policy=="fixed": return
        for s in S.values():
            if not s["busy"] and s["U"]>0: s["W"]=min(s["W"],max(floor_of(s),up(s["U"]+2*G)))
        need=short-free()
        if need<=0: return
        cands=[(s["W"]-max(M,up(POST+64*K)),j) for j,s in S.items() if s["T"] is None and s["rec"]<MAXREC and t-s["lastrec"]>=COOL]
        cands=[c for c in cands if c[0]>0];cands.sort(reverse=True)
        if sum(c[0] for c in cands)<need: return
        for amt,j in cands:
            if need<=0: break
            take=min(amt,max(need,64*K));S[j]["T"]=S[j]["W"]-take;S[j]["tset"]=t;need-=take
    def deadline(t,force=False):
        for s in S.values():
            if s["T"] is not None and not s["busy"] and (force or t-s["tset"]>=DEADLINE) and t-s["idle_since"]>=120 and s["W"]>s["T"]: s["W"]=s["T"]
    def compact(s,cause):
        if s["U"]>POST: s["lost"]+=s["U"]-POST
        s["U"]=min(s["U"],POST);s["comp_"+cause]+=1;s["pend"]+=1
    tnow=t0;nproc=0;gpu_tok=0
    def advance(t):
        nonlocal tnow
        dt=t-tnow
        if dt>0 and act:
            n=len(act);rd=1000.0/ms(n)
            for j,a in act.items():
                x=dt
                if a[0]>0:
                    use=min(x,a[0]/PRATE);a[0]-=use*PRATE;x-=use
                    if a[0]<1e-6:a[0]=0
                if x>0 and a[1]>0: a[1]=max(0,a[1]-x*rd)
        tnow=t
    def next_internal():
        if not act: return None
        n=len(act);rd=1000.0/ms(n);best=None
        for j,a in act.items():
            tt=a[0]/PRATE if a[0]>0 else a[1]/rd
            if best is None or tt<best: best=tt
        return tnow+max(best,1e-6)
    while ev or act:
        ni=next_internal()
        if ev and (ni is None or ev[0][0]<=ni):
            t,_,kind,i=heapq.heappop(ev);advance(t)
        else:
            advance(ni);t=ni
            for j in [j for j,a in act.items() if a[0]<=1e-6 and a[1]<=1e-6]:
                del act[j];heapq.heappush(ev,(t,next(seq),"done",j))
            continue
        if kind=="arrive":
            queue.append(i);try_admit(t)
            if queue: heapq.heappush(ev,(t+10,next(seq),"tick",-1))
            continue
        if kind=="tick":
            deadline(t);try_admit(t)
            if queue: heapq.heappush(ev,(t+10,next(seq),"tick",-1))
            continue
        if kind=="rework":
            s=S[i];s["busy"]=False;heapq.heappush(ev,(t,next(seq),"req2",i));continue
        s=S[i];reqs=runs[i]["reqs"]
        if kind in("req","req2"):
            k=s["k"];gap,unc,comp,need,_=reqs[k]
            inc=need-(reqs[k-1][3] if k else 0)
            p0=s["pend"]
            if kind=="req":
                if s["T"] is not None:
                    if s["U"]+inc+G>s["T"] and s["U"]>POST: compact(s,"target")
                    s["W"]=max(min(s["W"],s["T"]),up(s["U"]+inc+G)) if s["U"]+inc+G>s["T"] else min(s["W"],s["T"])
                    s["T"]=None;s["rec"]+=1;s["lastrec"]=t
                Un=s["U"]+inc
                if policy=="fixed":
                    if Un+G>s["W"]: compact(s,"ceil");Un=s["U"]+inc
                else:
                    blocked=bool(queue) and head_admissible(queue[0]) and free()<s0(queue[0])
                    if Un+2*G>s["W"] and s["W"]<C:
                        d=min(max(64*K,s["W"]//4),C-s["W"]);within=s["W"]+d<=M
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
                                else: s["gwfail"]=s.get("gwfail",0)+1
                        elif free()>=want-s["W"] and not blocked and s["W"]<C: s["W"]=want
                        if Un+G>s["W"]:
                            cause="ceil" if s["W"]>=C else "pool"
                            if s["U"]>POST: compact(s,cause)
                            Un=s["U"]+inc
                            if Un+G>s["W"]:
                                s["over"]=s.get("over",0)+1
                                s["W"]=up(Un+G)
                    if s["W"]-up(Un+64*K)>=64*K and Un<=POST+inc: s["W"]=up(Un+64*K)
                s["Un"]=Un
                if s["pend"]>p0 and rework>0:
                    s["busy"]=True;heapq.heappush(ev,(t+rework*(s["pend"]-p0),next(seq),"rework",i));continue
            Un=s["Un"]
            extra=s["pend"];s["pend"]=0
            s["U"]=Un;s["busy"]=True;s["gwcur"]=0
            act[i]=[unc+extra*REPRE,comp+extra*SUMTOK]
        elif kind=="done":
            s["busy"]=False;s["idle_since"]=t;s["k"]+=1
            if s["k"]>=len(reqs): res.append((i,s,t));del S[i];try_admit(t)
            else: heapq.heappush(ev,(t+reqs[s["k"]][0],next(seq),"req",i))
            if queue: try_admit(t)
    return runs,res
def summary(runs,res,sat):
    res=sorted(res,key=lambda x:x[2]);N=len(res)
    comp=[s["comp_pool"]+s["comp_target"]+s["comp_ceil"] for _,s,_ in res]
    forced=[s["comp_pool"]+s["comp_target"] for _,s,_ in res]
    t0=min(r["arrive"] for r in runs)
    fin=[te for _,_,te in res]
    out=dict(comp=sum(comp),forced=sum(forced),nocomp=sum(1 for c in comp if c==0)/N,
             lostM=sum(s["lost"] for _,s,_ in res)/1e6,over=sum(s.get("over",0) for _,s,_ in res),
             e2e=st.mean(te-runs[i]["arrive"] for i,_,te in res)/60,
             svc=st.mean(te-s["start"] for _,s,te in res)/60,
             wait=st.mean(s["wait"] for _,s,_ in res)/60,span=(fin[-1]-t0)/3600)
    a,b=fin[int(.1*N)],fin[int(.9*N)];out["tph"]=(int(.9*N)-int(.1*N))/((b-a)/3600)
    out["tph_all"]=N/((fin[-1]-t0)/3600)
    return out
