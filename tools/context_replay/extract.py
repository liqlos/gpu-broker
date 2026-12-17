import gzip,json,glob,collections,pickle,sys
S=collections.defaultdict(list)
for f in sorted(glob.glob((sys.argv[1] if len(sys.argv)>1 else "var/metrics")+"/requests-*")):
    op=gzip.open if f.endswith(".gz") else open
    for line in op(f,"rt"):
        try:r=json.loads(line)
        except:continue
        if r.get("client")!="agent" or r.get("status")!=200 or not r.get("prompt_tokens"):continue
        S[r.get("session") or r["lease_id"]].append((r["ts"]-(r.get("total_s") or 0),r["ts"],r["prompt_tokens"]+(r.get("completion_tokens") or 0),r.get("queue_wait_s") or 0))
runs=[]
for k,v in S.items():
    v.sort()
    if len(v)<5:continue
    reqs=[];need=v[0][2];prev_end=None;drops=0
    for i,(s,e,u,q) in enumerate(v):
        if i>0:
            d=u-v[i-1][2]
            if d>0: need+=d
            else: drops+= d< -20000
        gap=0 if prev_end is None else max(0,s+q-prev_end)
        reqs.append((gap,max(0.1,e-s-q),need))
        prev_end=e
    runs.append({"arrive":v[0][0],"reqs":reqs,"drops":drops})
runs.sort(key=lambda r:r["arrive"])
pickle.dump(runs,open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"runs.pkl"),"wb"))
fin=sorted(r["reqs"][-1][2] for r in runs)
print(len(runs),"runs; need p50",fin[len(fin)//2],"p90",fin[int(.9*len(fin))],"max",fin[-1],"recorded compactions",sum(r["drops"] for r in runs))
