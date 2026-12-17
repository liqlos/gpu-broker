import collections,pickle,os,sys,statistics as st
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import load
S=collections.defaultdict(list)
for r in load():
    if r.get("client")!="agent" or r.get("status")!=200 or not r.get("prompt_tokens"):continue
    S[r.get("session") or r["lease_id"]].append(r)
runs=[];qsum=0;gsum=0;removed=0
for k,v in S.items():
    if len(v)<5:continue
    v.sort(key=lambda r:r["ts"]-r["total_s"])
    summ=set(i-1 for i in range(1,len(v)) if v[i]["prompt_tokens"]-v[i-1]["prompt_tokens"]< -20000)
    post=set(i+1 for i in summ)
    reqs=[];need=None;prev_end=None;prevU=None;carry=0;drops=0
    for i,r in enumerate(v):
        s=r["ts"]-r["total_s"];q=r.get("queue_wait_s") or 0
        U=r["prompt_tokens"]+(r.get("completion_tokens") or 0)
        if need is None: need=U
        else:
            d=U-prevU
            if d>0: need+=d
        prevU=U
        gap=0 if prev_end is None else max(0,s-prev_end)
        qsum+=q;gsum+=gap
        prev_end=r["ts"]
        if i in summ:
            carry+=gap;removed+=1;continue
        unc=r["prompt_tokens"]-(r.get("cached_tokens") or 0)
        if i in post: unc=min(unc,2000)
        reqs.append((gap+carry,max(0,unc),r.get("completion_tokens") or 0,need,r["total_s"]-q));carry=0
    runs.append({"key":k,"arrive":v[0]["ts"]-v[0]["total_s"],"reqs":reqs,"drops":len(summ)})
runs.sort(key=lambda r:r["arrive"])
pickle.dump(runs,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"runs2.pkl"),"wb"))
print(len(runs),"runs; removed summary reqs",removed,"; queue wait h",round(qsum/3600,1),"vs tool gaps h",round(gsum/3600,1))
