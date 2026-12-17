import sys,os,json,itertools
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim2 import sim,summary,K
from multiprocessing import Pool
P=[("fixed215",dict(policy="fixed")),("fix215nr",dict(policy="fixed",human=-65536)),("fixed128",dict(policy="fixed",FIX=131072))]
for m in (80,96,128,160,200):
    for c in (256,320,400): P.append((f"M{m}C{c}",dict(policy="hard",M=m*K,C=c*K)))
jobs=[]
for curve in ("pess","mid"):
    for rw in (0,120,300,600):
        for name,kw in P: jobs.append((name,curve,rw,"sat",dict(kw,curve=curve,rework=rw,sat=True)))
for curve in ("pess","mid"):
    for load in (1,2):
        for name,kw in P: jobs.append((name,curve,0,f"x{load}",dict(kw,curve=curve,load=load)))
def go(j):
    name,curve,rw,mode,kw=j
    r,res=sim(**kw);o=summary(r,res,kw.get("sat"));o.update(name=name,curve=curve,rework=rw,mode=mode);return o
if __name__=="__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 8) as p: out=p.map(go,jobs)
    json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results2.json"),"w"),indent=0)
    print(len(out))
