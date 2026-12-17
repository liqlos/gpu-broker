import gzip,json,glob,os,pickle
M=os.environ.get("BROKER_METRICS",os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","var","metrics"))
C=os.path.join(os.path.dirname(os.path.abspath(__file__)),"reqs.pkl")
def load():
    if os.path.exists(C): return pickle.load(open(C,"rb"))
    R=[]
    for f in sorted(glob.glob(M+"/requests-*")):
        op=gzip.open if f.endswith(".gz") else open
        for line in op(f,"rt"):
            try:R.append(json.loads(line))
            except:pass
    R.sort(key=lambda r:r["ts"]);pickle.dump(R,open(C,"wb"));return R
def engine():
    E=[]
    for f in sorted(glob.glob(M+"/engine-*")):
        op=gzip.open if f.endswith(".gz") else open
        for line in op(f,"rt"):
            try:E.append(json.loads(line))
            except:pass
    E.sort(key=lambda r:r["ts"]);return E
