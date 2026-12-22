import urllib.request, re, io, zipfile, sys, pandas as pd
from concurrent.futures import ThreadPoolExecutor
B="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
import os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"data"); os.makedirs(D,exist_ok=True)
def ls(prefix):
    keys=[];marker=""
    while True:
        x=urllib.request.urlopen(f"{B}?prefix={prefix}&marker={marker}",timeout=60).read().decode()
        k=re.findall(r"<Key>([^<]+)</Key>",x); keys+=k
        if "<IsTruncated>true" not in x: break
        marker=k[-1]
    return [k for k in keys if k.endswith(".zip")]
def get(k):
    for i in range(4):
        try:
            raw=urllib.request.urlopen(f"{B}/{k}",timeout=60).read(); break
        except Exception as e:
            if i==3: print("FAIL",k,e); return None
    z=zipfile.ZipFile(io.BytesIO(raw)); b=z.read(z.namelist()[0])
    hdr = not b[:1].isdigit()
    return pd.read_csv(io.BytesIO(b),header=0 if hdr else None)
def fetch(keys):
    with ThreadPoolExecutor(32) as ex: return [d for d in ex.map(get,keys) if d is not None]
cols="open_time open high low close volume close_time qvol trades tb_base tb_quote ig".split()
for s in ["BTCUSDT","XRPUSDT"]:
    keys=ls(f"data/futures/um/monthly/klines/{s}/1h/")
    last=keys[-1][-11:-4]
    daily=[k for k in ls(f"data/futures/um/daily/klines/{s}/1h/") if k[-14:-7]>last]
    dfs=fetch(keys+daily)
    for d in dfs: d.columns=cols
    k=pd.concat(dfs).drop_duplicates("open_time").sort_values("open_time")
    k.to_csv(f"{D}/{s}_1h.csv",index=False)
    f=fetch(ls(f"data/futures/um/monthly/fundingRate/{s}/"))
    for d in f: d.columns=["calc_time","interval_h","rate"]
    pd.concat(f).sort_values("calc_time").to_csv(f"{D}/{s}_funding.csv",index=False)
    mk=ls(f"data/futures/um/daily/metrics/{s}/")
    m=pd.concat(fetch(mk)).sort_values("create_time")
    m.to_csv(f"{D}/{s}_metrics.csv",index=False)
    print(s,len(k),pd.to_datetime(k.open_time.iloc[[0,-1]],unit="ms").tolist(),len(f),"funding months",len(mk),"metric days",m.create_time.iloc[0],m.create_time.iloc[-1])
    print(m.head(2).to_string())
