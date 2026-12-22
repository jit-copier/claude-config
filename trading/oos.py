import pandas as pd, numpy as np
from feat import *; from bt import *; import bt, feat
T=pd.read_pickle(D+"/trades.pkl"); S=["BTCUSDT","XRPUSDT"]
sel=[("B trend+VolProfile","4h"),("B trend+VolProfile","1d"),("A trend(Ichi+MACD)","4h"),("E2 lowFunding long only","4h")]
print("== OOS 2024-01~2026-12 (selected on IS)")
for n,tf in sel:
    for s in S+["both"]:
        t=pd.concat([T[(n,tf,x)] for x in (S if s=="both" else [s])]).query("entry>=@SPLIT")
        print(n,tf,s,{a:round(float(b),3) for a,b in stats(t).items()})
print("\n== B 4h by side / by year")
a=pd.concat([T[("B trend+VolProfile","4h",s)].assign(s=s) for s in S])
print(a.groupby(["s","side"]).R.agg(["count","mean","sum"]).round(3))
print(a.groupby([a.entry.dt.year,"s"]).R.agg(["count","sum"]).unstack().round(1))
R=a.R.values; rng=np.random.default_rng(0)
bs=rng.choice(R,(20000,len(R))).mean(1); print("full-period avgR",R.mean().round(3),"95%CI",np.percentile(bs,[2.5,97.5]).round(3))
w=np.sort(R)[::-1]; print("avgR without best 5% trades",w[int(len(w)*.05):].mean().round(3))
# portfolio risk simulation: shuffle blocks of real trade R
a=a.sort_values("exit")
for risk in (0.005,0.01,0.02):
    eq=(1+risk*a.R).cumprod(); dd=(eq/eq.cummax()-1).min()
    mc=[]
    for _ in range(5000):
        idx=(rng.integers(0,len(a),len(a)//10+1)[:,None]+np.arange(10)).ravel()%len(a)
        e=np.cumprod(1+risk*a.R.values[idx][:100]); mc.append(((e/np.maximum.accumulate(e)).min()-1,e[-1]-1))
    mc=np.array(mc)
    print(f"risk {risk:.1%}: hist total {eq.iloc[-1]-1:+.0%} maxDD {dd:.0%} | next100 trades median {np.median(mc[:,1]):+.0%}, P(loss) {(mc[:,1]<0).mean():.0%}, 5% worst DD {np.percentile(mc[:,0],5):.0%}")
x=R<0; m=c=0
for v in x: c=c+1 if v else 0; m=max(m,c)
print("trades",len(R),"max losing streak",m,"trades/month both",round(len(R)/83,1))
print("\n== robustness B 4h (IS | OOS avgR, pooled)")
def variant(label,cm=1.0,stop=2.0,vp=180,va=0.70):
    orig=feat.vprofile
    feat.vprofile=lambda k,win,nb=48,va_=va: orig(k,win,nb,va_)
    res=[]
    for s in S:
        k=features(load(s,"4h"),L=6,zwin=540,vpwin=vp); o=rules(k,"B trend+VolProfile"); o["stop"]=stop
        res.append(backtest(k,o,"4h",cm))
    feat.vprofile=orig
    t=pd.concat(res); i=t.query("entry<@SPLIT").R; q=t.query("entry>=@SPLIT").R
    print(f"{label:12s} IS {i.mean():+.3f} (n={len(i)}) | OOS {q.mean():+.3f} (n={len(q)})")
variant("base"); variant("cost x2",cm=2); variant("cost x3",cm=3)
for st in (1.5,2.5,3.0): variant(f"stop {st}ATR",stop=st)
for v in (90,360): variant(f"VP {v} bars",vp=v)
for v in (0.6,0.8): variant(f"VA {v}",va=v)
k=None
