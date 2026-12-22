import pandas as pd, numpy as np, sys
from feat import *
def events(mask,gap):
    idx=np.flatnonzero(mask); out=[]; last=-10**9
    for i in idx:
        if i-last>=gap: out.append(i); last=i
    return np.array(out,dtype=int)
def signals(k):
    c=k.close; cr=lambda a,b:(a>b)&(a.shift()<=b.shift())
    flat=k.ret_z.abs()<0.5; upm=k.ret_z>1.5; dnm=k.ret_z<-1.5
    zero=c*0
    return {
     "RSI<30": k.rsi<30, "RSI>70": k.rsi>70,
     "MACD golden": cr(k["hist"],zero), "MACD dead": cr(-k["hist"],zero),
     "Cloud break up": cr(c,k.ctop), "Cloud break down": cr(-c,-k.cbot),
     "VAH break up": cr(c,k.vah), "VAL break down": cr(-c,-k.val),
     "flat+takerSELL (absorb?)": flat&(k.cvd_z<-1.5),
     "flat+takerBUY": flat&(k.cvd_z>1.5),
     "flat+OI up": flat&(k.oi_z>1.5),
     "flat+OI up+takerSELL": flat&(k.oi_z>1)&(k.cvd_z<-1),
     "flat+highVol": flat&(k.vol_z>1.5),
     "UP+takerSELL (distrib?)": upm&(k.cvd_z<-0.5),
     "UP+OI down (short cover?)": upm&(k.oi_z<-1),
     "UP+topTraderLS down": upm&(k.top_z<-1),
     "UP+funding hot": upm&(k.fund_z>1.5),
     "DOWN+OI flush": dnm&(k.oi_z<-1.5),
     "DOWN+takerBUY": dnm&(k.cvd_z>0.5),
     "funding very high": k.fund_z>2, "funding very low": k.fund_z<-2,
    }
def table(k,period,H):
    m=(k.index<SPLIT) if period=="IS" else (k.index>=SPLIT)
    lr=np.log(k.open); fwd=(lr.shift(-H-1)-lr.shift(-1)).values*100  # enter next bar open
    base=np.nanmean(fwd[m]); rows={}
    for n,s in signals(k).items():
        e=events(s.values&m,H); x=fwd[e] if len(e) else np.array([]); x=x[~np.isnan(x)]
        if len(x)<20: rows[n]=(len(x),np.nan,np.nan,np.nan); continue
        ex=x-base
        rows[n]=(len(x),ex.mean(),ex.mean()/(ex.std(ddof=1)/np.sqrt(len(x))),(x<0).mean()*100)
    return pd.DataFrame(rows,index=["n","excess%","t","down%"]).T
if __name__=="__main__":
    per=sys.argv[1]
    for s in ["BTCUSDT","XRPUSDT"]:
        k=features(load(s))
        for H in (24,72):
            print(f"\n=== {s} {per} horizon {H}h"); print(table(k,per,H).round(2).to_string())
