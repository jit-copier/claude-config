import pandas as pd, numpy as np
import os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"data"); SPLIT=pd.Timestamp("2024-01-01")
def load(s, tf="1h"):
    k=pd.read_csv(f"{D}/{s}_1h.csv"); k.index=pd.to_datetime(k.open_time,unit="ms")
    k=k[["open","high","low","close","volume","tb_base","qvol"]]
    m=pd.read_csv(f"{D}/{s}_metrics.csv").drop_duplicates("create_time")
    m.index=pd.to_datetime(m.create_time)
    m=m[["sum_open_interest","sum_toptrader_long_short_ratio","count_long_short_ratio"]].astype(float)
    m.columns=["oi","top_ls","acc_ls"]; m=m[m.oi>0]
    m=m.resample("1h").last()
    k=k.join(m)
    f=pd.read_csv(f"{D}/{s}_funding.csv"); f.index=pd.to_datetime(f.calc_time,unit="ms").dt.floor("1h")
    k["fund_pay"]=f.rate.groupby(level=0).sum().reindex(k.index).fillna(0.0)
    k["funding"]=f.rate.groupby(level=0).last().reindex(k.index).ffill()
    if tf!="1h":
        agg=dict(open="first",high="max",low="min",close="last",volume="sum",tb_base="sum",qvol="sum",oi="last",top_ls="last",acc_ls="last",fund_pay="sum",funding="last")
        k=k.resample(tf).agg(agg).dropna(subset=["close"])
    return k
def vprofile(k,win,nb=48,va=0.70):
    tp=((k.high+k.low+k.close)/3).values; v=k.volume.values
    n=len(k); poc=np.full(n,np.nan); vah=poc.copy(); val=poc.copy()
    for i in range(win,n):
        p=tp[i-win:i]                       # past bars only
        h,e=np.histogram(p,bins=nb,weights=v[i-win:i])
        c=int(h.argmax()); lo=hi=c; tot=h.sum(); acc=h[c]
        while acc<va*tot:
            l=h[lo-1] if lo>0 else -1; r=h[hi+1] if hi<nb-1 else -1
            if r>=l: hi+=1; acc+=r
            else: lo-=1; acc+=l
        poc[i]=(e[c]+e[c+1])/2; val[i]=e[lo]; vah[i]=e[hi+1]
    return poc,vah,val
def features(k,L=24,zwin=24*90,vpwin=24*30):
    c,h,l=k.close,k.high,k.low
    d=c.diff(); up=d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    dn=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    k["rsi"]=100-100/(1+up/dn)
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    k["macd"]=macd; k["hist"]=macd-macd.ewm(span=9,adjust=False).mean()
    mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
    ten,kij=mid(9),mid(26); sa=((ten+kij)/2).shift(26); sb=mid(52).shift(26)
    k["tenkan"],k["kijun"]=ten,kij
    k["ctop"]=np.maximum(sa,sb); k["cbot"]=np.minimum(sa,sb)
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    k["atr"]=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    k["poc"],k["vah"],k["val"]=vprofile(k,vpwin)
    delta=2*k.tb_base-k.volume
    cvd=delta.rolling(L).sum()/k.volume.rolling(L).sum()
    z=lambda x:(x-x.rolling(zwin,min_periods=zwin//3).mean())/x.rolling(zwin,min_periods=zwin//3).std()
    k["cvd_z"]=z(cvd)
    lr=np.log(c); vol=lr.diff().rolling(zwin,min_periods=zwin//3).std()
    k["ret_z"]=(lr-lr.shift(L))/(vol*np.sqrt(L))
    k["vol_z"]=z(np.log(k.volume.rolling(L).sum()))
    k["oi_z"]=z(np.log(k.oi).diff(L))
    k["top_z"]=z(k.top_ls.diff(L))
    k["fund_z"]=z(k.funding)
    return k
