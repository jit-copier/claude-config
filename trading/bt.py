import pandas as pd, numpy as np, sys
from feat import *
FEE=0.0005; SLIP=0.0002   # per side, taker
TF={"1h":dict(L=24,zwin=24*90,vpwin=24*30),"4h":dict(L=6,zwin=6*90,vpwin=6*30),"1d":dict(L=5,zwin=180,vpwin=60)}
def rules(k,name):
    c=k.close
    up=(c>k.ctop)&(k.tenkan>k.kijun)&(k["hist"]>0); dn=(c<k.cbot)&(k.tenkan<k.kijun)&(k["hist"]<0)
    fresh=lambda x:x&~x.shift(fill_value=False)
    xl=c<k.kijun; xs=c>k.kijun
    o=dict(stop=2.0,maxbars=None,xl=xl,xs=xs,tp=None)
    if name=="A trend(Ichi+MACD)": o.update(l=fresh(up),s=fresh(dn))
    elif name=="B trend+VolProfile": o.update(l=fresh(up&(c>k.vah)),s=fresh(dn&(c<k.val)))
    elif name=="B2 trend+flowFilter":
        o.update(l=fresh(up)&~(k.cvd_z<-0.5)&~(k.fund_z>1.5), s=fresh(dn)&~(k.cvd_z>0.5)&~(k.fund_z<-1.5))
    elif name=="C pullback(cloud+RSI+MACD)":
        turn=(k["hist"]>k["hist"].shift())
        o.update(l=(c>k.ctop)&(k.rsi.rolling(5).min()<40)&fresh(turn), s=(c<k.cbot)&(k.rsi.rolling(5).max()>60)&fresh(~turn),
                 xl=(k.rsi>65)|(c<k.cbot), xs=(k.rsi<35)|(c>k.ctop), maxbars=48)
    elif name=="D range(VAL/VAH+RSI)":
        inside=(k.tenkan-k.kijun).abs()<k.atr
        o.update(l=inside&(k.low<k.val)&(c>k.val)&(k.rsi<45), s=inside&(k.high>k.vah)&(c<k.vah)&(k.rsi>55),
                 xl=c>k.poc, xs=c<k.poc, stop=1.5, maxbars=48)
    elif name=="E funding contrarian":
        o.update(l=fresh(k.fund_z<-2), s=fresh(k.fund_z>2), xl=c*0>1, xs=c*0>1, stop=3.0, maxbars=18)
    elif name=="E2 lowFunding long only":
        o.update(l=fresh(k.fund_z<-2), s=c*0>1, xl=c*0>1, xs=c*0>1, stop=3.0, maxbars=18)
    return o
NAMES=["A trend(Ichi+MACD)","B trend+VolProfile","B2 trend+flowFilter","C pullback(cloud+RSI+MACD)","D range(VAL/VAH+RSI)","E funding contrarian","E2 lowFunding long only"]
def backtest(k,o,tf,cost_mult=1.0):
    if "E" == o.get("_n",""): pass
    O,H,L=k.open.values,k.high.values,k.low.values; atr=k.atr.values; fp=k.fund_pay.values
    l,s,xl,xs=[np.asarray(o[x].fillna(False),bool) for x in ("l","s","xl","xs")]
    fee=(FEE+SLIP)*cost_mult; tr=[]; pos=0; n=len(k); start=200
    for i in range(start,n):
        if pos==0:
            j=i-1
            if l[j]!=s[j] and atr[j]>0:
                pos=1 if l[j] else -1; ent=O[i]; dist=o["stop"]*atr[j]; stp=ent-pos*dist; ei=i; fund=0.0
            else: continue
        ex=None
        if i>ei and ((pos==1 and xl[i-1]) or (pos==-1 and xs[i-1]) or (o["maxbars"] and i-ei>=o["maxbars"])): ex=O[i]
        else:
            fund+=pos*fp[i]*O[i]           # funding settled during this bar
            if pos==1 and L[i]<=stp: ex=min(O[i],stp)
            elif pos==-1 and H[i]>=stp: ex=max(O[i],stp)
        if ex is None and i==n-1: ex=k.close.values[i]
        if ex is not None:
            net=pos*(ex-ent)-fee*(ent+ex)-fund
            tr.append((k.index[ei],k.index[i],pos,net/dist,dist/ent)); pos=0
    return pd.DataFrame(tr,columns=["entry","exit","side","R","stop_pct"])
def stats(t):
    if len(t)<2: return dict(n=len(t))
    R=t.R.values; g=R[R>0].sum(); b=-R[R<0].sum()
    return dict(n=len(R),win=(R>0).mean()*100,avgR=R.mean(),t=R.mean()/(R.std(ddof=1)/np.sqrt(len(R))),PF=g/b if b else np.nan,stop_pct=t.stop_pct.median()*100)
def run_all():
    out={}
    for tf,p in TF.items():
        for s in ["BTCUSDT","XRPUSDT"]:
            k=features(load(s,tf),**p)
            for n in NAMES:
                out[(n,tf,s)]=backtest(k,rules(k,n),tf)
    return out
if __name__=="__main__":
    out=run_all(); pd.to_pickle(out,D+"/trades.pkl")
    rows=[]
    for n in NAMES:
        for tf in TF:
            a={s:out[(n,tf,s)].query("entry<@SPLIT") for s in ["BTCUSDT","XRPUSDT"]}
            st=stats(pd.concat(a.values()))
            rows.append(dict(strategy=n,tf=tf,**st,BTC_R=a["BTCUSDT"].R.mean(),XRP_R=a["XRPUSDT"].R.mean()))
    print("IN-SAMPLE 2020-2023, BTC+XRP pooled, net of fee/slippage/funding")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
