"""모의거래 일지. 시작일 이후 규칙(방법론 B, 4h)이 만든 거래를 그대로 재구성한다.
사용: python3 paper.py   (실시간 API가 안 되면 먼저 python3 dl.py)"""
import argparse, os, pandas as pd, numpy as np
from feat import features, load, D
from bt import rules, backtest, TF, FEE, SLIP
from signal_check import live, LIMITS
ap=argparse.ArgumentParser()
ap.add_argument("--start",default="2026-12-22 16:00",help="UTC. 이 시각 이후 봉의 신호만 기록")
ap.add_argument("--equity",type=float,default=500); ap.add_argument("--risk",type=float,default=0.005)
a=ap.parse_args(); start=pd.Timestamp(a.start); rows=[]
for s in ["BTCUSDT","XRPUSDT"]:
    try: k,src=live(s),"실시간 API"
    except Exception as e: k,src=load(s,"4h"),"저장 파일(지연됨, 이번 달 펀딩비 누락 가능)"
    k=features(k,**TF["4h"]); o=rules(k,"B trend+VolProfile")
    for x in ("l","s"): o[x]=o[x]&(k.index>=start)
    print(f"{s}: 데이터 마지막 봉 {k.index[-1]} UTC, {src}")
    t=backtest(k,o,"4h")
    for r in t.itertuples():
        i=k.index.get_loc(r.entry); px=k.open.iloc[i]; atr=k.atr.iloc[i-1]; d=2*atr
        step,mn=LIMITS[s]; q=int(a.equity*a.risk/d/step+1e-9)*step
        # 마지막 봉에서 끝난 거래는 청산 조건이 없었다면 '보유중'
        j=k.index.get_loc(r.exit); hit=(k.low.iloc[j]<=px-d) if r.side==1 else (k.high.iloc[j]>=px+d)
        ruled=bool(o["xl" if r.side==1 else "xs"].iloc[j-1]) and j>i
        rows.append(dict(symbol=s,side="롱" if r.side==1 else "숏",entry_utc=r.entry,entry=px,stop=px-r.side*d,
            exit_utc=r.exit,status="청산" if (hit or ruled) else "보유중",R=round(r.R,3),qty=round(q,4),
            실거래가능=q*px>=mn))
if not rows: print(f"\n{start} UTC 이후 신호 없음. 기록된 거래 0 / 30"); raise SystemExit
t=pd.DataFrame(rows).sort_values("entry_utc"); t.to_csv(os.path.join(os.path.dirname(D),"paper_log.csv"),index=False,encoding="utf-8-sig")
print("\n"+t.to_string(index=False))
c=t[t.status=="청산"]
if len(c):
    print(f"\n청산 {len(c)} / 30 | 승률 {(c.R>0).mean():.0%} | 평균 {c.R.mean():+.3f}R | 합계 {c.R.sum():+.2f}R (약 {c.R.sum()*a.equity*a.risk:+.1f} USDT)")
