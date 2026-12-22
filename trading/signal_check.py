"""현재 상태 판정 (방법론 B, 4시간봉).  사용: python3 signal_check.py --equity 500
실시간 API가 막혀 있으면 dl.py로 받아 둔 과거 파일을 쓰며, 그 사실을 출력한다."""
import argparse, json, urllib.request, pandas as pd, numpy as np
from feat import features, load
from bt import rules, TF
API="https://fapi.binance.com/fapi/v1"
LIMITS={"BTCUSDT":(0.001,100),"XRPUSDT":(0.1,5)}   # (수량 단위, 최소 명목) 기억에 의한 값: 주문창에서 확인
def get(u): return json.load(urllib.request.urlopen(u,timeout=20))
def live(s):
    now=pd.Timestamp.now("UTC").tz_localize(None)
    r=get(f"{API}/klines?symbol={s}&interval=4h&limit=1500")
    k=pd.DataFrame([x[:12] for x in r]).astype(float)
    k=k[pd.to_datetime(k[6],unit="ms")<now]            # closed bars only
    k.index=pd.to_datetime(k[0],unit="ms")
    k=k[[1,2,3,4,5,9,7]]; k.columns="open high low close volume tb_base qvol".split()
    f=pd.DataFrame(get(f"{API}/fundingRate?symbol={s}&limit=1000"))
    f=pd.Series(f.fundingRate.astype(float).values,index=pd.to_datetime(f.fundingTime,unit="ms").dt.floor("4h"))
    k["funding"]=f.groupby(level=0).last().reindex(k.index).ffill(); k["fund_pay"]=f.groupby(level=0).sum().reindex(k.index).fillna(0.0)
    k["oi"]=np.nan; k["top_ls"]=np.nan; k["acc_ls"]=np.nan
    return k
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--equity",type=float,default=500); ap.add_argument("--risk",type=float,default=0.005)
    a=ap.parse_args()
    for s in ["BTCUSDT","XRPUSDT"]:
        try: k,src=live(s),"실시간 API"
        except Exception as e: k,src=load(s,"4h"),f"저장된 과거 파일 (실시간 아님: {e})"
        k=features(k,**TF["4h"]); o=rules(k,"B trend+VolProfile"); x=k.iloc[-1]; c=x.close
        print(f"\n[{s}] 마지막 확정 4h봉 {k.index[-1]} UTC(시작시각) / 데이터: {src}")
        print(f" 종가 {c:.6g} | 구름 {x.cbot:.6g}~{x.ctop:.6g} | 전환 {x.tenkan:.6g} 기준 {x.kijun:.6g}")
        print(f" VAL {x['val']:.6g} POC {x.poc:.6g} VAH {x.vah:.6g} | RSI {x.rsi:.1f} | MACD hist {x['hist']:+.4g} | ATR {x.atr:.4g}")
        print(f" 관찰용(진입근거 아님): 시장가 매수-매도 z {x.cvd_z:+.2f}, 가격변화 z {x.ret_z:+.2f}, 펀딩 {x.funding*100:+.4f}%")
        for side,name,conds in [(1,"롱",[c>x.ctop,x.tenkan>x.kijun,x["hist"]>0,c>x.vah]),(-1,"숏",[c<x.cbot,x.tenkan<x.kijun,x["hist"]<0,c<x["val"]])]:
            lab=["구름","전환/기준","MACD","매물대"]
            fresh=bool(o["l" if side==1 else "s"].iloc[-1])
            print(f" {name}: "+" ".join(f"{n}{'O' if v else 'X'}" for n,v in zip(lab,conds))+("  => 신규 진입 신호" if fresh else "  (신규 신호 아님)"))
            if fresh:
                d=2*x.atr; step,mn=LIMITS[s]
                q=int(a.equity*a.risk/d/step+1e-9)*step      # round DOWN to lot step
                if q*c<mn: print(f"   주문 불가: 위험 한도 내 수량 {q:.6g}의 명목 {q*c:.1f} < 최소 {mn} USDT => 건너뜀"); continue
                print(f"   다음 봉 시가 진입, 손절 {c-side*d:.6g} (실제 체결가 ∓ {d:.4g}), 수량 {q:.6g} (명목 {q*c:.1f} USDT)")
