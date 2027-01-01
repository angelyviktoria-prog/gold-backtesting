import json
from pathlib import Path
import pandas as pd
import numpy as np

DATA=Path("xauusd-m1-bid-2025-01-01-2026-01-01.csv")
OUT=Path("results_ema_stoch_macd")
OUT.mkdir(exist_ok=True)
TZ="Europe/Budapest"
LOT=0.30
OZ_PER_LOT=100.0
STOP_PCT=0.02
SPREADS=[0.20,0.30,0.50,0.75]

def load_data():
    d=pd.read_csv(DATA,usecols=["timestamp","open","high","low","close","volume"])
    d["timestamp"]=pd.to_datetime(d.timestamp,unit="ms",utc=True)
    d=d.sort_values("timestamp").drop_duplicates("timestamp",keep="last").set_index("timestamp")
    return d.dropna(subset=["open","high","low","close"])

def resample(d,rule,n):
    x=d.resample(rule,label="right",closed="left").agg(
        open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),
        volume=("volume","sum"),count=("close","count"))
    return x[x["count"]>=n].dropna(subset=["open","high","low","close"]).copy()

def ema(s,n):
    return s.ewm(span=n,adjust=False,min_periods=n).mean()

def calc(b):
    x=b.copy()
    low=x.low.rolling(14,min_periods=14).min()
    high=x.high.rolling(14,min_periods=14).max()
    raw=100*(x.close-low)/(high-low).replace(0,np.nan)
    x["k"]=raw.rolling(3,min_periods=3).mean()
    x["d"]=x.k.rolling(3,min_periods=3).mean()
    x["macd"]=ema(x.close,12)-ema(x.close,26)
    x["macd_signal"]=ema(x.macd,9)
    x["hist"]=x.macd-x.macd_signal
    x["ema9"]=ema(x.close,9)
    x["ema21"]=ema(x.close,21)
    x["up"]=((x.ema9>x.ema21)&(x.ema9.shift(1)<=x.ema21.shift(1)))
    x["down"]=((x.ema9<x.ema21)&(x.ema9.shift(1)>=x.ema21.shift(1)))
    x["stoch_up"]=x.k>x.k.shift(1)
    x["macd_up"]=x.macd>x.macd.shift(1)
    return x

def merge_tf(a,b):
    a=a.reset_index().rename(columns={"timestamp":"ts"})
    b=b.reset_index().rename(columns={"timestamp":"ts"})
    if "ts" not in a.columns: a=a.rename(columns={a.columns[0]:"ts"})
    if "ts" not in b.columns: b=b.rename(columns={b.columns[0]:"ts"})
    return pd.merge_asof(a.sort_values("ts"),b.sort_values("ts"),on="ts",direction="backward")

def signals(m1):
    m5=calc(resample(m1,"5min",4))
    m15=calc(resample(m1,"15min",12))
    h1=calc(resample(m1,"1h",50))
    h4=calc(resample(m1,"4h",200))
    h1f=h1[["stoch_up","macd_up"]].rename(columns={"stoch_up":"h1s","macd_up":"h1m"})
    h4f=h4[["stoch_up","macd_up"]].rename(columns={"stoch_up":"h4s","macd_up":"h4m"})
    p=m15[["up","stoch_up","macd","hist"]].copy()
    p["m15_macd_rising"]=p.macd>p.macd.shift(1)
    p=merge_tf(p,h1f)
    p=merge_tf(p.set_index("ts"),h4f).set_index("ts")
    p["htf"]=p[["h1s","h1m","h4s","h4m"]].fillna(False).all(axis=1)
    p["initial"]=p.up.fillna(False)&p.stoch_up.fillna(False)&p.m15_macd_rising.fillna(False)&p.htf
    q=merge_tf(m5[["up","down"]],h1f)
    q=merge_tf(q.set_index("ts"),h4f).set_index("ts")
    q["htf"]=q[["h1s","h1m","h4s","h4m"]].fillna(False).all(axis=1)
    q["reentry"]=q.up.fillna(False)&q.htf
    ix=m1.index
    a=np.zeros(len(ix),bool); r=np.zeros(len(ix),bool); e=np.zeros(len(ix),bool)
    def mapit(frame,col,target):
        for t in frame.index[frame[col].fillna(False)]:
            j=ix.searchsorted(t,side="left")
            if j<len(ix): target[j]=True
    mapit(p,"initial",a); mapit(q,"reentry",r); mapit(q,"down",e)
    minute_times=pd.DataFrame({"ts":m1.index})
    htf_frame=q[["htf"]].reset_index().sort_values("ts")
    htf_values=pd.merge_asof(minute_times.sort_values("ts"),htf_frame,on="ts",direction="backward")["htf"].fillna(False).to_numpy(dtype=bool)
    info={"m1_rows":len(m1),"m5_bars":len(m5),"m15_bars":len(m15),"h1_bars":len(h1),"h4_bars":len(h4),
          "m15_initial_signals":int(a.sum()),"m5_reentry_signals":int(r.sum()),"m5_exit_signals":int(e.sum())}
    return a,r,e,htf_values,info

def backtest(m1,a,r,e,htf,spread):
    ix=m1.index; local=ix.tz_convert(TZ)
    op=m1.open.to_numpy(); hi=m1.high.to_numpy(); lo=m1.low.to_numpy(); cl=m1.close.to_numpy()
    pos=None; out=[]; campaign=False
    for i in range(len(m1)):
        if not htf[i]:
            campaign=False
        if a[i] and htf[i]:
            campaign=True
        if pos is not None and e[i]:
            bid=float(op[i]); pnl=bid-pos["ask"]
            out.append(close_trade(pos,i,bid,pnl,"M5_EMA9_DOWN",ix))
            pos=None
        can_start = bool(a[i] and htf[i])
        can_reenter = bool(campaign and r[i] and htf[i])
        if pos is None and (can_start or can_reenter) and local[i].weekday()<5:
            bid=float(op[i]); ask=bid+spread
            pos={"entry_i":i,"entry_utc":ix[i].isoformat(),"entry_local":local[i].isoformat(),
                 "bid":bid,"ask":ask,"stop":ask*(1-STOP_PCT),"spread":spread,
                 "entry_type":"M15_INITIAL" if can_start else "M5_REENTRY"}
        if pos is not None and lo[i]<=pos["stop"]:
            bid=min(float(op[i]),pos["stop"]) if op[i]<pos["stop"] else pos["stop"]
            pnl=bid-pos["ask"]
            out.append(close_trade(pos,i,bid,pnl,"FIXED_2_PERCENT_STOP",ix))
            pos=None
    if pos is not None:
        i=len(m1)-1; bid=float(cl[i]); pnl=bid-pos["ask"]
        out.append(close_trade(pos,i,bid,pnl,"YEAR_END_MARK",ix))
    return pd.DataFrame(out)

def close_trade(p,i,bid,pnl,reason,ix):
    risk=p["ask"]-p["stop"]
    return {"entry_time_utc":p["entry_utc"],"entry_time_budapest":p["entry_local"],
            "exit_time_utc":ix[i].isoformat(),"entry_type":p["entry_type"],
            "entry_bid":round(p["bid"],3),"entry_ask":round(p["ask"],3),
            "stop_bid":round(p["stop"],3),"exit_bid":round(bid,3),
            "stop_distance_price":round(risk,3),"result_price":round(pnl,3),
            "result_R":round(pnl/risk,4),"result_USD_0.30lot_assuming_100oz":round(pnl*LOT*OZ_PER_LOT,2),
            "exit_reason":reason,"holding_minutes":int((ix[i]-pd.Timestamp(p["entry_utc"])).total_seconds()/60),
            "spread":p["spread"]}

def summarize(t,spread):
    if t.empty: return {"spread":spread,"trades":0,"net_USD":0,"win_rate_pct":0,"profit_factor":None}
    v=t["result_USD_0.30lot_assuming_100oz"]; w=v[v>0]; l=v[v<0]
    eq=v.cumsum(); pf=float(w.sum()/abs(l.sum())) if l.sum()<0 else None
    return {"spread":spread,"trades":len(t),"initial_entries":int((t.entry_type=="M15_INITIAL").sum()),
            "re_entries":int((t.entry_type=="M5_REENTRY").sum()),"win_rate_pct":round((v>0).mean()*100,2),
            "gross_profit_USD":round(w.sum(),2),"gross_loss_USD":round(l.sum(),2),
            "net_USD":round(v.sum(),2),"profit_factor":round(pf,3) if pf is not None else None,
            "average_trade_USD":round(v.mean(),2),"max_drawdown_USD":round((eq-eq.cummax().clip(lower=0)).min(),2),
            "average_holding_minutes":round(t.holding_minutes.mean(),1),
            "stop_count":int((t.exit_reason=="FIXED_2_PERCENT_STOP").sum()),
            "m5_exit_count":int((t.exit_reason=="M5_EMA9_DOWN").sum()),
            "year_end_count":int((t.exit_reason=="YEAR_END_MARK").sum()),
            "best_trade_USD":round(v.max(),2),"worst_trade_USD":round(v.min(),2)}

def main():
    m1=load_data(); a,r,e,htf,info=signals(m1)
    base=backtest(m1,a,r,e,htf,0.30)
    base.to_csv(OUT/"trades.csv",index=False)
    if not base.empty:
        eq=base[["entry_time_budapest","exit_time_utc","result_USD_0.30lot_assuming_100oz","exit_reason"]].copy()
        eq["equity_USD"]=eq["result_USD_0.30lot_assuming_100oz"].cumsum()
        eq.to_csv(OUT/"equity_curve.csv",index=False)
        z=base.copy()
        z["month"]=pd.to_datetime(z.entry_time_utc,utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m")
        z.groupby("month").agg(trades=("result_USD_0.30lot_assuming_100oz","size"),
          net_USD=("result_USD_0.30lot_assuming_100oz","sum"),
          win_rate_pct=("result_USD_0.30lot_assuming_100oz",lambda s:(s>0).mean()*100)).reset_index().to_csv(OUT/"monthly.csv",index=False)
    sensitivity=[]
    for s in SPREADS:
        t=backtest(m1,a,r,e,htf,s); sensitivity.append(summarize(t,s))
    pd.DataFrame(sensitivity).to_csv(OUT/"spread_sensitivity.csv",index=False)
    report={"period_utc":[m1.index[0].isoformat(),m1.index[-1].isoformat()],"data":info,
      "rules":{"direction":"LONG only","h4_h1":"Stochastic %K itself rises versus prior completed candle; MACD main line itself rises versus prior completed candle; no %K/%D or MACD/signal-line relationship required",
      "m15_entry":"EMA9 crosses above EMA21 while Stochastic %K and MACD main line both rise versus their prior completed M15 candle",
      "m5_exit":"EMA9 crosses below EMA21; filled at next M1 open",
      "m5_reentry":"after exit, fresh M5 EMA9 cross above EMA21 while H4/H1 filters remain bullish",
      "stop":"fixed 2% below entry execution price; no take profit requested","size":"0.30 lot"},
      "assumptions":{"data":"BID-only M1 OHLC","spread_base":0.30,"spread_sensitivity":SPREADS,
      "slippage":"not modeled","commission":"not modeled","contract":"assumed 100 oz/lot; broker-specific; 0.30 lot = 30 oz",
      "important":"2% is interpreted as percentage of gold entry price, NOT account balance. Each stop at gold 2650 approx costs USD 1590 before spread/fees at assumed contract size.",
      "signals":"completed timeframe bars only; fill at next available M1 open","session":"all available weekday market hours"},
      "base_result":summarize(base,0.30),"spread_sensitivity":sensitivity}
    (OUT/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (OUT/"report.md").write_text("# XAUUSD 2025 EMA/Stochastic/MACD backtest\n\n"
      "H4/H1: Stochastic %K and MACD main line must each be higher than on the previous completed candle; no comparison against Stochastic %D or MACD signal line is required. M15: Stochastic %K and MACD main line both rise and EMA9 crosses above EMA21. M5: EMA9 crossing below EMA21 exits; a fresh M5 EMA9 cross above EMA21 permits re-entry while H4/H1 values keep rising. Long only.\n\n"
      "Stop is interpreted as 2% of gold entry price, not 2% of account balance. At 0.30 lot and assumed 100 oz/lot, one stop around gold 2650 is about USD 1590 before costs. Contract size must be verified with the broker.\n\n"
      "Base result:\n\n"+json.dumps(report["base_result"],indent=2)+"\n\nSpread sensitivity:\n\n"+json.dumps(sensitivity,indent=2)+"\n",
      encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
