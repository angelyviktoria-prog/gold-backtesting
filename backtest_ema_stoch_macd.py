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
STARTING_CAPITAL=5000.0
RISK_FRACTION=0.01  # dynamic one-percent equity-risk backtest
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
    op=m1.open.to_numpy(); lo=m1.low.to_numpy(); cl=m1.close.to_numpy()
    units=LOT*OZ_PER_LOT
    balance=STARTING_CAPITAL
    pos=None; out=[]; campaign=False
    for i in range(len(m1)):
        if not htf[i]:
            campaign=False
        if a[i] and htf[i]:
            campaign=True

        # Stop is checked before the M5 exit. It is filled at its level:
        # this models a guaranteed maximum-risk stop without gaps/slippage.
        if pos is not None and lo[i]<=pos["stop"]:
            bid=pos["stop"]
            pnl_usd=-pos["risk_usd"]
            trade=close_trade(pos,i,bid,pnl_usd,"DYNAMIC_1PCT_EQUITY_STOP",ix,balance)
            out.append(trade)
            balance+=pnl_usd
            pos=None

        # If the stop was not reached, the completed M5 EMA9/21 bearish cross exits.
        elif pos is not None and e[i]:
            bid=float(op[i])
            pnl_usd=(bid-pos["ask"])*units
            trade=close_trade(pos,i,bid,pnl_usd,"M5_EMA9_DOWN",ix,balance)
            out.append(trade)
            balance+=pnl_usd
            pos=None

        can_start=bool(a[i] and htf[i])
        can_reenter=bool(campaign and r[i] and htf[i])
        if pos is None and (can_start or can_reenter) and local[i].weekday()<5 and balance>0:
            bid=float(op[i]); ask=bid+spread
            risk_usd=balance*RISK_FRACTION
            stop_distance=risk_usd/units
            pos={"entry_i":i,"entry_utc":ix[i].isoformat(),"entry_local":local[i].isoformat(),
                 "bid":bid,"ask":ask,"stop":ask-stop_distance,"spread":spread,
                 "balance_at_entry":balance,"risk_usd":risk_usd,"units":units,
                 "entry_type":"M15_INITIAL" if can_start else "M5_REENTRY"}

    if pos is not None:
        i=len(m1)-1; bid=float(cl[i])
        pnl_usd=(bid-pos["ask"])*units
        out.append(close_trade(pos,i,bid,pnl_usd,"YEAR_END_MARK",ix,balance))
        balance+=pnl_usd
    return pd.DataFrame(out)

def close_trade(p,i,bid,pnl_usd,reason,ix,balance_before):
    risk=p["risk_usd"]
    return {"entry_time_utc":p["entry_utc"],"entry_time_budapest":p["entry_local"],
            "exit_time_utc":ix[i].isoformat(),"entry_type":p["entry_type"],
            "entry_bid":round(p["bid"],3),"entry_ask":round(p["ask"],3),
            "stop_bid":round(p["stop"],3),"exit_bid":round(bid,3),
            "balance_before_trade":round(p["balance_at_entry"],2),
            "risk_budget_1pct_USD":round(risk,2),
            "stop_distance_price":round(p["ask"]-p["stop"],3),
            "result_USD":round(pnl_usd,2),
            "result_R":round(pnl_usd/risk,4) if risk else 0,
            "balance_after_trade":round(balance_before+pnl_usd,2),
            "exit_reason":reason,
            "holding_minutes":int((ix[i]-pd.Timestamp(p["entry_utc"])).total_seconds()/60),
            "spread":p["spread"]}

def summarize(t,spread):
    if t.empty:
        return {"spread":spread,"starting_capital_USD":STARTING_CAPITAL,
                "ending_capital_USD":STARTING_CAPITAL,"net_profit_USD":0.0,"trades":0}
    v=t["result_USD"].astype(float)
    wins=v[v>0]; losses=v[v<0]
    eq=STARTING_CAPITAL+v.cumsum()
    pf=float(wins.sum()/abs(losses.sum())) if losses.sum()<0 else None
    return {"spread":spread,"starting_capital_USD":STARTING_CAPITAL,
            "ending_capital_USD":round(float(eq.iloc[-1]),2),
            "net_profit_USD":round(float(v.sum()),2),
            "trades":int(len(t)),
            "initial_entries":int((t.entry_type=="M15_INITIAL").sum()),
            "re_entries":int((t.entry_type=="M5_REENTRY").sum()),
            "win_rate_pct":round(float((v>0).mean()*100),2),
            "profit_factor":round(pf,3) if pf is not None else None,
            "max_drawdown_USD":round(float((eq-eq.cummax().clip(lower=STARTING_CAPITAL)).min()),2),
            "stop_count":int((t.exit_reason=="DYNAMIC_1PCT_EQUITY_STOP").sum()),
            "m5_exit_count":int((t.exit_reason=="M5_EMA9_DOWN").sum()),
            "year_end_count":int((t.exit_reason=="YEAR_END_MARK").sum())}

def main():
    m1=load_data(); a,r,e,htf,info=signals(m1)
    base=backtest(m1,a,r,e,htf,0.30)
    base.to_csv(OUT/"trades.csv",index=False)
    if not base.empty:
        eq=base[["entry_time_budapest","exit_time_utc","result_USD","exit_reason","balance_after_trade"]].copy()
        eq["equity_USD"]=eq["balance_after_trade"]
        eq.to_csv(OUT/"equity_curve.csv",index=False)
        z=base.copy()
        z["month"]=pd.to_datetime(z.entry_time_utc,utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m")
        z.groupby("month").agg(trades=("result_USD","size"),
          net_USD=("result_USD","sum"),
          win_rate_pct=("result_USD",lambda s:(s>0).mean()*100)).reset_index().to_csv(OUT/"monthly.csv",index=False)
    sensitivity=[]
    for s in SPREADS:
        t=backtest(m1,a,r,e,htf,s); sensitivity.append(summarize(t,s))
    pd.DataFrame(sensitivity).to_csv(OUT/"spread_sensitivity.csv",index=False)
    report={"period_utc":[m1.index[0].isoformat(),m1.index[-1].isoformat()],"data":info,
      "rules":{"direction":"LONG only","h4_h1":"Stochastic %K itself rises versus prior completed candle; MACD main line itself rises versus prior completed candle; no %K/%D or MACD/signal-line relationship required",
      "m15_entry":"EMA9 crosses above EMA21 while Stochastic %K and MACD main line both rise versus their prior completed M15 candle",
      "m5_exit":"EMA9 crosses below EMA21; filled at next M1 open",
      "m5_reentry":"after exit, fresh M5 EMA9 cross above EMA21 while H4/H1 filters remain bullish",
      "stop":"maximum 1% of current account balance at each entry; stop distance is recalculated from current balance and fixed 0.30 lot; no take profit requested","size":"0.30 lot fixed"},
      "assumptions":{"data":"BID-only M1 OHLC","spread_base":0.30,"spread_sensitivity":SPREADS,
      "slippage":"not modeled","commission":"not modeled","contract":"assumed 100 oz/lot; broker-specific; 0.30 lot = 30 oz",
      "starting_capital_USD":STARTING_CAPITAL,
      "risk_rule":"At each new entry, risk budget = 1% of current realized account balance; fixed 0.30 lot is retained, so the stop price distance changes with account balance.",
      "important":"1% is account-balance risk, not 1% of gold price. Stop fills at its calculated level with no slippage/gap overrun; commission is excluded. Contract assumed 100 oz/lot.",
      "signals":"completed timeframe bars only; fill at next available M1 open","session":"all available weekday market hours"},
      "base_result":summarize(base,0.30),"spread_sensitivity":sensitivity}
    (OUT/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (OUT/"report.md").write_text("# XAUUSD 2025 EMA/Stochastic/MACD backtest\n\n"
      "H4/H1: Stochastic %K and MACD main line must each be higher than on the previous completed candle; no comparison against Stochastic %D or MACD signal line is required. M15: Stochastic %K and MACD main line both rise and EMA9 crosses above EMA21. M5: EMA9 crossing below EMA21 exits; a fresh M5 EMA9 cross above EMA21 permits re-entry while H4/H1 values keep rising. Long only.\n\n"
      "Stop risk is 1% of the current account balance at each entry. With fixed 0.30 lot and an assumed 100 oz/lot contract, the stop price distance is recalculated from the current balance. Stops are filled at their level; slippage, gaps and commission are not modeled.\n\n"
      "Base result:\n\n"+json.dumps(report["base_result"],indent=2)+"\n\nSpread sensitivity:\n\n"+json.dumps(sensitivity,indent=2)+"\n",
      encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
