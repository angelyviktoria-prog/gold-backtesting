#!/usr/bin/env python3
from pathlib import Path
import json
import pandas as pd
import numpy as np

DATA = Path("xauusd-m1-bid-2025-01-01-2026-01-01.csv")
OUT = Path("results")
OUT.mkdir(exist_ok=True)
TZ = "Europe/Budapest"
LOT_SIZE = 0.03
CONTRACT_OZ_PER_LOT = 100.0  # illustrative only; broker-specific
BUFFER = 0.20
MIN_STOP = 1.00
MAX_STOP = 8.00
BASE_SPREAD = 0.30
BASE_RR = 2.0

def load_m1(path):
    df = pd.read_csv(path, usecols=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"])

def resample_ohlc(m1, rule, min_count):
    x = m1.resample(rule, label="right", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), n=("close", "count"))
    return x.loc[x.n >= min_count].dropna(subset=["open", "high", "low", "close"]).copy()

def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()

def rsi(s, n=6):
    d = s.diff()
    gain = d.clip(lower=0).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    v = 100 - 100/(1 + gain/loss.replace(0, np.nan))
    return v.mask((loss == 0) & (gain > 0), 100)

def trend_features(bars, prefix):
    z = pd.DataFrame(index=bars.index)
    z[prefix+"_ema20"] = ema(bars.close, 20)
    z[prefix+"_ema50"] = ema(bars.close, 50)
    z[prefix+"_long"] = (bars.close > z[prefix+"_ema20"]) & (z[prefix+"_ema20"] > z[prefix+"_ema50"])
    z[prefix+"_short"] = (bars.close < z[prefix+"_ema20"]) & (z[prefix+"_ema20"] < z[prefix+"_ema50"])
    return z

def merge_tf(left, right):
    a = left.reset_index().rename(columns={left.index.name or "index":"ts"}).sort_values("ts")
    b = right.reset_index().rename(columns={right.index.name or "index":"ts"}).sort_values("ts")
    return pd.merge_asof(a, b, on="ts", direction="backward")

def make_signals(m1):
    m5 = resample_ohlc(m1, "5min", 4)
    m15 = resample_ohlc(m1, "15min", 12)
    h1 = resample_ohlc(m1, "1h", 50)
    h4 = resample_ohlc(m1, "4h", 200)
    h1f, h4f = trend_features(h1, "h1"), trend_features(h4, "h4")

    p = m15.copy()
    p["ema20"] = ema(p.close, 20)
    p["swing_low"] = p.low.rolling(3, min_periods=3).min()
    p["swing_high"] = p.high.rolling(3, min_periods=3).max()
    p = merge_tf(p, h1f)
    p = merge_tf(p.set_index("ts"), h4f).set_index("ts")
    p["pb_long"] = (p.low <= p.ema20) & (p.close > p.ema20) & p.h1_long & p.h4_long
    p["pb_short"] = (p.high >= p.ema20) & (p.close < p.ema20) & p.h1_short & p.h4_short
    el = p.loc[p.pb_long, ["swing_low","swing_high"]].copy()
    el["pb_dir"] = 1
    es = p.loc[p.pb_short, ["swing_low","swing_high"]].copy()
    es["pb_dir"] = -1
    events = pd.concat([el,es]).sort_index()
    events.index.name = "event_time"
    events = events.reset_index().rename(columns={"swing_low":"pb_low","swing_high":"pb_high"}).sort_values("event_time")

    t = m5.copy()
    t["ema6"], t["ema10"] = ema(t.close,6), ema(t.close,10)
    t["rsi6"] = rsi(t.close,6)
    t["prior_high3"] = t.high.shift(1).rolling(3,min_periods=3).max()
    t["prior_low3"] = t.low.shift(1).rolling(3,min_periods=3).min()
    t = merge_tf(t,h1f)
    t = merge_tf(t.set_index("ts"),h4f).set_index("ts")
    t = pd.merge_asof(t.reset_index().sort_values("ts"),events,left_on="ts",right_on="event_time",direction="backward").set_index("ts")
    t["pb_age_min"] = (t.index - pd.to_datetime(t.event_time,utc=True)).dt.total_seconds()/60.0
    fresh = t.pb_age_min.between(0,15,inclusive="both")
    t["long_signal"] = fresh & (t.pb_dir==1) & t.h1_long & t.h4_long & (t.close>t.prior_high3) & (t.ema6>t.ema10) & (t.rsi6>50)
    t["short_signal"] = fresh & (t.pb_dir==-1) & t.h1_short & t.h4_short & (t.close<t.prior_low3) & (t.ema6<t.ema10) & (t.rsi6<50)
    return m5,m15,h1,h4,t

def max_dd(rs):
    if not rs: return 0.0
    e = pd.Series(rs,dtype=float).cumsum()
    return float((e-e.cummax().clip(lower=0)).min())

def backtest(m1, signals, spread, rr):
    idx = m1.index
    local_idx = idx.tz_convert(TZ)
    op, hi, lo, cl = (m1[c].to_numpy() for c in ["open","high","low","close"])
    trades, skipped, last_exit = [], 0, -1
    used_events = set()
    candidates = signals.loc[signals.long_signal | signals.short_signal]
    for sig_time,row in candidates.iterrows():
        side = 1 if bool(row.long_signal) else -1
        event_time = pd.Timestamp(row.event_time)
        if event_time in used_events: continue
        ei = int(idx.searchsorted(sig_time,side="left"))
        if ei >= len(idx) or ei <= last_exit: continue
        et, lt = idx[ei], local_idx[ei]
        minute = lt.hour*60+lt.minute
        if lt.weekday()>=5 or minute<480 or minute>1195: continue
        entry_bid, entry_ask = float(op[ei]), float(op[ei])+spread
        if side==1:
            stop = float(row.pb_low)-BUFFER
            risk = entry_ask-stop
            target = entry_ask+rr*risk
        else:
            stop = float(row.pb_high)+spread+BUFFER
            risk = stop-entry_bid
            target = entry_bid-rr*risk
        if not (MIN_STOP<=risk<=MAX_STOP):
            skipped+=1
            continue

        xi, xp, reason = None,None,None
        for j in range(ei,len(idx)):
            now = local_idx[j]
            if now.date()!=lt.date() or now.hour>=20:
                k=max(ei,j-1)
                xi=k
                xp=float(cl[k]) if side==1 else float(cl[k])+spread
                reason="session_close"
                break
            if side==1:
                hit_sl,hit_tp = lo[j]<=stop, hi[j]>=target
            else:
                hit_sl,hit_tp = hi[j]+spread>=stop, lo[j]+spread<=target
            if hit_sl:
                xi,xp,reason=j,stop,"stop_loss"
                break
            if hit_tp:
                xi,xp,reason=j,target,"take_profit"
                break
        if xi is None:
            xi=len(idx)-1
            xp=float(cl[xi]) if side==1 else float(cl[xi])+spread
            reason="end_of_data"
        entry_exec=entry_ask if side==1 else entry_bid
        pnl_price=(float(xp)-entry_exec) if side==1 else (entry_exec-float(xp))
        r_mult=pnl_price/risk
        pnl_usd=pnl_price*LOT_SIZE*CONTRACT_OZ_PER_LOT
        trades.append({
            "entry_time_utc":et.isoformat(),"entry_time_budapest":lt.isoformat(),
            "exit_time_utc":idx[xi].isoformat(),"direction":"LONG" if side==1 else "SHORT",
            "pullback_time_utc":event_time.isoformat(),"entry_bid":round(entry_bid,3),
            "entry_execution_price":round(entry_exec,3),"stop_execution_price":round(stop,3),
            "target_execution_price":round(target,3),"exit_execution_price":round(float(xp),3),
            "stop_distance_price":round(risk,3),"result_price":round(pnl_price,3),
            "result_R":round(r_mult,4),"result_USD_0.03lot_assuming_100oz":round(pnl_usd,2),
            "exit_reason":reason,"holding_minutes":int((idx[xi]-et).total_seconds()/60),
            "spread_assumption":spread,"rr_target":rr
        })
        last_exit=xi
        used_events.add(event_time)
    return pd.DataFrame(trades),skipped

def summary(tr,spread,rr,skipped):
    if tr.empty:
        return {"spread":spread,"target_R":rr,"trades":0,"win_rate_pct":0,"net_R":0,"profit_factor":None,"expectancy_R":0,"max_drawdown_R":0,"skipped_stop_distance":skipped}
    r=tr.result_R.astype(float)
    win,loss=r[r>0],r[r<0]
    pf=float(win.sum()/abs(loss.sum())) if loss.sum()<0 else None
    streak,best=0,0
    for v in r:
        if v<0: streak+=1; best=max(best,streak)
        else: streak=0
    return {
        "spread":spread,"target_R":rr,"trades":int(len(tr)),
        "win_rate_pct":round(float((r>0).mean()*100),2),"net_R":round(float(r.sum()),3),
        "profit_factor":round(pf,3) if pf is not None else None,
        "expectancy_R":round(float(r.mean()),4),
        "average_win_R":round(float(win.mean()),3) if len(win) else None,
        "average_loss_R":round(float(loss.mean()),3) if len(loss) else None,
        "max_drawdown_R":round(max_dd(r.tolist()),3),"max_consecutive_losses":best,
        "net_USD_0.03lot_assuming_100oz":round(float(tr["result_USD_0.03lot_assuming_100oz"].sum()),2),
        "average_holding_minutes":round(float(tr.holding_minutes.mean()),1),
        "take_profit_count":int((tr.exit_reason=="take_profit").sum()),
        "stop_loss_count":int((tr.exit_reason=="stop_loss").sum()),
        "session_close_count":int((tr.exit_reason=="session_close").sum()),
        "end_of_data_count":int((tr.exit_reason=="end_of_data").sum()),
        "skipped_stop_distance":int(skipped),
        "first_trade":tr.iloc[0].entry_time_budapest,"last_trade":tr.iloc[-1].entry_time_budapest
    }

def main():
    m1=load_m1(DATA)
    m5,m15,h1,h4,sig=make_signals(m1)
    tr,sk=backtest(m1,sig,BASE_SPREAD,BASE_RR)
    base=summary(tr,BASE_SPREAD,BASE_RR,sk)
    tr.to_csv(OUT/"trades.csv",index=False)
    if not tr.empty:
        eq=tr[["entry_time_budapest","exit_time_utc","result_R","result_USD_0.03lot_assuming_100oz","exit_reason"]].copy()
        eq["equity_R"]=eq.result_R.cumsum()
        eq["equity_USD_illustrative"]=eq["result_USD_0.03lot_assuming_100oz"].cumsum()
        eq.to_csv(OUT/"equity_curve.csv",index=False)
        tr["month"]=pd.to_datetime(tr.entry_time_utc,utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m")
        tr.groupby("month").agg(trades=("result_R","size"),net_R=("result_R","sum"),win_rate_pct=("result_R",lambda x:(x>0).mean()*100),illustrative_net_USD=("result_USD_0.03lot_assuming_100oz","sum")).reset_index().to_csv(OUT/"monthly.csv",index=False)
    else:
        pd.DataFrame(columns=["entry_time_budapest","equity_R"]).to_csv(OUT/"equity_curve.csv",index=False)
        pd.DataFrame(columns=["month","trades","net_R"]).to_csv(OUT/"monthly.csv",index=False)

    sens=[]
    for spr in [0.20,0.30,0.50,0.75]:
        x,k=backtest(m1,sig,spr,BASE_RR)
        sens.append(summary(x,spr,BASE_RR,k))
    pd.DataFrame(sens).to_csv(OUT/"spread_sensitivity.csv",index=False)
    quality={
        "data_file":DATA.name,"rows_m1":int(len(m1)),
        "first_m1_utc":m1.index[0].isoformat(),"last_m1_utc":m1.index[-1].isoformat(),
        "m5_bars":int(len(m5)),"m15_bars":int(len(m15)),"h1_bars":int(len(h1)),"h4_bars":int(len(h4)),
        "long_signal_bars":int(sig.long_signal.sum()),"short_signal_bars":int(sig.short_signal.sum()),
        "strategy":{
            "trend":"H4 and H1: close above EMA20 and EMA20 above EMA50 for long; inverse for short",
            "pullback":"M15 low/high touches EMA20 and closes back in trend direction",
            "trigger":"M5 EMA6/EMA10 alignment, RSI(6) beyond 50, close breaks prior 3-bar high/low",
            "entry":"next M1 bar open","stop":"extreme of last 3 M15 bars +/- 0.20",
            "target":"2R","session":"08:00-19:55 Europe/Budapest; close by 20:00",
            "position_rule":"one position at a time; one trade per pullback",
            "stop_filter_price_units":[MIN_STOP,MAX_STOP]
        },
        "execution_assumptions":{
            "source":"BID candles only","base_spread_price_units":BASE_SPREAD,
            "sensitivity_spreads":[0.20,0.30,0.50,0.75],"slippage":"not modeled",
            "commission":"not modeled","same_M1_bar_SL_and_TP":"SL first, conservative",
            "lot_size":LOT_SIZE,"assumed_oz_per_lot":CONTRACT_OZ_PER_LOT,
            "illustrative_oz":LOT_SIZE*CONTRACT_OZ_PER_LOT,
            "warning":"USD P/L illustrative only; confirm broker contract size."
        }
    }
    report={"data_quality":quality,"base_result":base,"spread_sensitivity":sens}
    (OUT/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    lines=[
        "XAUUSD 2025 BACKTEST","",
        "BID M1 dataset; H4/H1 trend alignment; M15 EMA20 pullback; M5 EMA6/10 + RSI6 + 3-bar breakout.",
        "Entry: next M1 open. SL: 3-bar M15 swing +/- 0.20. TP: 2R.",
        "Session: 08:00-19:55 Europe/Budapest. One position at a time.",
        "",
        "BASE RESULT",json.dumps(base,indent=2),"",
        "SPREAD SENSITIVITY: fixed spread in gold price units",
        "| Spread | Trades | Win rate | Net R | PF | Expectancy R | Illustrative USD |",
        "|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for s in sens:
        lines.append("| {:.2f} | {} | {:.2f}% | {:.3f} | {} | {:.4f} | {:.2f} |".format(
            s["spread"],s["trades"],s["win_rate_pct"],s["net_R"],
            s["profit_factor"] if s["profit_factor"] is not None else "n/a",
            s["expectancy_R"],s.get("net_USD_0.03lot_assuming_100oz",0)))
    lines += [
        "","LIMITATIONS",
        "The source contains BID bars only; ASK is approximated with a fixed spread.",
        "Commissions and slippage are not modeled; variable spreads may materially change results.",
        "If SL and TP are both touched within one M1 bar, SL is assumed first.",
        "USD figures assume 100 oz/lot and 0.03 lot (3 oz); verify the exact broker contract.",
        "All indicator periods and stop rules are explicit test definitions, not an assurance of future performance."
    ]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
