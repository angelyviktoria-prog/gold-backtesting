import json
from pathlib import Path
import pandas as pd
import backtest_ema_stoch_macd as bt

OUT = Path("results_ema_stoch_macd")
m1 = bt.load_data()
m5 = bt.calc(bt.resample(m1, "5min", 4))
m15 = bt.calc(bt.resample(m1, "15min", 12))
h1 = bt.calc(bt.resample(m1, "1h", 50))
h4 = bt.calc(bt.resample(m1, "4h", 200))
trades = pd.read_csv(OUT / "trades.csv")
trades = trades[trades["exit_reason"] == "DYNAMIC_1PCT_EQUITY_STOP"].copy()

def at_or_before(frame, ts):
    x = frame.loc[frame.index <= ts]
    return None if x.empty else x.iloc[-1]

def first_true(frame, col, start, end):
    x = frame.loc[(frame.index > start) & (frame.index <= end) & frame[col].fillna(False)]
    return None if x.empty else x.index[0]

def first_false(frame, col, start, end):
    x = frame.loc[(frame.index > start) & (frame.index <= end) & (~frame[col].fillna(False))]
    return None if x.empty else x.index[0]

rows = []
for _, t in trades.iterrows():
    en = pd.Timestamp(t["entry_time_utc"])
    ex = pd.Timestamp(t["exit_time_utc"])
    a15, a5, a1, a4 = (at_or_before(x, en) for x in (m15, m5, h1, h4))
    z15, z5, z1, z4 = (at_or_before(x, ex) for x in (m15, m5, h1, h4))
    if any(x is None for x in (a15, a5, a1, a4, z15, z5, z1, z4)):
        continue
    entry_initial = t["entry_type"] == "M15_INITIAL"
    en_h1 = bool(a1["stoch_up"] and a1["macd_up"])
    en_h4 = bool(a4["stoch_up"] and a4["macd_up"])
    htf_at_exit = bool(z1["stoch_up"] and z1["macd_up"] and z4["stoch_up"] and z4["macd_up"])
    m15_signal_at_entry = bool(a15["up"] and a15["stoch_up"] and a15["macd_up"])
    m5_reentry_signal_at_entry = bool(a5["up"])
    first_m5_down = first_true(m5, "down", en, ex)
    first_m15_down = first_true(m15, "down", en, ex)
    first_m15_stoch_off = first_false(m15, "stoch_up", en, ex)
    first_m15_macd_off = first_false(m15, "macd_up", en, ex)
    # First completed higher-timeframe candle where either slope condition stops rising.
    h1_off = None
    h4_off = None
    for frame, start in ((h1, en), (h4, en)):
        x = frame.loc[(frame.index > en) & (frame.index <= ex)]
        if not x.empty:
            bad = x.loc[~(x["stoch_up"].fillna(False) & x["macd_up"].fillna(False))]
            if not bad.empty:
                if frame is h1: h1_off = bad.index[0]
                else: h4_off = bad.index[0]
    next15 = m15.index[m15.index > en]
    next1 = h1.index[h1.index > en]
    next4 = h4.index[h4.index > en]
    def mins(idx): return None if len(idx)==0 else round((idx[0]-en).total_seconds()/60, 1)
    rows.append({
        "entry_time_utc": en.isoformat(), "exit_time_utc": ex.isoformat(),
        "entry_type": t["entry_type"], "holding_min": int(t["holding_minutes"]),
        "risk_usd": round(float(t["risk_budget_1pct_USD"]),2),
        "H1_stoch_up_at_entry": bool(a1["stoch_up"]), "H1_MACD_up_at_entry": bool(a1["macd_up"]),
        "H4_stoch_up_at_entry": bool(a4["stoch_up"]), "H4_MACD_up_at_entry": bool(a4["macd_up"]),
        "M15_stoch_up_at_entry": bool(a15["stoch_up"]), "M15_MACD_up_at_entry": bool(a15["macd_up"]),
        "M15_EMA9_crossed_up_at_entry": bool(a15["up"]),
        "M5_EMA9_crossed_up_at_entry": bool(a5["up"]),
        "all_HTF_conditions_at_entry": bool(en_h1 and en_h4),
        "complete_M15_initial_setup_at_entry": m15_signal_at_entry,
        "all_HTF_conditions_at_exit": htf_at_exit,
        "M15_stoch_up_at_exit": bool(z15["stoch_up"]), "M15_MACD_up_at_exit": bool(z15["macd_up"]),
        "M15_EMA9_above_EMA21_at_exit": bool(z15["ema9"] > z15["ema21"]),
        "M5_EMA9_below_EMA21_at_exit": bool(z5["ema9"] < z5["ema21"]),
        "M5_bear_cross_before_stop": first_m5_down.isoformat() if first_m5_down is not None else "",
        "M15_bear_cross_before_stop": first_m15_down.isoformat() if first_m15_down is not None else "",
        "M15_stoch_stopped_rising_before_stop": first_m15_stoch_off.isoformat() if first_m15_stoch_off is not None else "",
        "M15_MACD_stopped_rising_before_stop": first_m15_macd_off.isoformat() if first_m15_macd_off is not None else "",
        "H1_filter_turned_off_before_stop": h1_off.isoformat() if h1_off is not None else "",
        "H4_filter_turned_off_before_stop": h4_off.isoformat() if h4_off is not None else "",
        "minutes_until_next_M15_close": mins(next15),
        "minutes_until_next_H1_close": mins(next1),
        "minutes_until_next_H4_close": mins(next4),
    })

df = pd.DataFrame(rows)
df.to_csv(OUT / "stop_indicator_diagnostics.csv", index=False)
summary = {
    "stop_trades": int(len(df)),
    "initial_entries": int((df["entry_type"]=="M15_INITIAL").sum()),
    "reentries": int((df["entry_type"]=="M5_REENTRY").sum()),
    "all_four_H1_H4_filters_rising_at_entry": int(df["all_HTF_conditions_at_entry"].sum()),
    "initial_entries_with_full_M15_setup": int(df.loc[df.entry_type=="M15_INITIAL","complete_M15_initial_setup_at_entry"].sum()),
    "reentries_with_M5_cross_up": int(df.loc[df.entry_type=="M5_REENTRY","M5_EMA9_crossed_up_at_entry"].sum()),
    "HTF_filter_no_longer_fully_rising_at_last_closed_bar_before_stop": int((~df["all_HTF_conditions_at_exit"]).sum()),
    "M15_stoch_no_longer_rising_at_last_closed_bar_before_stop": int((~df["M15_stoch_up_at_exit"]).sum()),
    "M15_MACD_no_longer_rising_at_last_closed_bar_before_stop": int((~df["M15_MACD_up_at_exit"]).sum()),
    "M15_EMA9_below_EMA21_at_last_closed_bar_before_stop": int((~df["M15_EMA9_above_EMA21_at_exit"]).sum()),
    "M5_EMA9_below_EMA21_at_last_closed_bar_before_stop": int(df["M5_EMA9_below_EMA21_at_exit"].sum()),
    "M5_bearish_cross_before_stop": int((df["M5_bear_cross_before_stop"]!="").sum()),
    "M15_bearish_cross_before_stop": int((df["M15_bear_cross_before_stop"]!="").sum()),
    "H1_filter_turned_off_before_stop": int((df["H1_filter_turned_off_before_stop"]!="").sum()),
    "H4_filter_turned_off_before_stop": int((df["H4_filter_turned_off_before_stop"]!="").sum()),
}
(OUT / "stop_indicator_diagnostics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
