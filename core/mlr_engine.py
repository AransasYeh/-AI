"""
Sensor CSV cleaner, live OLS Multiple Linear Regression (MLR) trainer,
sensor ablation auditor, episode backtester, and two-stage blind-zone / timing forecast engine.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from .constants import DEFAULT_SLURRY_LAB, get_stage_by_dat
from .optimizer import calculate_water_volume, evaluate_safety_alerts, solve_irrigation_mix


TRANSPLANT_DATE = pd.Timestamp("2026-09-10 00:00:00")

# Calibrated field defaults (automatically re-estimated if new fields appear)
DEFAULT_FIELD_META = {
    "FD-1081": {"flat_floor_mm": 50.0, "ec_base": 0.200, "soil_zero_mm": 100.0},
    "FD-1082": {"flat_floor_mm": 20.0, "ec_base": 0.155, "soil_zero_mm": 100.0},
}


def _self_heal_swapped_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Self-heal Excel paste column-swap anomalies observed in consultant exports (e.g., FD-1081 from 11/1 onward):
      1. water_depth <-> soil_ph swapped (water_depth in 4-14 while soil_ph >= 20 or 0)
      2. inner_temperature / rssi / solar_voltage rotated (solar_voltage < -20 while rssi >= 0)
    Returns (healed_df, healed_row_count).
    """
    healed = df.copy()
    healed_count = 0

    if {"water_depth", "soil_ph"}.issubset(healed.columns):
        wd = healed["water_depth"]
        ph = healed["soil_ph"]
        swap_mask = ((wd < 15.0) & (ph >= 20.0)) | ((wd >= 4.0) & (wd <= 12.0) & (ph == 0.0))
        if swap_mask.any():
            healed.loc[swap_mask, "water_depth"] = ph.loc[swap_mask]
            healed.loc[swap_mask, "soil_ph"] = wd.loc[swap_mask]
            healed_count = int(swap_mask.sum())

    if {"solar_voltage", "inner_temperature", "rssi"}.issubset(healed.columns):
        sv = healed["solar_voltage"]
        it = healed["inner_temperature"]
        rs = healed["rssi"]
        rot_mask = (sv < -20.0) & (rs >= 0.0)
        if rot_mask.any():
            healed.loc[rot_mask, "solar_voltage"] = it.loc[rot_mask]
            healed.loc[rot_mask, "inner_temperature"] = rs.loc[rot_mask]
            healed.loc[rot_mask, "rssi"] = sv.loc[rot_mask]
            healed_count = max(healed_count, int(rot_mask.sum()))

    return healed, healed_count


def load_and_clean_sensor_data(
    bundled_paths: List[Path],
    uploaded_dfs: Optional[List[pd.DataFrame]] = None,
) -> pd.DataFrame:
    """
    Load bundled FD-1081/FD-1082 CSVs (9/24-12/21) plus any newly uploaded CSVs,
    strip trailing blank columns, self-heal swapped columns, deduplicate by (name, log_time),
    compute rolling 10-day EC baseline (adapts to backfill/sensor adjustment),
    and tag quality flags including mole-burrow anomalies and dynamic blind-zone flatlines.
    """
    frames: List[pd.DataFrame] = []
    for p in bundled_paths:
        if p.exists():
            d = pd.read_csv(p)
            d = d.loc[:, ~d.columns.astype(str).str.startswith("Unnamed")]
            frames.append(d)
    if uploaded_dfs:
        for df_u in uploaded_dfs:
            d = df_u.copy()
            d = d.loc[:, ~d.columns.astype(str).str.startswith("Unnamed")]
            frames.append(d)

    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)

    # Normalize column names if Chinese note column exists
    if "狀況備註" in raw.columns and "note" not in raw.columns:
        raw["note"] = raw["狀況備註"]
    elif "狀況備註" in raw.columns and "note" in raw.columns:
        raw["note"] = raw["note"].fillna(raw["狀況備註"])
    if "note" not in raw.columns:
        raw["note"] = ""
    raw["note"] = raw["note"].fillna("").astype(str).str.strip()

    raw["log_time"] = pd.to_datetime(raw["log_time"], errors="coerce")
    raw = raw.dropna(subset=["log_time", "name"]).copy()
    raw["name"] = raw["name"].astype(str).str.strip()

    num_cols = [
        "soil_temperature",
        "soil_moisture",
        "soil_conductivity",
        "soil_ph",
        "water_depth",
        "voltage",
        "solar_voltage",
        "inner_temperature",
        "rssi",
    ]
    for col in num_cols:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        else:
            raw[col] = np.nan

    # Self-heal column swaps BEFORE dropping NaNs or deduplicating
    raw, healed_count = _self_heal_swapped_columns(raw)
    raw = raw.dropna(subset=["water_depth"]).copy()

    # Deduplicate (keep row with note if duplicate timestamp exists)
    raw["_has_note"] = (raw["note"] != "").astype(int)
    raw = raw.sort_values(["name", "log_time", "_has_note"]).drop_duplicates(
        subset=["name", "log_time"], keep="last"
    )
    raw = raw.drop(columns=["_has_note"]).sort_values(["name", "log_time"]).reset_index(drop=True)

    raw["dat"] = (raw["log_time"] - TRANSPLANT_DATE).dt.total_seconds() / 86400.0
    raw["is_fd1082"] = (raw["name"] == "FD-1082").astype(float)

    # Tag quality per field
    cleaned_parts = []
    for field_name, grp in raw.groupby("name", sort=True):
        g = grp.sort_values("log_time").copy().reset_index(drop=True)
        meta = DEFAULT_FIELD_META.get(field_name, None)
        if meta is not None:
            flat_floor = meta["flat_floor_mm"]
        else:
            pos_wd = g.loc[g["water_depth"] > 0, "water_depth"]
            flat_floor = float(pos_wd.min()) if len(pos_wd) else 20.0

        # Rolling 10-day (240h) 10th-percentile EC baseline: self-adapts to 10/08 sensor adjust & 11/23 soil backfill!
        ec_valid = g["soil_conductivity"].where(g["soil_conductivity"] > 0.05)
        ec_roll_base = ec_valid.rolling(window=240, min_periods=1).quantile(0.10).bfill().fillna(0.16)

        g["flat_floor_mm"] = flat_floor
        g["ec_base"] = ec_roll_base
        g["ec_excess"] = (g["soil_conductivity"] - ec_roll_base).clip(lower=0.0)
        g["rel_water_cm"] = (g["water_depth"] - 100.0) / 10.0

        # Detect dynamic low-water flatlines (water_depth <= 75 mm constant for >= 6 consecutive hrs)
        # Catches shifted bottom floors after 11/23 soil backfill (FD-1081: 50->70mm, FD-1082: 20->30mm)
        n_rows = len(g)
        stuck_low = np.zeros(n_rows, dtype=bool)
        stuck_high = np.zeros(n_rows, dtype=bool)
        wd_vals = g["water_depth"].to_numpy(dtype=float)

        run_start = 0
        for idx in range(1, n_rows + 1):
            same = (idx < n_rows) and (wd_vals[idx] == wd_vals[run_start]) and (wd_vals[idx] <= 75.0)
            if not same:
                if (idx - run_start) >= 6 and wd_vals[run_start] <= 75.0:
                    stuck_low[run_start:idx] = True
                run_start = idx

        # Detect upper auto-fill hold plateaus (water_depth >= 190 mm constant for >= 12 consecutive hrs)
        run_start = 0
        for idx in range(1, n_rows + 1):
            same = (idx < n_rows) and (wd_vals[idx] == wd_vals[run_start]) and (wd_vals[idx] >= 190.0)
            if not same:
                if (idx - run_start) >= 12 and wd_vals[run_start] >= 190.0:
                    stuck_high[run_start:idx] = True
                run_start = idx

        # Detect first mole-burrow discovery timestamp to apply 48h pre-discovery leak buffer
        mole_rows = g.loc[g["note"].str.contains("鼴鼠", na=False), "log_time"]
        mole_first_ts = mole_rows.iloc[0] if len(mole_rows) else None

        dt_hr = g["log_time"].diff().dt.total_seconds() / 3600.0
        wd_diff = g["water_depth"].diff()
        sm_diff = g["soil_moisture"].diff().abs()
        ec_diff = g["soil_conductivity"].diff().abs()
        ph_diff = g["soil_ph"].diff().abs()

        reasons = []
        for idx in range(n_rows):
            r_list = []
            ts = g.at[idx, "log_time"]
            wd = wd_vals[idx]
            note = g.at[idx, "note"]

            if ts < pd.Timestamp("2026-09-24 14:00:00"):
                r_list.append("init_deploy")
            if (
                (pd.Timestamp("2026-10-23 12:00:00") <= ts <= pd.Timestamp("2026-10-24 23:00:00"))
                or ("颱風" in note)
                or ("累積降雨" in note)
                or (wd >= 300.0)
            ):
                r_list.append("typhoon")
            if (
                (field_name == "FD-1082" and pd.Timestamp("2026-10-08 08:00:00") <= ts <= pd.Timestamp("2026-10-08 18:00:00"))
                or (idx > 0 and sm_diff.iat[idx] >= 3.0 and ec_diff.iat[idx] >= 0.02 and ph_diff.iat[idx] >= 0.15)
            ):
                r_list.append("sensor_adjust")
            if ("鼴鼠" in note) or ("補土填洞" in note):
                r_list.append("mole_burrow")
            elif mole_first_ts is not None and (mole_first_ts - pd.Timedelta(hours=48)) <= ts <= mole_first_ts:
                r_list.append("mole_buffer_48h")
            if wd <= flat_floor or stuck_low[idx]:
                r_list.append("blind_flatline")
            if stuck_high[idx]:
                r_list.append("upper_hold")
            if idx > 0 and pd.notna(dt_hr.iat[idx]) and abs(dt_hr.iat[idx] - 1.0) < 0.1 and wd_diff.iat[idx] >= 15.0:
                r_list.append("refill_jump")

            reasons.append(";".join(r_list))

        g["exclude_reason"] = reasons
        g["is_clean"] = g["exclude_reason"] == ""
        cleaned_parts.append(g)

    result = pd.concat(cleaned_parts, ignore_index=True)
    result.attrs["healed_swap_rows"] = healed_count
    return result


def extract_recession_windows(
    df: pd.DataFrame,
    win_hours: int = 24,
    step_hours: int = 6,
    awd_start: str = "2026-10-08 18:00:00",
    crack_start: str = "2026-10-25 00:00:00",
) -> pd.DataFrame:
    """Extract clean continuous drawdown windows (cm/day) free of refills, typhoon, adjustments, and flatlines."""
    rows: List[Dict[str, Any]] = []
    t_awd = pd.Timestamp(awd_start)
    t_crack = pd.Timestamp(crack_start)

    for field_name, grp in df.groupby("name", sort=True):
        g = grp.sort_values("log_time").reset_index(drop=True)
        n = len(g)
        for i in range(0, n - win_hours, step_hours):
            s = g.iloc[i]
            e = g.iloc[i + win_hours]
            actual_hrs = (e["log_time"] - s["log_time"]).total_seconds() / 3600.0
            if abs(actual_hrs - win_hours) > 0.05:
                continue

            sl = g.iloc[i : i + win_hours + 1]
            if not sl["is_clean"].all():
                continue
            if sl["water_depth"].diff().iloc[1:].max() >= 10.0:
                continue
            drop_mm = float(s["water_depth"] - e["water_depth"])
            # B4 physical rule: exclude zero-drop 24h flatlines (unlogged rain / auto micro-refill / 1 cm staff-gauge stall)
            if drop_mm <= 0.0:
                continue

            rate_cm_day = (drop_mm / 10.0) * (24.0 / win_hours)
            dec_day = float(e["soil_conductivity"] - s["soil_conductivity"]) * (24.0 / win_hours)
            is_awd = 1.0 if s["log_time"] >= t_awd else 0.0
            is_crack = 1.0 if s["log_time"] >= t_crack else 0.0
            frac_sub120 = float((sl["water_depth"] <= 120.0).mean())

            rows.append({
                "Field": field_name,
                "IsFD1082": float(s["is_fd1082"]),
                "StartTime": s["log_time"],
                "EndTime": e["log_time"],
                "StartH_cm": float(s["water_depth"]) / 10.0,
                "EndH_cm": float(e["water_depth"]) / 10.0,
                "Rate_cmDay": rate_cm_day,
                "SoilTemp": float(sl["soil_temperature"].mean()),
                "InnerTemp": float(sl["inner_temperature"].mean()),
                "SoilMoist": float(sl["soil_moisture"].mean()),
                "EC": float(sl["soil_conductivity"].mean()),
                "EC_Excess": float(sl["ec_excess"].mean()),
                "StartEC_Ex": float(s["ec_excess"]),
                "dEC_day": dec_day,
                "PH": float(sl["soil_ph"].mean()),
                "SolarV": float(sl["solar_voltage"].mean()),
                "DAT": float((s["dat"] + e["dat"]) / 2.0),
                "IsAWD": is_awd,
                "IsPostCrack": is_crack,
                "FracSub120": frac_sub120,
                "Crack_x_Sub120": frac_sub120 * is_crack,
            })

    return pd.DataFrame(rows)


def fit_ols(
    df_win: pd.DataFrame,
    features: List[str],
    target: str = "Rate_cmDay",
    compute_vif: bool = True,
) -> Dict[str, Any]:
    """Exact Ordinary Least Squares (OLS) with standard errors, t/p-values, F-stat, StdBeta, and VIF."""
    sub_idx = df_win[features + [target]].dropna().index
    sub = df_win.loc[sub_idx, features + [target]]
    n = len(sub)
    p = len(features)
    if n <= p + 2:
        raise ValueError(f"樣本數不足（N={n}, p={p}），無法執行多元線性回歸。")

    X_raw = sub[features].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), X_raw])

    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)

    yhat = X @ beta
    resid = y - yhat
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    df_resid = n - (p + 1)
    mse = sse / df_resid
    rmse = float(np.sqrt(sse / n))
    mae = float(np.mean(np.abs(resid)))
    r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1.0) / df_resid
    f_stat = ((sst - sse) / p) / mse if mse > 1e-12 else 0.0
    f_pval = float(stats.f.sf(f_stat, p, df_resid))

    se = np.sqrt(np.maximum(0.0, np.diag(XtX_inv) * mse))
    t_stats = np.where(se > 1e-12, beta / se, 0.0)
    p_vals = 2.0 * stats.t.sf(np.abs(t_stats), df_resid)

    sd_y = float(np.std(y, ddof=1))
    std_betas = []
    vifs = []
    for j in range(p):
        sd_x = float(np.std(X_raw[:, j], ddof=1))
        std_betas.append(float(beta[j + 1] * sd_x / sd_y) if sd_y > 1e-12 else 0.0)
        if compute_vif and p > 1:
            other_idx = [m for m in range(p) if m != j]
            X_o = np.column_stack([np.ones(n), X_raw[:, other_idx]])
            b_o = np.linalg.pinv(X_o.T @ X_o) @ (X_o.T @ X_raw[:, j])
            pred_o = X_o @ b_o
            sse_o = float(np.sum((X_raw[:, j] - pred_o) ** 2))
            sst_o = float(np.sum((X_raw[:, j] - X_raw[:, j].mean()) ** 2))
            r2_o = 1.0 - sse_o / sst_o if sst_o > 1e-12 else 0.0
            vifs.append(1.0 / max(1e-6, 1.0 - r2_o))
        else:
            vifs.append(1.0)

    coef_rows = [
        {
            "變數": "(截距 Intercept)",
            "迴歸係數 β": round(float(beta[0]), 4),
            "標準誤 SE": round(float(se[0]), 4),
            "t 統計量": round(float(t_stats[0]), 2),
            "p 值": float(p_vals[0]),
            "標準化 β*": None,
            "VIF": None,
        }
    ]
    for j, f in enumerate(features):
        coef_rows.append({
            "變數": f,
            "迴歸係數 β": round(float(beta[j + 1]), 4),
            "標準誤 SE": round(float(se[j + 1]), 4),
            "t 統計量": round(float(t_stats[j + 1]), 2),
            "p 值": float(p_vals[j + 1]),
            "標準化 β*": round(std_betas[j], 3),
            "VIF": round(vifs[j], 2),
        })

    eval_df = pd.DataFrame({
        "y_true": y,
        "yhat": yhat,
        "residual": resid,
    })
    for meta_col in ["Field", "StartTime", "IsPostCrack", "Crack_x_Sub120", "FracSub120", "StartH_cm", "EC_Excess", "DAT"]:
        if meta_col in df_win.columns:
            eval_df[meta_col] = df_win.loc[sub_idx, meta_col].values

    return {
        "n": n,
        "p": p,
        "features": features,
        "coefs": beta,
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "f_stat": round(f_stat, 2),
        "f_pval": f_pval,
        "max_vif": round(float(max(vifs)) if vifs else 1.0, 2),
        "coef_table": pd.DataFrame(coef_rows),
        "yhat": yhat,
        "y_true": y,
        "eval_df": eval_df,
    }


def run_ablation_study(awd_win: pd.DataFrame) -> pd.DataFrame:
    """Stepwise sensor removal ablation across full-season 9/24-12/21 AWD data proving WaterDepth + EC is Pareto-optimal."""
    specs = [
        ("1. 全感測器（水位+4合1+太陽能等）", ["StartH_cm", "SoilTemp", "SoilMoist", "EC_Excess", "dEC_day", "PH", "SolarV", "DAT", "IsFD1082", "FracSub120", "Crack_x_Sub120"]),
        ("2. 刪減：土壤濕度 (SoilMoist)", ["StartH_cm", "SoilTemp", "EC_Excess", "dEC_day", "PH", "SolarV", "DAT", "IsFD1082", "FracSub120", "Crack_x_Sub120"]),
        ("3. 刪減：濕度 + 連網 pH", ["StartH_cm", "SoilTemp", "EC_Excess", "dEC_day", "SolarV", "DAT", "IsFD1082", "FracSub120", "Crack_x_Sub120"]),
        ("4. 刪減：濕度 + pH + 土溫", ["StartH_cm", "EC_Excess", "dEC_day", "SolarV", "DAT", "IsFD1082", "FracSub120", "Crack_x_Sub120"]),
        ("5. 精簡核心（水位 + EC + 兩階段孔隙交互）", ["StartH_cm", "EC_Excess", "dEC_day", "IsFD1082", "FracSub120", "Crack_x_Sub120"]),
        ("6. 若連 EC 也刪（僅留水位計）", ["StartH_cm", "IsFD1082", "FracSub120", "Crack_x_Sub120"]),
    ]
    rows = []
    for label, feats in specs:
        res = fit_ols(awd_win, feats)
        rows.append({
            "模型配置": label,
            "變數數": len(feats),
            "R²": res["r2"],
            "Adj R²": res["adj_r2"],
            "RMSE (cm/日)": res["rmse"],
            "Max VIF": res["max_vif"],
        })
    return pd.DataFrame(rows)


def _stratified_blind_drop(
    start_rel_cm: float,
    water_loss_cm: float,
    sy_top: float = 0.12,
    sy_pan: float = 0.07,
    pan_depth_cm: float = -15.0,
    pan_loss_damping: float = 0.65,
) -> float:
    """
    Advance subsurface water table downward through stratified paddy soil layers:
      - Topsoil plow layer (0 to -15 cm): effective drainable porosity Sy_top
      - Compacted plow pan (< -15 cm): lower porosity Sy_pan, while percolation is further damped
    Returns estimated virtual water level (relative to soil surface, cm).
    """
    curr = start_rel_cm
    rem_loss = max(0.0, water_loss_cm)

    # First consume water in topsoil layer (above pan_depth_cm)
    if curr > pan_depth_cm and rem_loss > 0:
        avail_depth = curr - pan_depth_cm
        needed_loss = avail_depth * max(0.05, sy_top)
        if rem_loss <= needed_loss:
            return curr - rem_loss / max(0.05, sy_top)
        curr = pan_depth_cm
        rem_loss -= needed_loss

    # Below -15 cm (compacted plow pan): tighter pores (Sy_pan) but damped drainage flux
    if rem_loss > 0:
        effective_pan_loss = rem_loss * pan_loss_damping
        curr -= effective_pan_loss / max(0.04, sy_pan)
    return curr


def detect_blind_zone_events(
    df: pd.DataFrame,
    sy_top: float = 0.12,
    sy_pan: float = 0.07,
    etc_cm_day: float = 0.45,
) -> pd.DataFrame:
    """
    Detect prolonged flatline blind-zone events (>= 4 hrs) and reconstruct virtual subsurface depth
    using stratified topsoil (0 to -15 cm) + plow-pan (< -15 cm) porosity with uncertainty range.
    """
    events = []
    for field_name, grp in df.groupby("name", sort=True):
        g = grp[grp["log_time"] >= pd.Timestamp("2026-10-01")].sort_values("log_time").reset_index(drop=True)
        floor_mm = float(g["flat_floor_mm"].iloc[0]) if len(g) else 20.0
        in_flat = False
        s_idx = 0
        for i in range(len(g)):
            is_flat = g.at[i, "water_depth"] <= floor_mm
            if is_flat and not in_flat:
                in_flat = True
                s_idx = i
            elif (not is_flat or i == len(g) - 1) and in_flat:
                e_idx = i - 1 if not is_flat else i
                dur_hrs = (g.at[e_idx, "log_time"] - g.at[s_idx, "log_time"]).total_seconds() / 3600.0 + 1.0
                if dur_hrs >= 4:
                    pre_i = max(0, s_idx - 24)
                    pre_dt = (g.at[s_idx, "log_time"] - g.at[pre_i, "log_time"]).total_seconds() / 86400.0
                    pre_drop_cm = max(1.0, (g.at[pre_i, "water_depth"] - g.at[s_idx, "water_depth"]) / 10.0)
                    pre_rate = pre_drop_cm / pre_dt if pre_dt > 0.2 else 4.5

                    # Net subsurface water volume loss (ETc + damped subsurface percolation, cm water/day)
                    sub_loss_mid = etc_cm_day + 0.10 * pre_rate
                    sub_loss_low = etc_cm_day + 0.05 * pre_rate   # conservative (lower percolation)
                    sub_loss_high = etc_cm_day + 0.15 * pre_rate  # upper bound (cracked soil)

                    rel_floor_cm = (floor_mm - 100.0) / 10.0
                    days = dur_hrs / 24.0
                    v_mid = _stratified_blind_drop(rel_floor_cm, sub_loss_mid * days, sy_top, sy_pan)
                    v_cons = _stratified_blind_drop(rel_floor_cm, sub_loss_low * days, sy_top, sy_pan)
                    v_deep = _stratified_blind_drop(rel_floor_cm, sub_loss_high * days, sy_top, sy_pan)

                    ec_start = float(g.at[s_idx, "soil_conductivity"])
                    ec_end = float(g.at[e_idx, "soil_conductivity"])
                    events.append({
                        "田區": field_name,
                        "開始觸底": g.at[s_idx, "log_time"].strftime("%m/%d %H:%M"),
                        "復水前": g.at[e_idx, "log_time"].strftime("%m/%d %H:%M"),
                        "卡死時數 (hr)": int(round(dur_hrs)),
                        "感測器顯示 (cm)": round(rel_floor_cm, 1),
                        "期間 EC 變化": f"{ec_start:.3f} → {ec_end:.3f} (+{ec_end - ec_start:.3f})",
                        "分層推估水位 (cm)": round(v_mid, 1),
                        "推估不確定區間 (cm)": f"{v_deep:.1f} ~ {v_cons:.1f}",
                        "風險判讀": "🚨 高度可能跌破 -15cm 紅線" if v_mid <= -15.0 else "⚠️ 深曬警戒區",
                    })
                in_flat = False
    return pd.DataFrame(events)


def run_episode_backtest(df: pd.DataFrame, mlr_pred_model: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Full-season (Oct–Dec) 15-cycle backtest comparing Two-Regime MLR dynamic drawdown
    vs. Old GAS fixed 3.0 cm/day across both pilot fields (11/17–11/23 mole-burrow window excluded).
    """
    episodes = [
        ("FD-1082 C1 (10/09–10/12)", "FD-1082", "2026-10-09 00:00", "2026-10-12 15:00", 1.0, 0.0),
        ("FD-1081 C2 (10/15–10/21)", "FD-1081", "2026-10-15 00:00", "2026-10-21 09:00", 0.0, 0.0),
        ("FD-1082 C2 (10/13–10/21)", "FD-1082", "2026-10-13 00:00", "2026-10-21 09:00", 1.0, 0.0),
        ("FD-1081 C3 (10/25–10/27)", "FD-1081", "2026-10-25 00:00", "2026-10-27 15:00", 0.0, 1.0),
        ("FD-1082 C3 (10/25–10/27)", "FD-1082", "2026-10-25 00:00", "2026-10-27 06:00", 1.0, 1.0),
        ("FD-1081 C4 (10/28–10/29)", "FD-1081", "2026-10-28 11:00", "2026-10-29 16:00", 0.0, 1.0),
        ("FD-1082 C4 (10/28–10/29)", "FD-1082", "2026-10-28 11:00", "2026-10-29 16:00", 1.0, 1.0),
        ("FD-1082 C5 (10/31–11/05)", "FD-1082", "2026-10-31 00:00", "2026-11-05 22:00", 1.0, 1.0),
        ("FD-1081 C6 (11/07–11/11)", "FD-1081", "2026-11-07 02:00", "2026-11-11 22:00", 0.0, 1.0),
        ("FD-1082 C6 (11/07–11/11)", "FD-1082", "2026-11-07 02:00", "2026-11-11 18:00", 1.0, 1.0),
        ("FD-1081 C7 (11/24–11/29)", "FD-1081", "2026-11-24 01:00", "2026-11-29 22:00", 0.0, 1.0),
        ("FD-1082 C7 (11/24–11/30)", "FD-1082", "2026-11-24 00:00", "2026-11-30 22:00", 1.0, 1.0),
        ("FD-1081 C8 (12/01–12/06)", "FD-1081", "2026-12-01 04:00", "2026-12-06 22:00", 0.0, 1.0),
        ("FD-1082 C8 (12/02–12/06)", "FD-1082", "2026-12-02 00:00", "2026-12-06 23:00", 1.0, 1.0),
        ("FD-1082 C9 (12/10–12/12)", "FD-1082", "2026-12-10 00:00", "2026-12-12 22:00", 1.0, 1.0),
    ]
    c = mlr_pred_model["coefs"]
    use_two_regime = len(c) >= 6  # [Intercept, StartH_cm, EC_Excess, IsFD1082, FracSub120, Crack_x_Sub120]
    rows = []
    for lbl, fname, t0, t1, is_1082, crack in episodes:
        seg = df[(df["name"] == fname) & (df["log_time"] >= pd.Timestamp(t0)) & (df["log_time"] <= pd.Timestamp(t1))]
        if len(seg) < 2:
            continue
        h0 = float(seg["water_depth"].iloc[0]) / 10.0
        h1 = float(seg["water_depth"].iloc[-1]) / 10.0
        drop_cm = h0 - h1
        actual_days = (pd.Timestamp(t1) - pd.Timestamp(t0)).total_seconds() / 86400.0
        actual_rate = drop_cm / actual_days
        ec_ex = float(seg["ec_excess"].mean())

        if use_two_regime:
            # Analytical two-regime integration: Ponded (> 12 cm, FracSub120=0) -> Transition/Subsurface (<= 12 cm, FracSub120=1)
            h_mid_top = (h0 + max(12.0, h1)) / 2.0 if h0 > 12.0 else h0
            r_top = max(0.5, float(c[0] + c[1] * h_mid_top + c[2] * ec_ex + c[3] * is_1082))
            h_mid_sub = (min(12.0, h0) + h1) / 2.0 if h1 < 12.0 else 12.0
            r_sub = max(1.0, float(c[0] + c[1] * h_mid_sub + c[2] * ec_ex + c[3] * is_1082 + c[4] * 1.0 + c[5] * crack))
            drop_top = max(0.0, h0 - max(12.0, h1))
            drop_sub = max(0.0, min(12.0, h0) - h1)
            pred_mlr_days = (drop_top / r_top) + (drop_sub / r_sub)
        else:
            pred_rate = max(0.3, float(c[0] + c[1] * h0 + c[2] * ec_ex + c[3] * is_1082 + c[4] * crack))
            pred_mlr_days = drop_cm / pred_rate

        pred_gas_days = drop_cm / 3.0
        rows.append({
            "循環事件": lbl,
            "降幅 (cm)": round(drop_cm, 1),
            "實際耗時 (天)": round(actual_days, 2),
            "實測均速 (cm/日)": round(actual_rate, 2),
            "GAS 定速預測 (天)": round(pred_gas_days, 2),
            "GAS 誤差 (天)": round(abs(pred_gas_days - actual_days), 2),
            "MLR 預測 (天)": round(pred_mlr_days, 2),
            "MLR 誤差 (天)": round(abs(pred_mlr_days - actual_days), 2),
        })

    bt_df = pd.DataFrame(rows)
    gas_mae = float(bt_df["GAS 誤差 (天)"].mean()) if len(bt_df) else 0.0
    mlr_mae = float(bt_df["MLR 誤差 (天)"].mean()) if len(bt_df) else 0.0
    reduction = (1.0 - mlr_mae / gas_mae) * 100.0 if gas_mae > 0 else 0.0
    return bt_df, {
        "gas_mae_days": round(gas_mae, 2),
        "mlr_mae_days": round(mlr_mae, 2),
        "error_reduction_pct": round(reduction, 1),
        "cycles_count": len(bt_df),
    }


def predict_two_stage_irrigation_timing(
    now_time: datetime,
    curr_rel_cm: float,
    trigger_cm: float,
    mlr_coefs: np.ndarray,
    mlr_rmse: float,
    ec_excess: float,
    is_fd1082: float,
    is_post_crack: float,
    soil_cfg: Dict[str, Any],
    etc_mm_day: float,
    is_blind_zone: bool = False,
    blind_hours_elapsed: float = 0.0,
    rolling_bias_cm_day: float = 0.0,
) -> Dict[str, Any]:
    """
    Two-stage physical + MLR forecast of next irrigation time:
      Stage A (Ponded Surface > 0 cm): MLR dynamic surface drawdown rate scaled by selected soil texture
      Stage B (Subsurface <= 0 cm / Blind Zone): blends MLR cracked-pore surge with (ETc + damped percolation) / Sy_top
    Supports both 6-coef two-regime predictive model [Intercept, StartH, EC_Ex, IsFD1082, FracSub120, Crack_x_Sub120]
    and legacy 5-coef model.
    """
    gauge_h_cm = max(0.0, curr_rel_cm + 10.0)
    soil_scale = soil_cfg["paddy_perc_cm_day"] / 1.10

    if len(mlr_coefs) >= 6:
        # Ponded surface rate (> 0 cm): FracSub120 = 0
        raw_surf = float(
            mlr_coefs[0]
            + mlr_coefs[1] * max(12.0, gauge_h_cm)
            + mlr_coefs[2] * ec_excess
            + mlr_coefs[3] * is_fd1082
        )
        # Transition / shallow soil pore rate (<= 0 cm): FracSub120 = 1, Crack_x_Sub120 = is_post_crack
        raw_sub_mlr = float(
            mlr_coefs[0]
            + mlr_coefs[1] * min(11.0, max(5.0, gauge_h_cm))
            + mlr_coefs[2] * ec_excess
            + mlr_coefs[3] * is_fd1082
            + mlr_coefs[4] * 1.0
            + mlr_coefs[5] * is_post_crack
        )
    else:
        raw_surf = float(
            mlr_coefs[0]
            + mlr_coefs[1] * gauge_h_cm
            + mlr_coefs[2] * ec_excess
            + mlr_coefs[3] * is_fd1082
            + mlr_coefs[4] * is_post_crack
        )
        raw_sub_mlr = raw_surf

    surface_rate = max(0.5, raw_surf * (0.4 + 0.6 * soil_scale) + rolling_bias_cm_day)

    # Subsurface drawdown rate (cm/day of water table drop inside stratified soil pores)
    sy_top = max(0.06, float(soil_cfg["specific_yield"]))
    sy_pan = max(0.04, float(soil_cfg.get("plowpan_yield", sy_top * 0.58)))
    etc_cm_day = etc_mm_day / 10.0
    sub_water_loss = etc_cm_day + 0.10 * surface_rate
    phys_sub_rate = max(1.0, sub_water_loss / sy_top)

    # Blend physical porosity rate with empirical MLR subsurface pore surge (when 6-coef model is active)
    if len(mlr_coefs) >= 6:
        emp_sub_rate = max(1.2, raw_sub_mlr * (0.4 + 0.6 * soil_scale))
        subsurface_rate = max(1.0, 0.5 * phys_sub_rate + 0.5 * emp_sub_rate)
    else:
        subsurface_rate = phys_sub_rate

    # Reconstruct stratified virtual depth if sensor is flatlined in blind zone
    if is_blind_zone and blind_hours_elapsed > 0:
        virtual_cm = _stratified_blind_drop(
            curr_rel_cm, sub_water_loss * (blind_hours_elapsed / 24.0), sy_top=sy_top, sy_pan=sy_pan
        )
    else:
        virtual_cm = curr_rel_cm

    def days_to_reach(target_level_cm: float, surf_r: float, sub_r: float) -> float:
        if virtual_cm <= target_level_cm:
            return 0.0
        d = 0.0
        if virtual_cm > 0.0:
            surf_drop = virtual_cm - max(0.0, target_level_cm)
            d += surf_drop / max(0.2, surf_r)
        if target_level_cm < 0.0:
            sub_start = min(0.0, virtual_cm)
            sub_drop = sub_start - target_level_cm
            d += max(0.0, sub_drop) / max(0.5, sub_r)
        return d

    d_zero = days_to_reach(0.0, surface_rate, subsurface_rate)
    d_trigger = days_to_reach(trigger_cm, surface_rate, subsurface_rate)
    d_redline = days_to_reach(-15.0, surface_rate, subsurface_rate)

    fast_surf = surface_rate + mlr_rmse * 0.85
    slow_surf = max(0.4, surface_rate - mlr_rmse * 0.65)
    fast_sub = subsurface_rate + mlr_rmse
    slow_sub = max(0.9, subsurface_rate - mlr_rmse * 0.8)

    d_trigger_early = days_to_reach(trigger_cm, fast_surf, fast_sub)
    d_trigger_late = days_to_reach(trigger_cm, slow_surf, slow_sub)

    return {
        "surface_rate_cm_day": round(surface_rate, 2),
        "subsurface_rate_cm_day": round(subsurface_rate, 2),
        "virtual_cm": round(virtual_cm, 1),
        "days_to_zero": round(d_zero, 2),
        "time_to_zero": now_time + timedelta(days=d_zero),
        "days_to_trigger": round(d_trigger, 2),
        "time_to_trigger": now_time + timedelta(days=d_trigger),
        "days_to_trigger_early": round(d_trigger_early, 2),
        "days_to_trigger_late": round(d_trigger_late, 2),
        "days_to_redline": round(d_redline, 2),
        "time_to_redline": now_time + timedelta(days=d_redline),
    }


def generate_rolling_schedule(
    now_time: datetime,
    start_dat: int,
    curr_rel_cm: float,
    soil_ec: float,
    soil_ph: float,
    area_m2: float,
    topo_factor: float,
    soil_cfg: Dict[str, Any],
    mlr_pred_coefs: np.ndarray,
    mlr_rmse: float,
    ec_excess: float,
    is_fd1082: float,
    is_post_crack: float,
    slurry_tn_ppm: float = DEFAULT_SLURRY_LAB["tn_ppm"],
    slurry_k_ppm: float = DEFAULT_SLURRY_LAB["k_ppm"],
    slurry_tp_ppm: float = DEFAULT_SLURRY_LAB["tp_ppm"],
    slurry_ec: float = DEFAULT_SLURRY_LAB["ec_ms_cm"],
    water_ec: float = DEFAULT_SLURRY_LAB["groundwater_ec_ms_cm"],
    mix_ec_cap: float = 1.5,
    pump_water_m3_hr: float = 18.0,
    pump_slurry_m3_hr: float = 12.0,
    enforce_min_infil_hr: bool = False,
    min_infil_hr: float = 1.0,
    horizon_days: int = 21,
) -> Tuple[pd.DataFrame, str]:
    """
    Consultant Request #8: Rolling multi-cycle Irrigation & Biogas Slurry Schedule Generator (14–30 days).
    Projects upcoming cycles by stepping MLR two-regime drawdown + Tainan 11 phenology transitions + HiGHS LP,
    clearly framed as a dynamic baseline schedule that must be recalibrated with live sensor readings.
    """
    sim_time = now_time
    end_time = now_time + timedelta(days=horizon_days)
    sim_dat = float(start_dat)
    sim_level = float(curr_rel_cm)
    sim_ec = float(soil_ec)
    rows: List[Dict[str, Any]] = []

    for cycle_idx in range(1, 12):
        stage_now = get_stage_by_dat(int(round(sim_dat)))
        if stage_now["key"] == "harvest_drain":
            rows.append({
                "序號": f"循環 {cycle_idx}",
                "預估作業時間": sim_time.strftime("%Y/%m/%d"),
                "DAT (天)": int(round(sim_dat)),
                "對應生育期": stage_now["name"],
                "觸發 ➔ 目標 (cm)": "斷水落乾待收割",
                "建議介質": "全面斷水",
                "總水量 (m³)": 0.0,
                "沼液 (公噸)": 0.0,
                "清水 (公噸)": 0.0,
                "純氮 (kg)": 0.0,
                "備註": "收割前 10–14 天全面斷水落乾，無需排程進水。",
            })
            break

        fc = predict_two_stage_irrigation_timing(
            now_time=sim_time,
            curr_rel_cm=sim_level,
            trigger_cm=stage_now["trigger_cm"],
            mlr_coefs=mlr_pred_coefs,
            mlr_rmse=mlr_rmse,
            ec_excess=max(0.0, ec_excess),
            is_fd1082=is_fd1082,
            is_post_crack=is_post_crack if sim_dat >= 44 else 0.0,
            soil_cfg=soil_cfg,
            etc_mm_day=stage_now["etc_mm_day"],
        )
        wait_days = max(0.25, float(fc["days_to_trigger"])) if sim_level > stage_now["trigger_cm"] else 0.0
        event_time = sim_time + timedelta(days=wait_days)
        if event_time > end_time:
            break

        event_dat = int(round(sim_dat + wait_days))
        event_stage = get_stage_by_dat(event_dat)
        if event_stage["key"] == "harvest_drain":
            break

        start_lvl = min(sim_level, float(event_stage["trigger_cm"]))
        target_lvl = float(event_stage["target_cm"])
        vol_res = calculate_water_volume(
            area_m2=area_m2,
            curr_cm=start_lvl,
            target_cm=target_lvl,
            topo_factor=topo_factor,
            porosity=soil_cfg["specific_yield"],
            plowpan_porosity=soil_cfg.get("plowpan_yield", soil_cfg["specific_yield"] * 0.58),
        )
        _, locked, reasons = evaluate_safety_alerts(
            dat=event_dat,
            curr_cm=start_lvl,
            soil_ec=sim_ec,
            soil_ph=soil_ph,
            stage_cfg=event_stage,
        )
        mix = solve_irrigation_mix(
            total_vol_m3=vol_res["calibrated_vol_m3"],
            area_m2=area_m2,
            stage_cfg=event_stage,
            slurry_locked=locked,
            slurry_tn_ppm=slurry_tn_ppm,
            slurry_k_ppm=slurry_k_ppm,
            slurry_tp_ppm=slurry_tp_ppm,
            slurry_ec=slurry_ec,
            water_ec=water_ec,
            mix_ec_cap=mix_ec_cap,
            pump_water_m3_hr=pump_water_m3_hr,
            pump_slurry_m3_hr=pump_slurry_m3_hr,
            enforce_min_infil_hr=enforce_min_infil_hr,
            min_infil_hr=min_infil_hr,
        )
        note_str = (
            f"建議節流 ≤ {mix['safe_slurry_flow_m3_hr']:.2f} m³/hr 符 ≥{min_infil_hr:.1f}hr 入滲"
            if (enforce_min_infil_hr and not mix["infil_compliant"])
            else (reasons[0] if reasons else mix["binding_constraint"])
        )
        rows.append({
            "序號": f"循環 {cycle_idx}",
            "預估作業時間": event_time.strftime("%Y/%m/%d %H:%M"),
            "DAT (天)": event_dat,
            "對應生育期": event_stage["name"],
            "觸發 ➔ 目標 (cm)": f"{start_lvl:+.1f} ➔ {target_lvl:+.1f}",
            "建議介質": mix["medium_short"],
            "總水量 (m³)": mix["total_m3"],
            "沼液 (公噸)": mix["slurry_m3"],
            "清水 (公噸)": mix["water_m3"],
            "純氮 (kg)": mix["n_kg"],
            "備註": note_str,
        })

        # Advance state to post-refill equilibrium (add 0.25 day refill duration)
        sim_time = event_time + timedelta(hours=6)
        sim_dat = float(event_dat) + 0.25
        sim_level = target_lvl
        sim_ec = max(0.15, 0.7 * sim_ec + 0.3 * mix["mix_ec"])

    sched_df = pd.DataFrame(rows)
    md_lines = [
        f"# 📅 未來 {horizon_days} 天滾動式 AWD 灌溉與沼液排程建議表",
        f"- **推演基準時間**：{now_time.strftime('%Y-%m-%d %H:%M')}（DAT = {start_dat} 天，土質：{soil_cfg['label']}）",
        "- **⚠️ 動態校正聲明**：本表依當前實測狀態與 MLR 兩階段水文模型推演，供田間人力與沼液槽車調度參考；實際作業仍須由現場水位計與 EC 感測器逐日回授校正（遇異常降雨、高溫或鼠洞滲漏時須重新運算）。",
        "",
    ]
    if len(sched_df):
        cols = list(sched_df.columns)
        md_lines.append("| " + " | ".join(cols) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, r in sched_df.iterrows():
            md_lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    else:
        md_lines.append("未來推演視窗內尚未到達下一次補水觸發門檻。")
    return sched_df, "\n".join(md_lines)


def compute_sensor_cv_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Audit coefficient of variation (CV%) and correlation with WaterDepth for each raw sensor channel."""
    awd = df[(df["log_time"] >= pd.Timestamp("2026-10-08 18:00:00")) & (df["is_clean"])].copy()
    channels = [
        ("water_depth", "田間水位 (mm)"),
        ("soil_conductivity", "表土 EC (mS/cm)"),
        ("soil_moisture", "土壤濕度 (%)"),
        ("soil_ph", "土壤 pH"),
        ("soil_temperature", "土壤溫度 (°C)"),
        ("inner_temperature", "主機內溫 (°C)"),
        ("solar_voltage", "太陽能電壓 (V)"),
    ]
    rows = []
    for col, label in channels:
        if col not in awd.columns:
            continue
        vals = awd[col].dropna()
        if len(vals) < 10:
            continue
        mean_v = float(vals.mean())
        sd_v = float(vals.std())
        cv_pct = (sd_v / abs(mean_v) * 100.0) if abs(mean_v) > 1e-9 else 0.0
        corr_wd = float(awd[[col, "water_depth"]].corr().iloc[0, 1])
        rows.append({
            "感測欄位": label,
            "平均值": round(mean_v, 3),
            "標準差": round(sd_v, 3),
            "變異係數 CV (%)": round(cv_pct, 1),
            "範圍": f"{vals.min():.2f} ~ {vals.max():.2f}",
            "與水位相關係數 r": round(corr_wd, 3),
        })
    return pd.DataFrame(rows)
