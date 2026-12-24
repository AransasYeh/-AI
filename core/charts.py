"""Interactive Plotly charts for the integrated Smart Rice AWD & Biogas Slurry Streamlit DSS."""

from datetime import timedelta
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_soil_water_profile(
    curr_cm: float,
    target_cm: float,
    trigger_cm: float,
    is_blind_zone: bool = False,
    virtual_cm: Optional[float] = None,
) -> go.Figure:
    """Interactive stratified 3-layer soil/water cross-section profile with zero label overlap."""
    fig = go.Figure()

    # Background 3 physical zones (without colliding inner annotations)
    fig.add_hrect(y0=0, y1=16, fillcolor="rgba(56, 189, 248, 0.14)", line_width=0)
    fig.add_hrect(y0=-15, y1=0, fillcolor="rgba(180, 130, 80, 0.16)", line_width=0)
    fig.add_hrect(y0=-22, y1=-15, fillcolor="rgba(239, 68, 68, 0.14)", line_width=0)

    eff_cm = virtual_cm if (is_blind_zone and virtual_cm is not None) else curr_cm

    # Current water column bar
    fig.add_trace(go.Bar(
        x=["當前實測／推估水位"],
        y=[eff_cm - (-22)],
        base=[-22],
        width=[0.38],
        marker_color="#0284C7" if eff_cm >= 0 else ("#D97706" if eff_cm > -15 else "#DC2626"),
        text=[f"{eff_cm:+.1f} cm" + (" (推估)" if is_blind_zone else "")],
        textposition="outside",
        textfont=dict(size=12, color="#1E293B"),
        name="當前水位",
        hovertemplate="水位：%{text}<extra></extra>",
    ))

    # Target water column bar
    fig.add_trace(go.Bar(
        x=["目標補水水位"],
        y=[target_cm - (-22)],
        base=[-22],
        width=[0.38],
        marker_color="#16A34A",
        text=[f"{target_cm:+.1f} cm"],
        textposition="outside",
        textfont=dict(size=12, color="#14532D"),
        name="目標補水",
        hovertemplate="目標水位：%{text}<extra></extra>",
    ))

    # Reference lines (clean alternating left/right pill tags so lines NEVER collide)
    fig.add_hline(y=0, line_dash="solid", line_color="#5C4033", line_width=2.5)
    fig.add_hline(y=trigger_cm, line_dash="dot", line_color="#EA580C", line_width=2)
    fig.add_hline(y=-15, line_dash="dash", line_color="#DC2626", line_width=2)

    pill_bg = "rgba(255, 255, 255, 0.88)"
    fig.add_annotation(
        x=0.01, xref="paper", y=14.8, yref="y", showarrow=False, xanchor="left",
        text="湛水表層 (孔隙率 100%)", font=dict(size=11, color="#0369A1"), bgcolor=pill_bg,
    )
    fig.add_annotation(
        x=0.99, xref="paper", y=0.3, yref="y", showarrow=False, xanchor="right", yanchor="bottom",
        text="土面基準 0.0 cm (水尺 10 cm)", font=dict(size=11, color="#5C4033"), bgcolor=pill_bg,
    )
    fig.add_annotation(
        x=0.99, xref="paper", y=trigger_cm, yref="y", showarrow=False, xanchor="right", yanchor="bottom",
        text=f"本期觸發線 ({trigger_cm:+.1f} cm)", font=dict(size=11, color="#C2410C"), bgcolor=pill_bg,
    )
    fig.add_annotation(
        x=0.99, xref="paper", y=-15.3, yref="y", showarrow=False, xanchor="right", yanchor="top",
        text="Safe AWD 紅線 / 犁底層 (-15.0 cm)", font=dict(size=11, color="#B91C1C"), bgcolor=pill_bg,
    )
    fig.add_annotation(
        x=0.01, xref="paper", y=-21.3, yref="y", showarrow=False, xanchor="left", yanchor="bottom",
        text="深層犁底層 (低孔隙／乾旱區 < -15 cm)", font=dict(size=10, color="#991B1B"), bgcolor=pill_bg,
    )

    if is_blind_zone and virtual_cm is not None:
        fig.add_hline(y=curr_cm, line_dash="dashdot", line_color="#475569", line_width=1.8)
        fig.add_annotation(
            x=0.01, xref="paper", y=curr_cm, yref="y", showarrow=False, xanchor="left", yanchor="bottom",
            text=f"感測器卡死下限 ({curr_cm:+.1f} cm)", font=dict(size=11, color="#334155"), bgcolor=pill_bg,
        )

    fig.update_layout(
        title=dict(text="即時田間三層土壤剖面與水位示意圖（表水／耕作層／犁底層）", x=0.0, y=0.96, font=dict(size=14)),
        yaxis=dict(title="相對土面水位 (cm)", range=[-22.5, 17.5], zeroline=False),
        xaxis=dict(title=""),
        showlegend=False,
        height=410,
        margin=dict(l=52, r=20, t=55, b=28),
        plot_bgcolor="white",
    )
    return fig


def plot_mlr_forecast_curve(
    now_time,
    forecast: Dict[str, Any],
    trigger_cm: float,
) -> go.Figure:
    """Two-stage drawdown curve showing slope steepening below 0 cm plus operational confidence window."""
    v0 = forecast["virtual_cm"]
    r_surf = forecast["surface_rate_cm_day"]
    r_sub = forecast["subsurface_rate_cm_day"]

    # Build piecewise path (central, early, late)
    max_days = max(1.0, min(14.0, forecast["days_to_redline"] + 1.0))
    t_grid = np.linspace(0, max_days, 120)

    def simulate_path(surf_r: float, sub_r: float):
        ys = []
        for dt in t_grid:
            if v0 > 0:
                t_zero = v0 / max(0.2, surf_r)
                if dt <= t_zero:
                    ys.append(v0 - surf_r * dt)
                else:
                    ys.append(-(dt - t_zero) * sub_r)
            else:
                ys.append(v0 - sub_r * dt)
        return np.array(ys)

    y_mid = simulate_path(r_surf, r_sub)
    ratio_fast = (forecast["days_to_trigger"] / max(0.05, forecast["days_to_trigger_early"])) if forecast["days_to_trigger_early"] > 0 else 1.25
    ratio_slow = (forecast["days_to_trigger"] / max(0.05, forecast["days_to_trigger_late"])) if forecast["days_to_trigger_late"] > 0 else 0.78
    y_fast = simulate_path(r_surf * min(1.8, max(1.1, ratio_fast)), r_sub * min(1.8, max(1.1, ratio_fast)))
    y_slow = simulate_path(r_surf * max(0.45, min(0.9, ratio_slow)), r_sub * max(0.45, min(0.9, ratio_slow)))

    time_labels = [now_time + timedelta(days=float(d)) for d in t_grid]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_labels + time_labels[::-1],
        y=np.concatenate([y_slow, y_fast[::-1]]),
        fill="toself",
        fillcolor="rgba(27, 122, 67, 0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        name="MLR 預測信賴區間",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=time_labels,
        y=y_mid,
        mode="lines",
        line=dict(color="#1B7A43", width=3),
        name="MLR 兩階段推估水位",
        hovertemplate="%{x|%m/%d %H:%M}<br>推估水位：%{y:.1f} cm<extra></extra>",
    ))

    fig.add_hline(y=0, line_dash="solid", line_color="#78350F", line_width=1.5, annotation_text="土面 0 cm（進入孔隙衰退段）")
    fig.add_hline(y=trigger_cm, line_dash="dot", line_color="#EA580C", line_width=2, annotation_text=f"建議補水線 ({trigger_cm:+.1f} cm)")
    fig.add_hline(y=-15, line_dash="dash", line_color="#DC2626", line_width=2, annotation_text="Safe AWD 紅線 (-15 cm)")

    fig.update_layout(
        title=dict(text="MLR 兩階段水位消退與下次補水時程預測（表水 ➔ 土下孔隙／盲區）", x=0.0, y=0.97, font=dict(size=14)),
        xaxis_title="預測時間",
        yaxis_title="相對土面水位 (cm)",
        yaxis=dict(range=[min(-18, float(y_mid.min()) - 1), max(12, v0 + 2)]),
        height=410,
        margin=dict(l=50, r=20, t=80, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0),
        plot_bgcolor="white",
    )
    return fig


def plot_episode_backtest(bt_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Actual vs Old GAS (3.0 cm/d) vs Upgraded 2-Regime MLR across Oct-Dec AWD cycles."""
    short_x = [
        lbl.replace("FD-", "").replace(" (", "<br>(")
        for lbl in bt_df["循環事件"]
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="實際落乾耗時 (天)",
        x=short_x,
        y=bt_df["實際耗時 (天)"],
        marker_color="#1E293B",
    ))
    fig.add_trace(go.Bar(
        name="原 GAS 固定速率 3.0 (天)",
        x=short_x,
        y=bt_df["GAS 定速預測 (天)"],
        marker_color="#94A3B8",
    ))
    fig.add_trace(go.Bar(
        name="兩階段 MLR 動態模型預測 (天)",
        x=short_x,
        y=bt_df["MLR 預測 (天)"],
        marker_color="#16A34A",
    ))
    fig.update_layout(
        title=dict(text="全季 10–12 月實測 AWD 循環回測（剔除 11/17–23 鼴鼠異常）：MLR 動態模型 vs. 原 GAS 定速", x=0.0, y=0.97, font=dict(size=14)),
        barmode="group",
        yaxis_title="達到補水／觸底耗時 (天)",
        xaxis=dict(tickangle=-25 if len(bt_df) > 8 else 0, tickfont=dict(size=10)),
        height=440,
        margin=dict(l=50, r=20, t=85, b=85),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0),
        plot_bgcolor="white",
    )
    return fig


def plot_field_comparison_timeseries(df: pd.DataFrame) -> go.Figure:
    """Two-panel hourly telemetry comparing FD-1081 vs FD-1082 across full 9/24-12/21 season including mole exclusion."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=(
            "兩片試驗田全季逐時水位對比（9/24–12/21：含 9 月慣行、10–12 月 AWD、颱風與 11/17–23 鼴鼠異常排除）",
            "表土電導度 EC 演變（滾動 10 日基準自癒 11/23 補土偏移；盲區期間 EC 仍持續上升驗證蒸散濃縮）",
        ),
    )
    colors = {"FD-1081": "#1D4ED8", "FD-1082": "#059669"}
    for fname, grp in df.groupby("name", sort=True):
        g = grp.sort_values("log_time")
        c = colors.get(fname, "#6D28D9")
        wd_rel = (g["water_depth"].clip(upper=260) - 100.0) / 10.0
        fig.add_trace(go.Scatter(
            x=g["log_time"], y=wd_rel, mode="lines", name=f"{fname} 水位 (cm)",
            line=dict(color=c, width=1.8),
            customdata=g["water_depth"],
            hovertemplate="%{x|%m/%d %H:%M}<br>相對土面：%{y:.1f} cm (原始 %{customdata:.0f} mm)<extra></extra>",
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=g["log_time"], y=g["soil_conductivity"], mode="lines", name=f"{fname} EC (mS/cm)",
            line=dict(color=c, width=1.6, dash="dot"),
            hovertemplate="%{x|%m/%d %H:%M}<br>EC：%{y:.3f} mS/cm<extra></extra>",
        ), row=2, col=1)

    fig.add_hline(y=0, line_dash="dash", line_color="#78350F", row=1, col=1)
    fig.add_vrect(x0="2026-09-24", x1="2026-10-01", fillcolor="rgba(59, 130, 246, 0.08)", line_width=0, annotation_text="9 月慣行", row=1, col=1)
    fig.add_vrect(x0="2026-10-23 12:00", x1="2026-10-24 23:00", fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, annotation_text="颱風", row=1, col=1)
    fig.add_vrect(x0="2026-10-25", x1="2026-10-30", fillcolor="rgba(245, 158, 11, 0.12)", line_width=0, annotation_text="初裂加速", row=1, col=1)
    fig.add_vrect(x0="2026-11-17 14:00", x1="2026-11-23 17:00", fillcolor="rgba(168, 85, 247, 0.16)", line_width=0, annotation_text="鼴鼠異常(已剔除)", row=1, col=1)

    fig.update_yaxes(title_text="相對土面水位 (cm)", row=1, col=1)
    fig.update_yaxes(title_text="EC (mS/cm)", row=2, col=1)
    fig.update_layout(
        height=570,
        margin=dict(l=50, r=20, t=85, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0),
        plot_bgcolor="white",
    )
    return fig


def plot_ablation_bar(ablation_df: pd.DataFrame) -> go.Figure:
    """Goal 3 sensor ablation chart showing Adj R² retention vs Max VIF drop with non-overlapping labels."""
    short_labels = [
        "1. 全感測器<br>(10變數)",
        "2. 刪土壤濕度<br>(9變數)",
        "3. 刪濕度+pH<br>(8變數)",
        "4. 刪濕度+pH+土溫<br>(7變數)",
        "5. 精簡核心<br>(水位+EC)",
        "6. 僅留水位計<br>(移除EC)",
    ]
    x_vals = short_labels[: len(ablation_df)]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colors = ["#64748B", "#64748B", "#64748B", "#0EA5E9", "#16A34A", "#DC2626"]
    fig.add_trace(
        go.Bar(
            x=x_vals,
            y=ablation_df["Adj R²"],
            name="調整後決定係數 Adj R²",
            marker_color=colors[: len(ablation_df)],
            text=[f"{v:.3f}" for v in ablation_df["Adj R²"]],
            textposition="outside",
            customdata=ablation_df["模型配置"],
            hovertemplate="%{customdata}<br>Adj R²：%{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=ablation_df["Max VIF"],
            name="最大共線性指標 Max VIF",
            mode="lines+markers",
            line=dict(color="#EA580C", width=2.5),
            marker=dict(size=8),
            customdata=ablation_df["模型配置"],
            hovertemplate="%{customdata}<br>Max VIF：%{y:.2f}<extra></extra>",
        ),
        secondary_y=True,
    )
    min_r2 = max(0.0, float(ablation_df["Adj R²"].min()) - 0.08)
    max_r2 = min(1.0, float(ablation_df["Adj R²"].max()) + 0.08)
    max_vif_val = max(6.0, float(ablation_df["Max VIF"].max()) * 1.15)
    fig.update_yaxes(title_text="Adj R²（越高越精準）", range=[min_r2, max_r2], secondary_y=False)
    fig.update_yaxes(title_text="Max VIF（< 5 為佳）", range=[0, max_vif_val], secondary_y=True)
    fig.update_xaxes(tickangle=0, tickfont=dict(size=11))
    fig.update_layout(
        title=dict(text="感測器逐步刪減消融實驗：證實「水位計 + EC」為最佳性價比核心", x=0.0, y=0.97, font=dict(size=14)),
        height=430,
        margin=dict(l=55, r=55, t=88, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0),
        plot_bgcolor="white",
    )
    return fig


def plot_war_room_trend(trend_df: pd.DataFrame) -> go.Figure:
    """Upgraded interactive GAS Tab 2 multi-parameter historical trend (09/24 - 12/21)."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        row_heights=[0.55, 0.45],
        subplot_titles=("全期田間水位演變（09/24–12/21，相對土面 cm）", "電導度 EC、酸鹼度 pH 與水溫／表溫同步演變"),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(go.Scatter(
        x=trend_df["date"], y=trend_df["water_cm"], mode="lines+markers",
        name="田間水位 (cm)", line=dict(color="#0284C7", width=3), marker=dict(size=7),
        customdata=trend_df["event"],
        hovertemplate="%{x}<br>水位：%{y:+.1f} cm<br>事件：%{customdata}<extra></extra>",
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="#78350F", annotation_text="土面基準 0.0 cm", row=1, col=1)
    fig.add_hline(y=-5, line_dash="dot", line_color="#EA580C", annotation_text="AWD 建議補水 (-5 cm)", row=1, col=1)

    fig.add_trace(go.Scatter(
        x=trend_df["date"], y=trend_df["ec"], mode="lines+markers",
        name="電導度 EC (dS/m)", line=dict(color="#16A34A", width=2.2),
        hovertemplate="%{x}<br>EC：%{y:.2f} dS/m<extra></extra>",
    ), row=2, col=1, secondary_y=False)

    fig.add_trace(go.Scatter(
        x=trend_df["date"], y=trend_df["ph"], mode="lines+markers",
        name="酸鹼度 pH", line=dict(color="#9333EA", width=2, dash="dot"),
        hovertemplate="%{x}<br>pH：%{y:.1f}<extra></extra>",
    ), row=2, col=1, secondary_y=True)

    fig.add_trace(go.Scatter(
        x=trend_df["date"], y=trend_df["temp"], mode="lines+markers",
        name="水溫／表溫 (°C)", line=dict(color="#EA580C", width=2, dash="dash"),
        hovertemplate="%{x}<br>溫度：%{y:.1f} °C<extra></extra>",
    ), row=2, col=1, secondary_y=True)

    fig.update_yaxes(title_text="水位 (cm)", range=[-9, 14], row=1, col=1)
    fig.update_yaxes(title_text="EC (dS/m)", range=[0.08, 0.45], row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="pH / 溫度 (°C)", row=2, col=1, secondary_y=True)
    fig.update_layout(
        height=560,
        margin=dict(l=50, r=50, t=80, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0),
        plot_bgcolor="white",
    )
    return fig


def plot_mlr_diagnostics(mlr_res: Dict[str, Any], subtitle: str = "") -> go.Figure:
    """
    Two-panel MLR diagnostic visualization for consulting reports:
      Left:  Actual vs. Predicted Parity Plot (with 1:1 line, +/- 1 RMSE band, colored by field & crack regime)
      Right: Residuals vs. Predicted Plot (with 0 line and +/- 1.96 RMSE bounds)
    """
    ev = mlr_res["eval_df"].copy()
    rmse = float(mlr_res["rmse"])
    r2 = float(mlr_res["r2"])
    adj_r2 = float(mlr_res["adj_r2"])
    n = int(mlr_res["n"])

    if "Field" in ev.columns and "Crack_x_Sub120" in ev.columns:
        ev["群組"] = ev.apply(
            lambda r: f"{r['Field']}（{'孔隙乾裂加速段' if r['Crack_x_Sub120'] >= 0.25 else '表水湛水段'}）",
            axis=1,
        )
    elif "Field" in ev.columns and "IsPostCrack" in ev.columns:
        ev["群組"] = ev.apply(
            lambda r: f"{r['Field']}（{'乾裂後期' if r['IsPostCrack'] >= 0.5 else 'AWD 初期'}）",
            axis=1,
        )
    else:
        ev["群組"] = "AWD 實測樣本"

    if "StartTime" in ev.columns:
        ev["時間"] = pd.to_datetime(ev["StartTime"]).dt.strftime("%m/%d %H:%M")
    else:
        ev["時間"] = ""

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=(
            f"實測 vs. MLR 預測散佈圖（R²={r2:.3f}, Adj R²={adj_r2:.3f}, N={n}）",
            f"迴歸殘差分布診斷圖（RMSE={rmse:.3f} cm/日）",
        ),
    )

    max_v = max(float(ev["y_true"].max()), float(ev["yhat"].max()), 6.0) + 0.8
    min_v = min(float(ev["y_true"].min()), float(ev["yhat"].min()), 0.0) - 0.5
    line_x = np.linspace(min_v, max_v, 60)

    # Shaded +/- 1 RMSE band around 1:1 line (Left panel)
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([line_x, line_x[::-1]]),
            y=np.concatenate([line_x + rmse, (line_x - rmse)[::-1]]),
            fill="toself",
            fillcolor="rgba(22, 163, 74, 0.12)",
            line=dict(color="rgba(255,255,255,0)"),
            name="±1 RMSE 信賴帶",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    # 1:1 ideal line
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=line_x,
            mode="lines",
            line=dict(color="#15803D", width=2, dash="dash"),
            name="1:1 完美預測基準線",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    color_map = {
        "FD-1081（表水湛水段）": "#2563EB",
        "FD-1082（表水湛水段）": "#059669",
        "FD-1081（孔隙乾裂加速段）": "#EA580C",
        "FD-1082（孔隙乾裂加速段）": "#DC2626",
        "FD-1081（AWD 初期）": "#2563EB",
        "FD-1082（AWD 初期）": "#059669",
        "FD-1081（乾裂後期）": "#EA580C",
        "FD-1082（乾裂後期）": "#DC2626",
    }
    symbol_map = {
        "FD-1081（表水湛水段）": "circle",
        "FD-1082（表水湛水段）": "diamond",
        "FD-1081（孔隙乾裂加速段）": "triangle-up",
        "FD-1082（孔隙乾裂加速段）": "star",
        "FD-1081（AWD 初期）": "circle",
        "FD-1082（AWD 初期）": "diamond",
        "FD-1081（乾裂後期）": "triangle-up",
        "FD-1082（乾裂後期）": "star",
    }

    for grp_name, g in ev.groupby("群組", sort=True):
        c = color_map.get(grp_name, "#4F46E5")
        sym = symbol_map.get(grp_name, "circle")
        fig.add_trace(
            go.Scatter(
                x=g["yhat"],
                y=g["y_true"],
                mode="markers",
                name=grp_name,
                marker=dict(color=c, size=9, symbol=sym, line=dict(width=1, color="white")),
                customdata=g[["時間", "residual"]],
                hovertemplate=(
                    f"<b>{grp_name}</b><br>"
                    "時間：%{customdata[0]}<br>"
                    "MLR 預測：%{x:.2f} cm/日<br>"
                    "實測速率：%{y:.2f} cm/日<br>"
                    "殘差：%{customdata[1]:+.2f} cm/日<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=g["yhat"],
                y=g["residual"],
                mode="markers",
                name=grp_name,
                showlegend=False,
                marker=dict(color=c, size=8, symbol=sym, line=dict(width=1, color="white")),
                customdata=g[["時間", "y_true"]],
                hovertemplate=(
                    f"<b>{grp_name}</b><br>"
                    "時間：%{customdata[0]}<br>"
                    "MLR 預測：%{x:.2f} cm/日<br>"
                    "殘差 (實測-預測)：%{y:+.2f} cm/日<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

    # Right panel reference lines: 0 and +/- 1.96 RMSE
    fig.add_hline(y=0, line_dash="solid", line_color="#334155", line_width=1.8, row=1, col=2)
    fig.add_hline(
        y=1.96 * rmse, line_dash="dot", line_color="#DC2626", line_width=1.4,
        annotation_text="+1.96 RMSE", annotation_position="top right", row=1, col=2,
    )
    fig.add_hline(
        y=-1.96 * rmse, line_dash="dot", line_color="#DC2626", line_width=1.4,
        annotation_text="-1.96 RMSE", annotation_position="bottom right", row=1, col=2,
    )

    fig.update_xaxes(title_text="MLR 預測水位流失速率 r̂ (cm/日)", range=[min_v, max_v], row=1, col=1)
    fig.update_yaxes(title_text="實測水位流失速率 r (cm/日)", range=[min_v, max_v], row=1, col=1)
    fig.update_xaxes(title_text="MLR 預測水位流失速率 r̂ (cm/日)", row=1, col=2)
    fig.update_yaxes(title_text="殘差 = 實測 − 預測 (cm/日)", row=1, col=2)

    title_txt = f"多元線性回歸（MLR）擬合表現與殘差診斷{(' — ' + subtitle) if subtitle else ''}"
    fig.update_layout(
        title=dict(text=title_txt, x=0.0, y=0.98, font=dict(size=14)),
        height=460,
        margin=dict(l=55, r=25, t=105, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0.0, font=dict(size=11)),
        plot_bgcolor="white",
    )
    return fig


def plot_mlr_feature_importance(mlr_res: Dict[str, Any]) -> go.Figure:
    """Horizontal bar chart of standardized regression coefficients (Std Beta*) with p-value significance tags."""
    tbl = mlr_res["coef_table"].iloc[1:].copy()  # exclude intercept
    label_map = {
        "Crack_x_Sub120": "乾裂×土下孔隙躍升 (Crack×Sub120)",
        "FracSub120": "淺水／孔隙轉折比例 (FracSub120)",
        "dEC_day": "24h EC 濃縮速率 (dEC_day)",
        "EC_Excess": "表土 EC 濃縮增量 (EC_Excess)",
        "StartH_cm": "起始水頭高度 (StartH_cm)",
        "IsFD1082": "田區土壤滲漏差 (FD-1082)",
        "IsPostCrack": "曬田乾裂優勢流 (IsPostCrack)",
        "DAT": "插秧日齡 / 季節遞減 (DAT)",
    }
    tbl["中文名稱"] = tbl["變數"].map(lambda k: label_map.get(k, k))
    tbl["abs_b"] = tbl["標準化 β*"].abs()
    tbl = tbl.sort_values("abs_b", ascending=True)

    def sig_stars(p: float) -> str:
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "ns"

    bar_colors = ["#16A34A" if v >= 0 else "#2563EB" for v in tbl["標準化 β*"]]
    bar_texts = [
        f"β* = {b:+.3f} ({sig_stars(p)}, VIF={v:.2f})"
        for b, p, v in zip(tbl["標準化 β*"], tbl["p 值"], tbl["VIF"])
    ]

    max_abs = max(float(tbl["abs_b"].max()), 0.5)
    fig = go.Figure(
        go.Bar(
            x=tbl["標準化 β*"],
            y=tbl["中文名稱"],
            orientation="h",
            marker_color=bar_colors,
            text=bar_texts,
            textposition="outside",
            hovertemplate="%{y}<br>標準化係數 β*：%{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#334155", line_width=1.5)
    fig.update_layout(
        title=dict(
            text="MLR 各影響因子標準化權重 (β*) 比較（綠＝加速掉水｜藍＝減緩掉水）",
            x=0.0,
            y=0.96,
            font=dict(size=14),
        ),
        xaxis=dict(title="標準化迴歸係數 β*（絕對值越大代表對水位衰退影響越強）", range=[-max_abs * 1.45, max_abs * 1.55]),
        yaxis=dict(title=""),
        height=310,
        margin=dict(l=210, r=40, t=55, b=45),
        plot_bgcolor="white",
    )
    return fig

