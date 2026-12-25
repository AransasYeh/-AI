"""
智慧水稻 AWD 乾濕交替灌溉與沼液資源化 AI 決策系統（Python Streamlit 雲端整合版）
整合：AI Studio 決策引擎 + GAS 模擬戰情室 + MLR 動態補水預測 + 土壤質地差異化 + 感測器降本分析 + 彈性田間 SOP
"""

import json
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

from core.constants import (
    AGRONOMIC_STAGES,
    BASELINE_AREA_M2,
    BASELINE_FEN,
    DEFAULT_SENSOR_BOM,
    DEFAULT_SLURRY_LAB,
    EMERGENCY_PROTOCOLS,
    FEN_TO_M2,
    HA_TO_M2,
    NH3_TO_TN_MODES,
    SOIL_TEXTURES,
    get_stage_by_dat,
)
from core.optimizer import (
    calculate_seasonal_ghg_qian2023,
    calculate_water_volume,
    estimate_tn_from_ammonia,
    evaluate_safety_alerts,
    format_pump_duration,
    solve_irrigation_mix,
)
from core.mlr_engine import (
    compute_sensor_cv_audit,
    detect_blind_zone_events,
    extract_recession_windows,
    fit_ols,
    generate_rolling_schedule,
    load_and_clean_sensor_data,
    predict_two_stage_irrigation_timing,
    run_ablation_study,
    run_episode_backtest,
)
from core.charts import (
    plot_ablation_bar,
    plot_episode_backtest,
    plot_field_comparison_timeseries,
    plot_mlr_diagnostics,
    plot_mlr_feature_importance,
    plot_mlr_forecast_curve,
    plot_soil_water_profile,
    plot_war_room_trend,
)
from core.ai_advisor import (
    generate_daily_work_order_md,
    generate_gemini_briefing,
    generate_rule_based_briefing,
)

# ---------------------------------------------------------------------------
# Page Config & Custom CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="智慧水稻 AWD 暨沼液混灌 AI 決策系統",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(120deg, #14532D 0%, #1B7A43 55%, #2E9E5B 100%);
        color: white;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(20, 83, 45, 0.16);
    }
    .hero-banner h1 {
        font-size: 1.65rem;
        margin: 0 0 0.35rem 0;
        color: white;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.92rem;
        opacity: 0.93;
    }
    .alert-card {
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.55rem;
        border-left: 5px solid;
        font-size: 0.92rem;
    }
    .alert-CRITICAL { background: #FEF2F2; border-color: #DC2626; color: #7F1D1D; }
    .alert-WARNING  { background: #FFFBEB; border-color: #D97706; color: #78350F; }
    .alert-INFO     { background: #EFF6FF; border-color: #2563EB; color: #1E3A8A; }
    .alert-SAFE     { background: #F0FDF4; border-color: #16A34A; color: #14532D; }
    .kpi-box {
        background: white;
        border: 1px solid #D8E6DC;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    /* Prevent metric truncation (...) when sidebar is expanded */
    div[data-testid="stMetricValue"] {
        font-size: 1.32rem !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
        overflow: visible !important;
        text-overflow: unset !important;
        line-height: 1.30 !important;
    }
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricDelta"] > div {
        white-space: normal !important;
        overflow-wrap: break-word !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    /* Prevent button text clipping */
    button[kind="secondary"] p, button[kind="primary"] p {
        white-space: normal !important;
        line-height: 1.25 !important;
    }
    /* Cover page & Overview card styling */
    .cover-hero {
        position: relative;
        background: radial-gradient(circle at 82% 20%, rgba(74, 222, 128, 0.28) 0%, transparent 45%),
                    linear-gradient(135deg, #0B2E19 0%, #14532D 52%, #1E7A45 100%);
        color: white;
        padding: 3.4rem 2.8rem 3.0rem 2.8rem;
        border-radius: 22px;
        margin-top: 0.6rem;
        margin-bottom: 1.8rem;
        text-align: center;
        box-shadow: 0 18px 44px rgba(11, 46, 25, 0.24);
    }
    .cover-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.32rem 1.05rem;
        border-radius: 999px;
        font-size: 0.80rem;
        letter-spacing: 0.08em;
        margin-bottom: 1.15rem;
        backdrop-filter: blur(6px);
    }
    .cover-hero h1 {
        font-size: 2.65rem;
        font-weight: 800;
        margin: 0 0 0.75rem 0;
        color: white;
        line-height: 1.2;
        letter-spacing: 0.02em;
    }
    .cover-hero p {
        font-size: 1.08rem;
        opacity: 0.90;
        margin: 0;
        letter-spacing: 0.10em;
        font-weight: 400;
    }
    .cover-stat {
        background: white;
        border: 1px solid #DCEBE0;
        border-radius: 16px;
        padding: 1.35rem 1rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(15, 61, 34, 0.05);
    }
    .cover-stat-val {
        font-size: 2.05rem;
        font-weight: 800;
        color: #14532D;
        line-height: 1.15;
    }
    .cover-stat-lbl {
        font-size: 0.86rem;
        color: #475569;
        margin-top: 0.4rem;
        font-weight: 500;
    }
    .cover-chips {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 0.65rem;
        margin: 1.6rem 0 1.2rem 0;
    }
    .cover-chip {
        background: #EDF6EF;
        color: #14532D;
        border: 1px solid #C8E3CE;
        padding: 0.42rem 1rem;
        border-radius: 999px;
        font-size: 0.86rem;
        font-weight: 600;
    }
    .cover-footer {
        text-align: center;
        color: #64748B;
        font-size: 0.82rem;
        margin-top: 0.8rem;
    }
    .target-lock-pill {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #16A34A;
        border-radius: 8px;
        padding: 0.6rem 0.85rem;
        margin: 0.35rem 0 0.45rem 0;
        font-size: 0.90rem;
        color: #14532D;
    }
    .ov-card {
        background: white;
        border: 1px solid #D5E5DA;
        border-top: 4px solid #1B7A43;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
        box-shadow: 0 3px 10px rgba(20, 83, 45, 0.05);
        margin-bottom: 0.75rem;
    }
    .ov-card h4 {
        margin: 0 0 0.35rem 0;
        font-size: 1.0rem;
        color: #14532D;
    }
    .ov-card p {
        margin: 0;
        font-size: 0.88rem;
        color: #334155;
        line-height: 1.5;
    }
    .ov-stat-num {
        font-size: 1.6rem;
        font-weight: 700;
        color: #14532D;
        margin: 0.15rem 0;
    }
    .exec-banner {
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 6px solid;
        font-size: 0.98rem;
    }
    .exec-SAFE     { background: #F0FDF4; border-color: #16A34A; color: #14532D; }
    .exec-WARNING  { background: #FFFBEB; border-color: #D97706; color: #78350F; }
    .exec-CRITICAL { background: #FEF2F2; border-color: #DC2626; color: #7F1D1D; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# ---------------------------------------------------------------------------
# Cached Data & MLR Pipeline Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_historical_json(file_mtime: float, file_size: int) -> dict:
    with open(DATA_DIR / "historical_logs.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_bundled_sensors(file_sigs: tuple) -> pd.DataFrame:
    paths = [DATA_DIR / "FD-1081_clean_raw.csv", DATA_DIR / "FD-1082_clean_raw.csv"]
    return load_and_clean_sensor_data(paths, None)


def _file_sig(p: Path) -> tuple:
    st_info = p.stat() if p.exists() else None
    return (st_info.st_mtime, st_info.st_size) if st_info else (0.0, 0)


def get_active_sensor_df(uploaded_files) -> pd.DataFrame:
    paths = [DATA_DIR / "FD-1081_clean_raw.csv", DATA_DIR / "FD-1082_clean_raw.csv"]
    sigs = tuple(_file_sig(p) for p in paths)
    if not uploaded_files:
        return load_bundled_sensors(sigs)
    extra_dfs = []
    for uf in uploaded_files:
        try:
            uf.seek(0)
            extra_dfs.append(pd.read_csv(uf, encoding="utf-8-sig"))
        except UnicodeDecodeError:
            try:
                uf.seek(0)
                extra_dfs.append(pd.read_csv(uf, encoding="cp950"))
            except Exception as exc:
                st.sidebar.error(f"讀取上傳檔案 `{uf.name}` 失敗：{exc}")
        except Exception as exc:
            st.sidebar.error(f"讀取上傳檔案 `{uf.name}` 失敗：{exc}")
    return load_and_clean_sensor_data(paths, extra_dfs)


_hist_sig = _file_sig(DATA_DIR / "historical_logs.json")
hist_data = load_historical_json(_hist_sig[0], _hist_sig[1])

# Session state defaults for cover page, bidirectional area sync & quick demo scenarios
if "entered_app" not in st.session_state:
    st.session_state.entered_app = False
if "area_m2" not in st.session_state:
    st.session_state.area_m2 = BASELINE_AREA_M2
if "dat" not in st.session_state:
    st.session_state.dat = 31  # 分櫱盛期預設，便於現場 Demo
if "curr_cm" not in st.session_state:
    st.session_state.curr_cm = -5.0
if "target_cm" not in st.session_state:
    st.session_state.target_cm = 5.0
if "soil_ec" not in st.session_state:
    st.session_state.soil_ec = 0.25
if "soil_ph" not in st.session_state:
    st.session_state.soil_ph = 7.2
if "slurry_tn" not in st.session_state:
    st.session_state.slurry_tn = DEFAULT_SLURRY_LAB["tn_ppm"]
if "slurry_k" not in st.session_state:
    st.session_state.slurry_k = DEFAULT_SLURRY_LAB["k_ppm"]

# ---------------------------------------------------------------------------
# Landing Cover Page (Minimalist, High-Design Showcase)
# ---------------------------------------------------------------------------
if not st.session_state.entered_app:
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="cover-hero">
            <div class="cover-badge">YUNLIN YUANCHANG · TAINAN 11 RICE · AWD × BIOGAS SLURRY</div>
            <h1>🌾 智慧水稻灌溉 AI 決策系統</h1>
            <p>精準配水 &nbsp;·&nbsp; 沼液資源化 &nbsp;·&nbsp; 盲區預測 &nbsp;·&nbsp; 淨減碳管理</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_sp1, c_cta, c_sp2 = st.columns([1.35, 1.3, 1.35])
    with c_cta:
        if st.button("🚀 進入決策系統  →", type="primary", use_container_width=True):
            st.session_state.entered_app = True
            st.rerun()

    st.markdown(
        f"""
        <div class="cover-footer" style="margin-top: 2.0rem;">
            雲林縣元長鄉三和段示範案場 ｜ 台南 11 號水稻二期作 × 元民畜牧場沼液 ｜ 數據同步至 {hist_data['site_meta']['data_synced_to']}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: Global Controls (Synced Across All 5 Tabs)
# ---------------------------------------------------------------------------
with st.sidebar:
    if st.button("🏠 返回系統封面頁", use_container_width=True):
        st.session_state.entered_app = False
        st.rerun()
    st.markdown("## 🌾 全局案場與參數設定")

    # Quick Presentation Demo Scenarios (1 full-width button per row so sidebar text never truncates)
    st.caption("🎯 期末簡報一鍵情境演繹（Live Demo）")
    if st.button("🌱 情境 A：分櫱盛期補沼液 (DAT 31)", use_container_width=True, help="DAT=31 分櫱盛期，水位 -5 cm"):
        st.session_state.dat = 31
        st.session_state.curr_cm = -5.0
        st.session_state.target_cm = 4.0
        st.session_state.soil_ec = 0.22
        st.session_state.soil_ph = 7.1
        st.rerun()
    if st.button("🌾 情境 B：登熟期鎖閥純清水 (DAT 75)", use_container_width=True, help="DAT=75 登熟期，強制純清水保米質"):
        st.session_state.dat = 75
        st.session_state.curr_cm = -7.0
        st.session_state.target_cm = 8.0
        st.session_state.soil_ec = 0.24
        st.session_state.soil_ph = 7.2
        st.rerun()
    if st.button("⚠️ 情境 C：高鹼氨揮發鎖閥 (pH 8.3)", use_container_width=True, help="pH=8.3 氨揮發風暴強制鎖死沼液"):
        st.session_state.dat = 31
        st.session_state.curr_cm = -5.0
        st.session_state.target_cm = 5.0
        st.session_state.soil_ec = 0.30
        st.session_state.soil_ph = 8.3
        st.rerun()

    st.divider()

    # Area scaling presets (Fixes GAS 2.0 ha rounding -> exact 20,000.0 m2)
    st.markdown("### 1. 田區規模尺度（雙向連動全站）")
    presets = [
        ("0.198 分 (基準)", BASELINE_AREA_M2),
        ("0.5 分地", 0.5 * FEN_TO_M2),
        ("1.0 分地", 1.0 * FEN_TO_M2),
        ("0.5 公頃", 0.5 * HA_TO_M2),
        ("1.0 公頃", 1.0 * HA_TO_M2),
        ("2.0 公頃 (上限)", 2.0 * HA_TO_M2),
    ]
    p_cols = st.columns(2)
    for idx, (lbl, m2_val) in enumerate(presets):
        if p_cols[idx % 2].button(lbl, use_container_width=True, key=f"preset_{idx}"):
            st.session_state.area_m2 = m2_val
            st.rerun()

    area_ha_input = st.number_input(
        "手動調整面積（公頃 ha）",
        min_value=0.005,
        max_value=2.0,
        value=round(st.session_state.area_m2 / HA_TO_M2, 4),
        step=0.01,
        format="%.4f",
    )
    if abs(area_ha_input * HA_TO_M2 - st.session_state.area_m2) > 0.5:
        st.session_state.area_m2 = area_ha_input * HA_TO_M2

    area_m2 = float(st.session_state.area_m2)
    area_fen = area_m2 / FEN_TO_M2
    area_ha = area_m2 / HA_TO_M2
    scale_factor = area_m2 / BASELINE_AREA_M2
    st.info(f"**當前尺度**：`{area_fen:.3f} 分地` ｜ `{area_m2:,.1f} m²` ｜ `{area_ha:.4f} 公頃`")

    st.divider()

    # Field & Soil Texture selection
    st.markdown("### 2. 試驗田區與土壤質地")
    active_field = st.selectbox("選擇監測田區", ["FD-1081（A 試驗田）", "FD-1082（B 試驗田，滲漏較快）"])
    is_fd1082 = 1.0 if "FD-1082" in active_field else 0.0
    field_short = "FD-1082" if is_fd1082 else "FD-1081"

    soil_key = st.selectbox(
        "土壤質地水力模型",
        list(SOIL_TEXTURES.keys()),
        format_func=lambda k: SOIL_TEXTURES[k]["label"],
    )
    soil_cfg = SOIL_TEXTURES[soil_key]

    st.divider()

    # Growth stage / DAT
    st.markdown("### 3. 台南 11 號生育期（插秧 9/10）")
    dat = st.slider("插秧後天數 (DAT)", min_value=1, max_value=115, value=int(st.session_state.dat))
    st.session_state.dat = dat
    stage_cfg = get_stage_by_dat(dat)
    st.success(f"**{stage_cfg['name']}**\n\n{stage_cfg['awd_mode']}")

    st.divider()

    # Upload new sensor CSVs (auto re-trains MLR!)
    st.markdown("### 4. 雲端匯入最新感測 CSV")
    uploaded_csvs = st.file_uploader(
        "上傳顧問公司最新逐時 CSV（如 11 月資料）將自動清洗並重訓 MLR",
        type=["csv"],
        accept_multiple_files=True,
    )

    with st.expander("🤖 進階：串接即時 Gemini API（選填）", expanded=False):
        secret_key = ""
        try:
            secret_key = str(st.secrets.get("GEMINI_API_KEY", ""))
        except Exception:
            secret_key = ""
        if secret_key:
            st.success("✅ 已自動載入雲端 Secrets 金鑰")
        gemini_api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="貼上 AIza... 金鑰（選填）",
            help="留空即免費使用本地專家引擎；也可於 Streamlit Cloud Secrets 設定 GEMINI_API_KEY",
        )
        gemini_api_key = gemini_api_key_input.strip() if gemini_api_key_input.strip() else secret_key
        gemini_model = st.selectbox("Gemini 模型", ["gemini-2.5-flash", "gemini-2.5-pro"])


# ---------------------------------------------------------------------------
# Load Sensor Data & Train Live Full-Season (9/24-12/21) Two-Regime MLR Engine
# ---------------------------------------------------------------------------
sensor_df = get_active_sensor_df(uploaded_csvs)
healed_swaps = int(sensor_df.attrs.get("healed_swap_rows", 0))
mole_excluded_hrs = int(sensor_df["exclude_reason"].str.contains("mole_burrow", na=False).sum()) if len(sensor_df) else 0

if uploaded_csvs and healed_swaps > 0:
    st.sidebar.info(f"🛠️ 已自動偵測並修復上傳檔案中 **{healed_swaps}** 筆欄位錯位（water_depth / pH / RSSI）紀錄！")

all_win24 = extract_recession_windows(sensor_df, win_hours=24, step_hours=6)
awd_win24 = all_win24[all_win24["IsAWD"] == 1.0].copy()
indep_win24 = extract_recession_windows(sensor_df, win_hours=24, step_hours=24)
awd_indep24 = indep_win24[indep_win24["IsAWD"] == 1.0].copy()

DIAG_MLR_FEATURES = ["StartH_cm", "EC_Excess", "dEC_day", "IsFD1082", "FracSub120", "Crack_x_Sub120"]
PRED_MLR_FEATURES = ["StartH_cm", "EC_Excess", "IsFD1082", "FracSub120", "Crack_x_Sub120"]

mlr_core = fit_ols(awd_win24, DIAG_MLR_FEATURES)
mlr_indep = fit_ols(awd_indep24, DIAG_MLR_FEATURES)
mlr_pred = fit_ols(awd_win24, PRED_MLR_FEATURES)
bt_df, bt_summary = run_episode_backtest(sensor_df, mlr_pred)

# ---------------------------------------------------------------------------
# Hero Header Banner (Clean & Concise)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>🌾 智慧水稻 AWD 乾濕交替灌溉與沼液資源化 AI 決策系統</h1>
        <p>
            雲林縣元長鄉三和段（台南 11 號二期作）｜已載入逐時感測 <b>{len(sensor_df):,}</b> 筆（同步至 {hist_data['site_meta']['data_synced_to']}）
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 6 Integrated Tabs (Tab 0 Overview appears visually first; Tab 1 computes live state first)
# ---------------------------------------------------------------------------
tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 0. 案場總覽 (Overview)",
    "💧 1. AI 動態配水與安全預警",
    "📈 2. MLR 補水預測與盲區引擎",
    "🌱 3. 多田區土壤質地差異模型",
    "📉 4. 感測器冗餘與降本規劃",
    "📋 5. 彈性田間 SOP 與水碳戰情室",
])

# ===========================================================================
# TAB 1: AI Dynamic Fertigation, Volume Calibration, Safety Shield & Diagnosis
# ===========================================================================
with tab1:
    left_col, right_col = st.columns([1.05, 1.25], gap="large")

    with left_col:
        st.subheader("⚙️ 田間水情、微地形率定與水質輸入")

        # Water level controls (Fixes GAS -10 cm floor -> now supports -18 cm to +12 cm!)
        curr_cm = st.slider(
            "當前水位（相對土面 cm｜土面 0 cm = 水位尺 10 cm，感測器實體埋深 -10 cm）",
            min_value=-18.0,
            max_value=12.0,
            value=float(st.session_state.curr_cm),
            step=0.5,
            help="實體水位計僅埋入土下 10 cm（盲區自 -5 至 -8 cm 開始）；滑桿支援模擬至 -18 cm 涵蓋 Safe AWD -15 cm 紅線",
        )
        st.session_state.curr_cm = curr_cm

        ai_target_cm = max(0.0, float(stage_cfg["target_cm"]))
        st.markdown(
            f"""
            <div class="target-lock-pill">
                🔒 <b>AI 農藝自動計算目標水位：+{ai_target_cm:.1f} cm</b>
                （依 {stage_cfg['name']} 最佳水層自動鎖定）
            </div>
            """,
            unsafe_allow_html=True,
        )
        unlock_target = st.checkbox(
            "🔓 手動微調目標水位（輪灌蓄水／情境試算用）",
            value=False,
            help="預設由 AI 依台南 11 號生育期自動鎖定最佳目標水深；僅於輪灌期距需額外蓄水或情境模擬時解鎖。",
        )
        if unlock_target:
            target_cm = st.slider(
                "手動設定目標補水水位（相對土面 cm）",
                min_value=0.0,
                max_value=15.0,
                value=float(ai_target_cm),
                step=0.5,
            )
            if 16 <= dat <= 35 and target_cm > 7.0:
                st.warning("⚠️ 分櫱盛期水深超過 +7.0 cm 恐阻礙基部透光並抑制有效分櫱，建議維持 +3.0～+5.0 cm。")
        else:
            target_cm = ai_target_cm
        st.session_state.target_cm = target_cm

        c_blind1, c_blind2 = st.columns([1.1, 1.0])
        is_blind_zone = c_blind1.checkbox(
            "感測器目前卡死觸底（盲區模式）",
            value=False,
            help="當 FD-1081 卡在 -5 cm (50mm) 或 FD-1082 卡在 -8 cm (20mm) 不動時勾選，系統將自動推估真實土下水位",
        )
        blind_hours = c_blind2.number_input(
            "已觸底卡死時數 (hr)",
            min_value=0.0,
            max_value=72.0,
            value=19.0 if is_blind_zone else 0.0,
            step=1.0,
            disabled=not is_blind_zone,
        )

        c_cal1, c_cal2 = st.columns(2)
        topo_mode = c_cal1.selectbox(
            "微地形體積率定模式",
            ["現地流量計微地形率定 (×0.70)", "純理論平底水池基準 (×1.00)"],
        )
        topo_factor = 0.70 if "0.70" in topo_mode else 1.00
        porosity = c_cal2.number_input(
            "表土耕作層孔隙率 Sy (0 至 -15 cm)",
            min_value=0.05,
            max_value=0.30,
            value=float(soil_cfg["specific_yield"]),
            step=0.01,
            format="%.2f",
            help="表土耕作層較疏鬆，有效排水孔隙率較高",
        )
        plowpan_porosity = st.number_input(
            "深層犁底層孔隙率 Sy_pan (< -15 cm 壓實層)",
            min_value=0.03,
            max_value=0.20,
            value=float(soil_cfg.get("plowpan_yield", 0.07)),
            step=0.01,
            format="%.2f",
            help="稻田長期農機壓實形成緻密犁底層，深層有效孔隙率顯著低於表土",
        )

        st.markdown("#### 🧪 即時田間理化與沼液檢驗水質")
        c_wq1, c_wq2 = st.columns(2)
        soil_ec = c_wq1.number_input(
            "當前表土／田水 EC (mS/cm)",
            min_value=0.05,
            max_value=3.00,
            value=float(st.session_state.soil_ec),
            step=0.02,
            format="%.2f",
        )
        st.session_state.soil_ec = soil_ec

        soil_ph = c_wq2.number_input(
            "當前田水 pH（或手持快篩值）",
            min_value=4.0,
            max_value=9.5,
            value=float(st.session_state.soil_ph),
            step=0.1,
            format="%.2f",
        )
        st.session_state.soil_ph = soil_ph

        # Slurry presets & Real-Time Ammonia-N (NH3-N) -> Total Nitrogen (TN) Estimation Mode
        use_nh3_mode = st.checkbox(
            "🔬 啟用「氨氮 (NH₃-N) 即時感測器 ➔ 推估總氮 (TN)」模式（顧問公司即時監測需求）",
            value=False,
            help="法定總氮化驗通常每 5 年一次；勾選後可即時以線上氨氮感測值推估總氮區間並套用保守上限進入線性規劃。",
        )
        if use_nh3_mode:
            nh3_c1, nh3_c2 = st.columns([1.3, 1.0])
            nh3_mode_key = nh3_c1.selectbox(
                "沼液曝氣處理型態（決定 NH₃-N / TN 佔比）",
                list(NH3_TO_TN_MODES.keys()),
                format_func=lambda k: NH3_TO_TN_MODES[k]["label"],
            )
            nh3_measured = nh3_c2.number_input(
                "感測器實測氨氮 NH₃-N (mg/L)",
                min_value=1.0,
                max_value=800.0,
                value=49.18,
                step=0.5,
                help="預設帶入 2026/10/12 16:00 設備 20210426150103 施灌實測值 49.18 mg/L（稀釋前原液穩態 70.5 mg/L 對應台宇 TN 113 mg/L，實測佔比 62.4%）",
            )
            nh3_est = estimate_tn_from_ammonia(nh3_measured, mode=nh3_mode_key)
            st.info(
                f"🧪 **即時氨氮推估總氮結果**：實測 `NH₃-N = {nh3_est['nh3_measured_ppm']:.1f} ppm`（換算倍數 `{nh3_est['multiplier_range']}`）\n\n"
                f"- 推估總氮區間：**{nh3_est['tn_low_ppm']:.1f} ～ {nh3_est['tn_high_ppm']:.1f} ppm**（中位數 {nh3_est['tn_mid_ppm']:.1f} ppm）\n"
                f"- 防超氮安全套用值：**{nh3_est['tn_recommended_ppm']:.1f} ppm**（已自動代入下方線性規劃；{nh3_est['description']}）"
            )
            slurry_tn_default = float(nh3_est["tn_recommended_ppm"])
            st.session_state.slurry_tn = slurry_tn_default
        else:
            sp1, sp2 = st.columns(2)
            if sp1.button("台宇實測基準 (TN 113)", use_container_width=True, help="2026/10/01 台宇檢驗基準（舊報告 188 ppm 為 3–5 年前舊值）"):
                st.session_state.slurry_tn = 113.0
                st.session_state.slurry_k = 127.0
                st.rerun()
            if sp2.button("典型高濃沼液 (TN 600)", use_container_width=True):
                st.session_state.slurry_tn = 600.0
                st.session_state.slurry_k = 450.0
                st.rerun()

        force_pure_slurry = st.checkbox(
            "啟用純沼液施灌模式（僅限無鎖閥時全量施灌低濃發酵原液）",
            value=False,
            help="於安全無鎖閥時強制全量施灌低濃發酵原液",
        )

        c_sn1, c_sn2, c_sn3 = st.columns(3)
        slurry_tn = c_sn1.number_input("沼液 TN (ppm)", 10.0, 2000.0, float(st.session_state.slurry_tn), step=5.0, disabled=use_nh3_mode)
        slurry_k = c_sn2.number_input("沼液 K (ppm)", 10.0, 2000.0, float(st.session_state.slurry_k), step=5.0)
        slurry_ec = c_sn3.number_input("沼液 EC (mS/cm)", 0.3, 8.0, float(DEFAULT_SLURRY_LAB["ec_ms_cm"]), step=0.05)
        st.session_state.slurry_tn = slurry_tn
        st.session_state.slurry_k = slurry_k

        with st.expander("🔧 馬達流量、法規「純沼液 1 小時內入滲」與乾裂參數", expanded=False):
            pm1, pm2 = st.columns(2)
            pump_water_m3_hr = pm1.number_input("清水抽水機流量 (m³/hr)", 2.0, 120.0, 18.0, step=1.0)
            pump_slurry_m3_hr = pm2.number_input("沼液計量泵流量 (m³/hr)", 1.0, 60.0, 12.0, step=1.0)
            enforce_infil_1hr_rule = st.checkbox(
                "⚖️ 啟用法規「純沼液 1 小時內須入滲（混合灌溉水無限制）」約束",
                value=True,
                help="依顧問公司確認法規：純沼液施灌須於 1 小時內完全入滲土壤不得積水；但若與灌溉清水混合施灌則免受此限制。",
            )
            reg1, reg2 = st.columns(2)
            max_infil_hr = reg1.number_input(
                "純沼液入滲時限 (小時)",
                min_value=0.5,
                max_value=4.0,
                value=1.0,
                step=0.5,
                disabled=not enforce_infil_1hr_rule,
            )
            min_mix_water_pct = reg2.number_input(
                "自動混灌最低清水比例 (%)",
                min_value=5.0,
                max_value=50.0,
                value=10.0,
                step=5.0,
                disabled=not enforce_infil_1hr_rule,
                help="當無約束解偏向純沼液且超過 1 小時入滲上限時，LP 自動混入此最低比例灌溉水以合法免除 1 小時限制。",
            )
            is_post_crack_global = st.checkbox("曬田後表土乾裂加速模式（優勢流滲漏修正）", value=(dat >= 45))

    # Compute MLR forecast & effective depth first so alerts + volume use blind-zone virtual depth accurately!
    ec_base_field = 0.155 if is_fd1082 else 0.180
    ec_excess_now = max(0.0, soil_ec - ec_base_field)
    now_dt = datetime.now().replace(second=0, microsecond=0)
    soil_cfg_eff = {**soil_cfg, "specific_yield": porosity, "plowpan_yield": plowpan_porosity}
    forecast_tab1 = predict_two_stage_irrigation_timing(
        now_time=now_dt,
        curr_rel_cm=curr_cm,
        trigger_cm=stage_cfg["trigger_cm"],
        mlr_coefs=mlr_pred["coefs"],
        mlr_rmse=mlr_pred["rmse"],
        ec_excess=ec_excess_now,
        is_fd1082=is_fd1082,
        is_post_crack=1.0 if is_post_crack_global else 0.0,
        soil_cfg=soil_cfg_eff,
        etc_mm_day=stage_cfg["etc_mm_day"],
        is_blind_zone=is_blind_zone,
        blind_hours_elapsed=blind_hours,
    )

    eff_curr_cm = forecast_tab1["virtual_cm"] if is_blind_zone else curr_cm
    vol_res = calculate_water_volume(
        area_m2=area_m2,
        curr_cm=eff_curr_cm,
        target_cm=target_cm,
        topo_factor=topo_factor,
        porosity=porosity,
        plowpan_porosity=plowpan_porosity,
    )
    alerts, slurry_locked, lock_reasons = evaluate_safety_alerts(
        dat=dat,
        curr_cm=curr_cm,
        soil_ec=soil_ec,
        soil_ph=soil_ph,
        stage_cfg=stage_cfg,
        is_blind_zone=is_blind_zone,
        virtual_cm=forecast_tab1["virtual_cm"] if is_blind_zone else None,
    )
    mix_res = solve_irrigation_mix(
        total_vol_m3=vol_res["calibrated_vol_m3"],
        area_m2=area_m2,
        stage_cfg=stage_cfg,
        slurry_locked=slurry_locked,
        slurry_tn_ppm=slurry_tn,
        slurry_k_ppm=slurry_k,
        slurry_ec=slurry_ec,
        force_pure_slurry=force_pure_slurry,
        pump_water_m3_hr=pump_water_m3_hr,
        pump_slurry_m3_hr=pump_slurry_m3_hr,
        enforce_infil_1hr_rule=enforce_infil_1hr_rule,
        max_infil_hr=max_infil_hr,
        min_mix_water_pct=min_mix_water_pct,
        curr_cm=eff_curr_cm,
        soil_cfg=soil_cfg_eff,
        topo_factor=topo_factor,
    )

    with right_col:
        st.plotly_chart(
            plot_soil_water_profile(
                curr_cm=curr_cm,
                target_cm=target_cm,
                trigger_cm=stage_cfg["trigger_cm"],
                is_blind_zone=is_blind_zone,
                virtual_cm=forecast_tab1["virtual_cm"] if is_blind_zone else None,
            ),
            use_container_width=True,
        )

        # 4 Output KPI cards arranged as 2x2 grid so values never clip when sidebar is open
        kr1_c1, kr1_c2 = st.columns(2)
        kr1_c1.metric(
            "建議總灌注水量",
            f"{mix_res['total_m3']:.2f} m³",
            f"{vol_res['calibrated_vol_l']:,.0f} 公升（微地形 ×{topo_factor:.2f}）",
        )
        kr1_c2.metric(
            "最佳水肥配比",
            mix_res["medium_short"],
            f"沼液 {mix_res['slurry_m3']:.2f} t ｜ 清水 {mix_res['water_m3']:.2f} t",
        )
        kr2_c1, kr2_c2 = st.columns(2)
        kr2_c1.metric(
            "單次減碳與養分貢獻",
            f"+{mix_res['co2e_total_kg']:.2f} kg CO₂e",
            f"純氮 {mix_res['n_kg']:.2f} kg ｜ 氧化鉀 {mix_res['k2o_kg']:.2f} kg",
        )
        kr2_c2.metric(
            "預估開泵作業時間",
            f"清水 {format_pump_duration(mix_res['water_pump_min'])} / 沼液 {format_pump_duration(mix_res['effective_slurry_pump_min'])}",
            f"混灌後預估 EC {mix_res['mix_ec']:.2f} mS/cm",
        )

        st.caption(f"🔧 求解狀態：`{mix_res['solver_status']}` ｜ 生效約束：**{mix_res['binding_constraint']}**")
        if enforce_infil_1hr_rule and mix_res["slurry_m3"] > 0:
            if mix_res["infil_compliant"]:
                st.success(f"⚖️ **法規 1 小時入滲檢核**：{mix_res['infil_note']}")
            else:
                st.warning(f"⚖️ **法規純沼液入滲上限警示**：{mix_res['infil_note']}")

    st.divider()

    # Safety Alerts + AI Expert Diagnostic Briefing
    al_col, ai_col = st.columns([1.0, 1.25], gap="large")
    with al_col:
        st.subheader("🚨 多維農藝與理化安全預警看板")
        for a in alerts:
            st.markdown(
                f"""
                <div class="alert-card alert-{a['level']}">
                    <b>[{a['category']}] {a['title']}</b><br/>
                    {a['detail']}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with ai_col:
        rule_brief = generate_rule_based_briefing(
            dat=dat,
            stage_cfg=stage_cfg,
            area_fen=area_fen,
            area_m2=area_m2,
            curr_cm=curr_cm,
            target_cm=target_cm,
            soil_ec=soil_ec,
            soil_ph=soil_ph,
            soil_cfg=soil_cfg,
            mix_res=mix_res,
            forecast=forecast_tab1,
            slurry_locked=slurry_locked,
            lock_reasons=lock_reasons,
            is_blind_zone=is_blind_zone,
        )
        if gemini_api_key:
            if st.button("✨ 呼叫即時 Gemini AI 專家深度分析", type="primary"):
                with st.spinner("正在連線 Gemini 產出客製化農藝診斷..."):
                    llm_text = generate_gemini_briefing(gemini_api_key, rule_brief, gemini_model)
                    if llm_text:
                        st.markdown(llm_text)
                        st.divider()
        st.markdown(rule_brief)


# ===========================================================================
# TAB 0: Executive Overview Dashboard (Rendered First Visually Using Live State)
# ===========================================================================
with tab0:
    st.subheader("🏠 案場決策總覽儀表板（Overview）")

    # Determine top traffic-light status banner
    crit_alerts = [a for a in alerts if a["level"] == "CRITICAL"]
    warn_alerts = [a for a in alerts if a["level"] == "WARNING"]
    if crit_alerts:
        exec_cls = "exec-CRITICAL"
        exec_icon = "🚨 緊急警示／強制鎖閥"
        exec_msg = f"偵測到 {len(crit_alerts)} 項高風險警報（{crit_alerts[0]['title']}）— 系統已自動介入防護，請依下方處方執行！"
    elif warn_alerts:
        exec_cls = "exec-WARNING"
        exec_icon = "⚠️ 操作提醒／準備補水"
        exec_msg = f"目前有 {len(warn_alerts)} 項提醒（{warn_alerts[0]['title']}）— 建議依下方配水與開泵分鐘數排程作業。"
    else:
        exec_cls = "exec-SAFE"
        exec_icon = "✅ 全案場水質與水位正常"
        exec_msg = f"當前處於「{stage_cfg['name']}」，EC/pH 皆落於安全區間，系統持續以 MLR 模型追蹤下次補水時機。"

    st.markdown(
        f"""
        <div class="exec-banner {exec_cls}">
            <b>{exec_icon}</b> ｜ {exec_msg}<br/>
            <span style="font-size:0.88rem; opacity:0.9;">
                當前設定：{active_field} ｜ {soil_cfg['label']} ｜ 面積 {area_fen:.3f} 分地 ({area_m2:,.1f} m²) ｜ DAT = {dat} 天
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 Aligned Executive KPI Cards
    bk_ov = hist_data["baseline_kpis"]
    ok1, ok2, ok3, ok4 = st.columns(4)
    ok1.metric(
        "💧 當前／推估真實水位",
        f"{eff_curr_cm:+.1f} cm",
        f"本期觸發線 {stage_cfg['trigger_cm']:+.1f} cm（{'盲區推估' if is_blind_zone else '實體讀值'}）",
    )
    ok2.metric(
        "⏱️ 下次建議補水時間",
        forecast_tab1["time_to_trigger"].strftime("%m/%d %H:%M"),
        f"約 {forecast_tab1['days_to_trigger']:.1f} 天後｜{mix_res['medium_short']}",
    )
    ok3.metric(
        "🚰 本次補水量與開泵",
        f"{mix_res['total_m3']:.2f} m³",
        f"清水 {format_pump_duration(mix_res['water_pump_min'])} ｜ 沼液 {format_pump_duration(mix_res['effective_slurry_pump_min'])}",
    )
    ok4.metric(
        "🌍 全期節水與減碳實績",
        f"{bk_ov['clean_water_saved_m3'] * scale_factor:,.1f} m³",
        f"節水 {bk_ov['clean_water_saving_pct']:.1f}% ｜ 淨減碳 {bk_ov['net_carbon_offset_kg_co2e'] * scale_factor:,.1f} kg CO₂e",
    )

    st.divider()

    # Side-by-side live overview visuals
    ov_l, ov_r = st.columns([1.0, 1.35], gap="large")
    with ov_l:
        st.plotly_chart(
            plot_soil_water_profile(
                curr_cm=curr_cm,
                target_cm=target_cm,
                trigger_cm=stage_cfg["trigger_cm"],
                is_blind_zone=is_blind_zone,
                virtual_cm=forecast_tab1["virtual_cm"] if is_blind_zone else None,
            ),
            use_container_width=True,
            key="ov_profile_chart",
        )
    with ov_r:
        st.plotly_chart(
            plot_mlr_forecast_curve(now_dt, forecast_tab1, stage_cfg["trigger_cm"]),
            use_container_width=True,
            key="ov_forecast_chart",
        )

    st.markdown("### 🗂️ 五大專業模組即時摘要（點擊上方分頁進入細部操作）")
    s_r1 = st.columns(3)
    s_r1[0].markdown(
        f"""
        <div class="ov-card">
            <h4>💧 分頁 1：AI 動態配水與預警</h4>
            <p><b>處方：</b>{mix_res['ratio_label']}（沼液 {mix_res['slurry_m3']:.2f} t＋清水 {mix_res['water_m3']:.2f} t）<br/>
            <b>狀態：</b>{'🔒 沼液已鎖閥' if slurry_locked else '🟢 允許安全混灌'}｜EC={soil_ec:.2f}、pH={soil_ph:.1f}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s_r1[1].markdown(
        f"""
        <div class="ov-card">
            <h4>📈 分頁 2：全季 MLR 與滾動排程</h4>
            <p><b>精度：</b>全季 R²={mlr_core['r2']:.3f}／獨立驗證 R²={mlr_indep['r2']:.3f}（Max VIF={mlr_core['max_vif']:.2f}）<br/>
            <b>回測：</b>{bt_summary['cycles_count']} 循環 MAE 由 {bt_summary['gas_mae_days']:.2f} 天降至 <b>{bt_summary['mlr_mae_days']:.2f} 天 (-{bt_summary['error_reduction_pct']:.1f}%)</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s_r1[2].markdown(
        f"""
        <div class="ov-card">
            <h4>🌱 分頁 3：多田區土質差異模型</h4>
            <p><b>選定土質：</b>表土 Sy={porosity:.2f}／犁底層 Sy={plowpan_porosity:.2f}<br/>
            <b>實測：</b>已載入全季 9/24–12/21 共 <b>{len(sensor_df):,}</b> 筆（已剔除 {mole_excluded_hrs}h 鼴鼠異常）</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s_r2 = st.columns(3)
    s_r2[0].markdown(
        """
        <div class="ov-card">
            <h4>📉 分頁 4：感測器冗餘與降本</h4>
            <p><b>結論：</b>保留「阿龜電子式水尺＋表土 EC＋太陽能主機」即可維持 99.9% 精度<br/>
            <b>證據：</b>全季土壤濕度 CV 僅 1.9% 鈍化；顧問確認連網 pH 易漂移宜改手持快篩</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s_r2[1].markdown(
        f"""
        <div class="ov-card">
            <h4>📋 分頁 5：彈性 SOP 與水碳戰情室</h4>
            <p><b>本期策略：</b>{stage_cfg['awd_mode']}<br/>
            <b>功能：</b>支援 Qian et al. (2023) 淨 GHG 核算、一鍵匯出當日農務工單與工時節省試算</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s_r2[2].markdown(
        f"""
        <div class="ov-card">
            <h4>🧪 沼液水質與重金屬安全（台宇）</h4>
            <p><b>基準：</b>TN {slurry_tn:.0f} ppm｜K {slurry_k:.0f} ppm｜EC {slurry_ec:.2f} mS/cm<br/>
            <b>重金屬：</b>Cu 0.15 / Zn 1.07 mg/L，連續施灌逾 31 年仍遠低於農地管制標準</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# TAB 2: MLR Drawdown Forecast, Blind-Zone Estimator & Episode Backtest
# ===========================================================================
with tab2:
    st.subheader("📈 多元線性回歸（MLR）水位流失速率模型與下次補水預測")

    # Symmetrical 3 x 2 KPI grid so columns align cleanly without staggering
    ms_r1 = st.columns(3)
    ms_r1[0].metric("AWD 滑動視窗 R²", f"{mlr_core['r2']:.4f}", f"Adj R² = {mlr_core['adj_r2']:.4f} (N={mlr_core['n']})")
    ms_r1[1].metric("嚴格獨立 24h 驗證 R²", f"{mlr_indep['r2']:.4f}", f"RMSE = {mlr_indep['rmse']:.3f} cm/日 (N={mlr_indep['n']})")
    ms_r1[2].metric(
        "補水時間預測誤差降幅",
        f"-{bt_summary['error_reduction_pct']:.1f}%",
        f"MAE {bt_summary['gas_mae_days']:.2f} 天 ➔ {bt_summary['mlr_mae_days']:.2f} 天",
    )
    ms_r2 = st.columns(3)
    ms_r2[0].metric("全樣本速率均方根誤差 RMSE", f"{mlr_core['rmse']:.3f} cm/日", f"平均絕對誤差 MAE = {mlr_core['mae']:.3f} cm/日")
    ms_r2[1].metric("最大共線性指標 Max VIF", f"{mlr_core['max_vif']:.2f}", "遠低於警戒值 5.0（結構穩健）")
    ms_r2[2].metric("整體模型顯著性 F 檢定", f"F = {mlr_core['f_stat']:.1f}", f"p 值 = {mlr_core['f_pval']:.2e}（極高度顯著）")

    c_eq = mlr_core["coefs"]
    st.latex(
        rf"\hat{{r}}\;(\text{{cm/日}}) = {c_eq[0]:+.4f} {c_eq[1]:+.4f}\,H_0 {c_eq[2]:+.4f}\,\text{{EC}}_{{\text{{excess}}}} "
        rf"{c_eq[3]:+.4f}\,\Delta\text{{EC}} {c_eq[4]:+.4f}\,D_{{\text{{FD1082}}}} "
        rf"{c_eq[5]:+.4f}\,F_{{\text{{sub120}}}} {c_eq[6]:+.4f}\,(\text{{Crack}}\times F_{{\text{{sub120}}}})"
    )
    st.caption(
        f"註：本案場採用阿龜微氣候（AgriWeather）電子式水尺（解析度 1 cm、埋深 -10 cm）。全季 9/24–12/21 套用物理清洗管線（自動剔除 {mole_excluded_hrs}h 鼴鼠異常與發現前 48h 漏水緩衝、高水位自動補水持平、颱風、動態低位盲區與 24h 零落差平盤），"
        "並導入「滾動 10 日 EC 基準」自癒 11/23 補土偏移與「土下孔隙（≤12 cm）× 乾裂交互項（Crack×Sub120）」之 1/Sy 躍升規律；"
        f"全季滑動 R²={mlr_core['r2']:.4f}、嚴格獨立 24h 驗證 R² 達 {mlr_indep['r2']:.4f}（RMSE={mlr_indep['rmse']:.3f} cm/日，Max VIF={mlr_core['max_vif']:.2f} < 5）。"
        f"線上前瞻推演則採用零洩漏 5 變數預測模型（不含未來 ΔEC，R²={mlr_pred['r2']:.4f}，15 循環回測誤差降幅 -{bt_summary['error_reduction_pct']:.1f}%）。"
    )

    st.markdown("### 📊 多元線性回歸（MLR）視覺化圖表（擬合散佈、殘差診斷與因子權重）")
    mlr_view_mode = st.radio(
        "選擇欲檢視之回歸模型與樣本集",
        [
            f"全季兩階段診斷 MLR（滑動 24h，N={mlr_core['n']}，R²={mlr_core['r2']:.3f}）",
            f"全季嚴格獨立 24h 驗證（N={mlr_indep['n']}，R²={mlr_indep['r2']:.3f}）",
            f"零洩漏前瞻預測 MLR（不含 ΔEC，N={mlr_pred['n']}，R²={mlr_pred['r2']:.3f}）",
        ],
        horizontal=True,
    )
    if "嚴格獨立" in mlr_view_mode:
        active_mlr_plot = mlr_indep
        active_mlr_sub = "全季嚴格獨立 24h 非重疊樣本"
    elif "零洩漏" in mlr_view_mode:
        active_mlr_plot = mlr_pred
        active_mlr_sub = "零洩漏 5 變數前瞻預測模型"
    else:
        active_mlr_plot = mlr_core
        active_mlr_sub = "全季 10–12 月兩階段 AWD 樣本"

    st.plotly_chart(plot_mlr_diagnostics(active_mlr_plot, active_mlr_sub), use_container_width=True)
    st.plotly_chart(plot_mlr_feature_importance(active_mlr_plot), use_container_width=True)
    st.caption("💡 提示：滑鼠移至任一圖表右上角點擊「📷 相機圖示（Download plot as a png）」，即可直接下載高解析度回歸圖表插入簡報或報告。")

    st.divider()

    # Interactive Two-Stage Next Irrigation Forecast Simulator
    st.markdown("### 🕒 互動式兩階段補水時機預測（表水 MLR ➔ 土下孔隙／盲區接手）")
    fc_left, fc_right = st.columns([1.0, 1.5], gap="large")
    with fc_left:
        start_time_str = st.text_input("基準起算時間 (YYYY-MM-DD HH:MM)", value="2026-12-21 23:00")
        try:
            ref_time = datetime.strptime(start_time_str.strip(), "%Y-%m-%d %H:%M")
        except ValueError:
            ref_time = now_dt
            st.warning("時間格式請輸入 YYYY-MM-DD HH:MM，已暫用目前時間。")

        sim_start_cm = st.number_input("起算時相對土面水位 (cm)", -15.0, 15.0, 8.0, step=0.5)
        sim_trigger_cm = st.number_input("本期目標觸發補水線 (cm)", -14.0, 5.0, float(stage_cfg["trigger_cm"]), step=0.5)
        sim_ec_ex = st.slider("田間 EC 濃縮增量 EC_excess (mS/cm)", 0.0, 0.12, 0.02, step=0.005, format="%.3f")
        sim_crack = st.checkbox("套用曬田後乾裂優勢流狀態 (Crack×Sub120 啟動)", value=True)
        sim_bias = st.slider("近期 24–48h 滾動殘差校正 (cm/日)", -2.0, 3.0, 0.0, step=0.1)

        fc_sim = predict_two_stage_irrigation_timing(
            now_time=ref_time,
            curr_rel_cm=sim_start_cm,
            trigger_cm=sim_trigger_cm,
            mlr_coefs=mlr_pred["coefs"],
            mlr_rmse=mlr_pred["rmse"],
            ec_excess=sim_ec_ex,
            is_fd1082=is_fd1082,
            is_post_crack=1.0 if sim_crack else 0.0,
            soil_cfg=soil_cfg_eff,
            etc_mm_day=stage_cfg["etc_mm_day"],
            rolling_bias_cm_day=sim_bias,
        )

        # Next refill dynamic volume & medium
        next_vol = calculate_water_volume(area_m2, sim_trigger_cm, stage_cfg["target_cm"], topo_factor, porosity, plowpan_porosity)
        next_mix = solve_irrigation_mix(
            next_vol["calibrated_vol_m3"], area_m2, stage_cfg, slurry_locked,
            slurry_tn_ppm=slurry_tn, slurry_k_ppm=slurry_k, slurry_ec=slurry_ec,
            force_pure_slurry=force_pure_slurry,
            pump_water_m3_hr=pump_water_m3_hr, pump_slurry_m3_hr=pump_slurry_m3_hr,
            enforce_infil_1hr_rule=enforce_infil_1hr_rule, max_infil_hr=max_infil_hr,
            min_mix_water_pct=min_mix_water_pct, curr_cm=sim_trigger_cm,
            soil_cfg=soil_cfg_eff, topo_factor=topo_factor,
        )

        st.success(
            f"**建議進場補水時間**：`{fc_sim['time_to_trigger'].strftime('%Y/%m/%d %H:%M')}`\n\n"
            f"- 倒數約 **{fc_sim['days_to_trigger']:.2f} 天**（信賴區間 `{fc_sim['days_to_trigger_early']:.1f}–{fc_sim['days_to_trigger_late']:.1f}` 天）\n"
            f"- 建議介質：**{next_mix['medium_short']}**（隨生育期與安全防護罩動態連動！）\n"
            f"- 預估補水量：**{next_mix['total_m3']:.2f} m³**（清水 {format_pump_duration(next_mix['water_pump_min'])} / 沼液 {format_pump_duration(next_mix['effective_slurry_pump_min'])}）"
        )

    with fc_right:
        m1, m2, m3 = st.columns(3)
        m1.metric("明水退盡 (0.0 cm)", fc_sim["time_to_zero"].strftime("%m/%d %H:%M"), f"約 {fc_sim['days_to_zero']:.1f} 天｜表水 {fc_sim['surface_rate_cm_day']:.2f} cm/日")
        m2.metric(f"建議補水 ({sim_trigger_cm:+.1f} cm)", fc_sim["time_to_trigger"].strftime("%m/%d %H:%M"), f"土下孔隙 {fc_sim['subsurface_rate_cm_day']:.2f} cm/日")
        m3.metric("Safe AWD 紅線 (-15 cm)", fc_sim["time_to_redline"].strftime("%m/%d %H:%M"), f"最遲上限 {fc_sim['days_to_redline']:.1f} 天")
        st.plotly_chart(plot_mlr_forecast_curve(ref_time, fc_sim, sim_trigger_cm), use_container_width=True)

    st.divider()

    # Consultant Request #8: Rolling Multi-Cycle Irrigation & Slurry Schedule Generator
    st.markdown("### 📅 滾動式未來 14–30 天灌溉與沼液排程建議表（動態調度參考）")
    st.warning(
        "**科學與實務聲明（回應顧問公司排程詢問）**：稻田水位受田間微氣候、降雨與偶發滲漏（如鼴鼠挖洞）影響，"
        "長期排程**不可作為一成不變的死板課表**。本模組以當前實測狀態為起點，串聯「兩階段 MLR 水文消退 ＋ 台南 11 號生育期自動切換 ＋ HiGHS 線性規劃」，"
        "產出未來 14–30 天**滾動式基準排程（Rolling Baseline）**供預排農工與沼液槽車，實務上仍須於每次進場前依即時感測讀值自動重算校正。"
    )
    sch_c1, sch_c2 = st.columns([1.2, 2.0])
    horizon_days = sch_c1.select_slider("排程推演視窗（天）", options=[14, 21, 30], value=21)
    sched_df, sched_md = generate_rolling_schedule(
        now_time=ref_time,
        start_dat=dat,
        curr_rel_cm=sim_start_cm,
        soil_ec=soil_ec,
        soil_ph=soil_ph,
        area_m2=area_m2,
        topo_factor=topo_factor,
        soil_cfg=soil_cfg_eff,
        mlr_pred_coefs=mlr_pred["coefs"],
        mlr_rmse=mlr_pred["rmse"],
        ec_excess=sim_ec_ex,
        is_fd1082=is_fd1082,
        is_post_crack=1.0 if sim_crack else 0.0,
        slurry_tn_ppm=slurry_tn,
        slurry_k_ppm=slurry_k,
        slurry_ec=slurry_ec,
        pump_water_m3_hr=pump_water_m3_hr,
        pump_slurry_m3_hr=pump_slurry_m3_hr,
        enforce_infil_1hr_rule=enforce_infil_1hr_rule,
        max_infil_hr=max_infil_hr,
        min_mix_water_pct=min_mix_water_pct,
        horizon_days=horizon_days,
    )
    if len(sched_df):
        st.dataframe(sched_df, use_container_width=True, hide_index=True)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "📥 下載滾動排程表 (.csv)",
            data=sched_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"AWD_RollingSchedule_{field_short}_{horizon_days}d.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            "📥 下載滾動排程報告 (.md)",
            data=sched_md.encode("utf-8"),
            file_name=f"AWD_RollingSchedule_{field_short}_{horizon_days}d.md",
            mime="text/markdown",
            use_container_width=True,
        )
    else:
        st.info("推演視窗內尚未到達下次觸發水位，或已進入收穫前斷水期。")

    st.divider()

    # Backtest chart full-width, then Coefficient table cleanly below
    st.plotly_chart(plot_episode_backtest(bt_df), use_container_width=True)

    st.markdown("#### 📋 即時 OLS 迴歸係數與共線性檢定表")
    show_pred_opt = st.checkbox("切換檢視「零洩漏 5 變數前瞻預測模型」（不含 ΔEC）", value=False)
    tbl_show = mlr_pred["coef_table"].copy() if show_pred_opt else mlr_core["coef_table"].copy()
    tbl_show["p 值"] = tbl_show["p 值"].apply(lambda x: f"{x:.2e}")
    st.dataframe(tbl_show, use_container_width=True, hide_index=True)

    with st.expander(f"🔍 查看 {bt_summary['cycles_count']} 次全季真實 AWD 循環回測明細（10–12 月，剔除鼴鼠異常）與觸底盲區重建", expanded=True):
        st.markdown(f"##### 1. {bt_summary['cycles_count']} 次全季實測循環回測（原 GAS 定速 3.0 vs. 兩階段 MLR）")
        st.dataframe(bt_df, use_container_width=True, hide_index=True)

        st.markdown("##### 2. 感測器觸底盲區事件自動偵測與分層孔隙虛擬水位推估（實體僅埋深 -10 cm；表土 0~-15 cm ＋ 犁底層 < -15 cm）")
        blind_df = detect_blind_zone_events(
            sensor_df,
            sy_top=porosity,
            sy_pan=plowpan_porosity,
            etc_cm_day=stage_cfg["etc_mm_day"] / 10.0,
        )
        st.dataframe(blind_df, use_container_width=True, hide_index=True)
        st.caption(
            "說明：顧問公司確認兩片田水位計皆以 10 cm 為土面零點且實體僅插至土下 10 cm；"
            "11/23 補土填洞後底限由 50/20 mm 微調至 70/30 mm，系統以動態平線偵測自動辨識盲區並估算土下深度區間。"
        )


# ===========================================================================
# TAB 3: Multi-Field Soil Texture Differentiation Model (Goal 2)
# ===========================================================================
with tab3:
    st.subheader("🌱 土壤質地差異化：台灣六大土質水力模型與雙試驗田實測對比")
    st.info(
        "**方法論銜接說明**：引用唐上恩等 (2023)《農業工程學報 69(3)》表 4 之農試所台灣六大壤土飽和水力傳導度 $K_{s1}$ 作為相對滲透基準，"
        "考量旱作（柑橘噴灌）與水稻田之差異，導入**水田犁底層（plow pan）折減係數**與 IRRI Safe AWD 有效孔隙率 $S_y$，"
        "並結合《農試所 113 年年報》二期作水稻 $ET_c$ 實測（蒸發散 3 成、滲漏 7 成，標準日需水 12–15 mm）與元長實測 CSV 進行線上率定。"
    )

    # Soil library comparison table + interactive comparison
    soil_rows = []
    for k, v in SOIL_TEXTURES.items():
        std_total_loss = stage_cfg["etc_mm_day"] / 10.0 + v["paddy_perc_cm_day"]
        cracked_total_loss = stage_cfg["etc_mm_day"] / 10.0 + v["cracked_perc_cm_day"]
        vol_refill_1fen = calculate_water_volume(FEN_TO_M2, v["safe_awd_trigger_cm"], 5.0, 0.70, v["specific_yield"])["calibrated_vol_m3"]
        days_cycle = (5.0 / std_total_loss) + (abs(v["safe_awd_trigger_cm"]) / ((stage_cfg["etc_mm_day"] / 10.0 + 0.12 * std_total_loss) / v["specific_yield"]))
        soil_rows.append({
            "土壤質地": v["label"],
            "旱作表土 Ks1 (cm/d)": v["ks_upland_cm_day"],
            "水田犁底層滲漏 (cm/d)": v["paddy_perc_cm_day"],
            "乾裂期滲漏 (cm/d)": v["cracked_perc_cm_day"],
            "表土 / 犁底層孔隙率 Sy": f"{v['specific_yield']:.2f} / {v.get('plowpan_yield', 0.07):.2f}",
            "建議落乾門檻 (cm)": v["safe_awd_trigger_cm"],
            "穩態推估補水期距 (天)": round(days_cycle, 1),
            "1 分地單次補水量 (m³)": round(vol_refill_1fen, 1),
        })
    soil_df = pd.DataFrame(soil_rows)
    st.dataframe(soil_df, use_container_width=True, hide_index=True)

    st.divider()

    # Real field comparison: FD-1081 vs FD-1082 across Full Season (Sep Flooded -> Oct-Dec AWD)
    st.markdown("### 🛰️ 元長雙試驗田全季實測對比：`FD-1081` vs. `FD-1082`（9 月慣行淹水 ➔ 10–12 月 AWD）")
    regime_rows = []
    for fname in ["FD-1081", "FD-1082"]:
        sep_w = all_win24[(all_win24["Field"] == fname) & (all_win24["StartTime"] < pd.Timestamp("2026-10-02"))]
        ponded_w = awd_win24[(awd_win24["Field"] == fname) & (awd_win24["FracSub120"] < 0.2)]
        sub_w = awd_win24[(awd_win24["Field"] == fname) & (awd_win24["FracSub120"] >= 0.5)]
        regime_rows.append({
            "試驗田區": fname,
            "9 月傳統淹水均速 (cm/日)": f"{sep_w['Rate_cmDay'].mean():.2f} (n={len(sep_w)})" if len(sep_w) else "—",
            "10–12 月表水湛水段 (>12cm)": f"{ponded_w['Rate_cmDay'].mean():.2f} cm/日 (n={len(ponded_w)})" if len(ponded_w) else "—",
            "10–12 月土下孔隙段 (≤12cm)": f"{sub_w['Rate_cmDay'].mean():.2f} cm/日 (n={len(sub_w)})" if len(sub_w) else "—",
            "農試所 113 年報標準水田對照": "1.20–1.50 cm/日 (3成 ET + 7成滲漏)",
            "現地土質與感測特性": "偏壤土／保水較佳（埋深 -10 cm；11/23 補土後底限 50→70 mm）" if fname == "FD-1081" else "偏砂質壤土／滲漏較快（埋深 -10 cm；11/23 補土後底限 20→30 mm）",
        })
    st.dataframe(pd.DataFrame(regime_rows), use_container_width=True, hide_index=True)

    st.plotly_chart(plot_field_comparison_timeseries(sensor_df), use_container_width=True)


# ===========================================================================
# TAB 4: Sensor Redundancy Audit & Cost-Reduction Planner (Goal 3)
# ===========================================================================
with tab4:
    st.subheader("📉 數據驅動感測器冗餘分析與降本規劃")

    ablation_df = run_ablation_study(awd_win24)
    cv_df = compute_sensor_cv_audit(sensor_df)

    # Full-width ablation chart + full-width CV audit table so neither chart labels nor table columns clip!
    st.plotly_chart(plot_ablation_bar(ablation_df), use_container_width=True)

    st.markdown("#### 🔬 全季 10–12 月 AWD 各感測欄位變異係數 (CV%) 與水位相關性實測稽核（已剔除鼴鼠與颱風異常）")
    st.dataframe(cv_df, use_container_width=True, hide_index=True)
    st.warning(
        "**全季三個月關鍵證據（阿龜微氣候電子式水尺 1 cm 精度＋物理清洗）**：`土壤濕度 (SoilMoist)` 在整個 10–12 月劇烈乾濕循環期間變異係數僅 **1.9%**（鎖死於 34–38%），"
        "移除後模型 $\\text{Adj }R^2$ 反而微升；`埋設式 pH` 則獲顧問公司實務確認易漂移失真（8.1–9.4 未影響稻作）。反觀移除 `EC` 後全季 $\\text{Adj }R^2$ 立即崩跌 **-0.087**！"
    )
    with st.expander("📖 白話指標判讀指南：這些統計數字代表什麼？為什麼這樣決定留刪？", expanded=False):
        st.markdown(
            """
            - **變異係數 CV (%)**：衡量感測器數值「有沒有在動」。數值越接近 0%，代表這顆感測器在水田裡幾乎像卡死一樣不會變化（全季三個月下來土壤濕度 CV 僅 1.9%，水位反覆掉 15 公分它卻只停在 34–38%，買了也測不出落乾進度）。
            - **相關係數 r（範圍 -1 到 +1）**：看這顆感測器跟「田間水位變化」有沒有連動。**EC 與水位呈顯著負相關**，水位越乾、EC 越濃縮上升，甚至阿龜電子式水尺觸底於 -10 cm 埋深盲區時 EC 還在幫我們監控！
            - **調整後決定係數 Adj R²（0 到 1，越高越準）**：代表「只用留下的感測器，能準確預測多少比例的水位流失變化」。刪掉濕度、pH、土溫後 Adj R² 幾乎零損耗（0.690 → 0.690，保留 99.9% 精度）；但一旦把 **EC** 也刪掉，Adj R² 立刻暴跌到 0.603，證明 **EC 絕對不能刪**。
            - **最大共線性 Max VIF（越低越好，建議 < 5）**：衡量感測器之間是不是「互相重複量同一件事」。全裝時 Max VIF 高達 18.9（嚴重重複花冤枉錢），精簡成「電子式水尺 + EC」後降到 **3.96**，又省錢又穩健！
            """
        )

    st.divider()

    # Interactive Hardware BOM & Soft-Sensor Replacement Calculator (Calibrated to Actual NT$30,000/set Quote!)
    st.markdown("### 💰 實測報價拆解（單組 NT$30,000／2 組共 6 萬元）與軟感測降本試算器")
    st.info(
        "**真實報價基準對齊**：顧問公司實際採購之單套規格為「長距離 Cat.1 太陽能主機＋角鋼＋水尺式水位計＋土壤三合一（溫/濕/EC）＋埋設式 pH 感測器」，"
        "實報 **NT$ 30,000／組（2 組共 NT$ 60,000）**。下方已將實報項目精確拆算至 NT$ 30,000，並將「軟感測免加購之科研儀器（微氣象站／Eh／深層水位井）」獨立並列，讓真實降本與擴場省費一目了然。"
    )
    num_plots = st.slider("規劃部署田區數量（站點數；本案示範場為 2 組）", 1, 20, 2)

    quote_capex_per_plot = 0
    quote_opex_per_plot = 0
    full_research_capex_per_plot = 0
    opt_capex_per_plot = 0
    opt_opex_per_plot = 0

    for idx, item in enumerate(DEFAULT_SENSOR_BOM):
        c1, c2, c3, c4, c5 = st.columns([2.3, 0.9, 1.0, 0.9, 2.2])
        keep = c1.checkbox(
            f"**{item['name']}** (`{item['category']}`)",
            value=item["keep_recommended"],
            key=f"bom_keep_{item['id']}",
        )
        unit_cost = c2.number_input("單價 (NT$)", 0, 100000, int(item["unit_cost_ntd"]), step=500, key=f"bom_c_{idx}")
        maint_cost = c3.number_input("年維護 (NT$)", 0, 20000, int(item["annual_maint_ntd"]), step=200, key=f"bom_m_{idx}")
        c4.caption(f"狀態：{'✅ 保留' if keep else '✂️ 刪減/免購'}")
        c5.caption(f"**替代／依據**：{item['replacement']}")

        full_research_capex_per_plot += unit_cost
        if item.get("in_actual_quote", True):
            quote_capex_per_plot += unit_cost
            quote_opex_per_plot += maint_cost
        if keep:
            opt_capex_per_plot += unit_cost
            opt_opex_per_plot += maint_cost

    # Add shared 1x handheld pH meter (NT$1,500) if inline pH is removed
    inline_ph_kept = st.session_state.get("bom_keep_inline_ph", False)
    shared_handheld_ph = 0 if inline_ph_kept else 1500

    total_quote_capex = quote_capex_per_plot * num_plots
    total_research_capex = full_research_capex_per_plot * num_plots
    total_opt_capex = opt_capex_per_plot * num_plots + shared_handheld_ph
    quote_saved = total_quote_capex - total_opt_capex
    quote_saved_pct = (quote_saved / total_quote_capex * 100.0) if total_quote_capex > 0 else 0.0
    research_saved_pct = ((total_research_capex - total_opt_capex) / total_research_capex * 100.0) if total_research_capex > 0 else 0.0

    total_quote_opex = quote_opex_per_plot * num_plots
    total_opt_opex = opt_opex_per_plot * num_plots
    opex_saved = total_quote_opex - total_opt_opex
    opex_saved_pct = (opex_saved / total_quote_opex * 100.0) if total_quote_opex > 0 else 0.0

    bc1, bc2, bc3, bc4 = st.columns(4)
    bc1.metric("現有實報建置成本", f"NT$ {total_quote_capex:,.0f}", f"實報單組 NT$ {quote_capex_per_plot:,.0f}（{num_plots} 組）")
    bc2.metric("精簡核心建置成本", f"NT$ {total_opt_capex:,.0f}", f"含全場共用手持 pH 計 NT$ {shared_handheld_ph:,}")
    bc3.metric("較現有報價直接節省", f"NT$ {quote_saved:,.0f}", f"建置降 -{quote_saved_pct:.1f}%｜較科研全配降 -{research_saved_pct:.1f}%")
    bc4.metric("每年校正維護費節省", f"NT$ {opex_saved:,.0f}/年", f"維護費大降 -{opex_saved_pct:.1f}%（免埋設 pH 耗材）")


# ===========================================================================
# TAB 5: Customizable Field SOP & Integrated Water-Carbon War Room (Goal 5 + GAS Tab 2)
# ===========================================================================
with tab5:
    st.subheader("📋 水碳實測戰情室（09/02–12/21）與彈性田間標準 SOP")

    # Top dynamic schedule warning banner (Fixes GAS Quirk #1!)
    st.info(
        f"🔔 **下次排程預警（動態連動）**：依據選定尺度 `{area_fen:.3f} 分地 ({area_m2:,.1f} m²)` 與 **{stage_cfg['name']}**，"
        f"預估下次進場補水為 **{forecast_tab1['time_to_trigger'].strftime('%Y/%m/%d %H:%M')}**，"
        f"建議執行 **{mix_res['medium_short']}** 補水，預估需水量 **{mix_res['total_m3']:.2f} m³**。"
    )

    # 4 Scaled KPI cards (synced to global area_m2)
    bk = hist_data["baseline_kpis"]
    wk1, wk2, wk3, wk4 = st.columns(4)
    wk1.metric(
        "原生潔淨水累積節水量",
        f"{bk['clean_water_saved_m3'] * scale_factor:,.2f} m³",
        f"節水 {bk['clean_water_saving_pct']:.1f}%｜不含鼴鼠 {bk.get('clean_water_saving_ex_mole_pct', 37.4):.1f}%",
    )
    wk2.metric(
        "全期沼液資源化去化量",
        f"{bk['slurry_utilized_tons'] * scale_factor:,.2f} 公噸",
        f"{bk['slurry_applications_count']} 次施灌（09/02–11/17）",
    )
    wk3.metric(
        "累積替代化學氮 / 鉀肥",
        f"{bk['chem_n_replaced_kg'] * scale_factor:,.2f} / {bk['chem_k2o_replaced_kg'] * scale_factor:,.2f} kg",
        "純氮 (TN) / 氧化鉀 (K₂O)",
    )
    wk4.metric(
        f"累積淨減碳 ({hist_data['site_meta']['carbon_methodology']})",
        f"{bk['net_carbon_offset_kg_co2e'] * scale_factor:,.2f} kg CO₂e",
        "CH₄ 抑制 + 節電 + 化肥替代",
    )

    # Scientific GHG Balance Module based on Qian et al. (2023), Nature Reviews Earth & Environment
    with st.expander("🌍 溫室氣體淨減排深度核算（依據 Qian et al., 2023 Nature Reviews Earth & Environment）", expanded=True):
        st.caption(
            "引用 Qian et al. (2023) 全球稻田溫室氣體綜論（IPCC AR6 GWP100：CH₄=27.2、N₂O=273）："
            "全面計入「AWD 多次落乾抑甲烷 (-53%～-64%)」、「已厭氧發酵沼液 vs. 未發酵生糞 (+15% vs +60%)」"
            "與「AWD 誘發 N₂O 排放因子由 0.3% 升至 0.5% 之折減扣除」，呈現最嚴謹之淨減碳帳本。"
        )
        gc1, gc2, gc3 = st.columns(3)
        ghg_drain = gc1.selectbox(
            "灌溉落乾強度 (Qian 2023 Fig.5)",
            ["multi_awd", "multi_awd_opt", "single_drain"],
            format_func=lambda k: {
                "multi_awd": "多次 AWD 落乾（保守均值 -53% CH₄）",
                "multi_awd_opt": "多次 AWD 最佳化（-64% CH₄）",
                "single_drain": "單次中期曬田（-33% CH₄）",
            }[k],
        )
        ghg_org = gc2.selectbox(
            "有機質來源型態",
            ["digested_slurry", "none", "raw_manure"],
            format_func=lambda k: {
                "digested_slurry": "已厭氧發酵沼液（殘餘有機碳低，+15%）",
                "none": "純清水／無有機肥基準 (+0%)",
                "raw_manure": "未發酵生畜糞對照（高甲烷刺激，+60%）",
            }[k],
        )
        ghg_straw_removed = gc3.checkbox("稻稈移出／旱作期翻耕（避免淹水期再增 +92% CH₄）", value=True)

        ghg_res = calculate_seasonal_ghg_qian2023(
            area_m2=area_m2,
            total_n_applied_kg=bk["chem_n_replaced_kg"] * scale_factor + 80.0 * area_ha,
            clean_water_saved_m3=bk["clean_water_saved_m3"] * scale_factor,
            chem_n_replaced_kg=bk["chem_n_replaced_kg"] * scale_factor,
            chem_k2o_replaced_kg=bk["chem_k2o_replaced_kg"] * scale_factor,
            drainage_regime=ghg_drain,
            organic_mode=ghg_org,
            soil_ph=soil_ph,
            straw_removed=ghg_straw_removed,
        )
        gr1, gr2, gr3, gr4 = st.columns(4)
        gr1.metric("慣行淹水基準排碳", f"{ghg_res['cf_total_co2e']:,.1f} kg CO₂e", f"CH₄ 佔 {ghg_res['cf_ch4_co2e']/max(1e-6, ghg_res['cf_total_co2e'])*100:.0f}%")
        gr2.metric("AWD 直接抑制 CH₄", f"-{ghg_res['ch4_saved_co2e']:,.1f} kg CO₂e", f"直接淨減排率 {ghg_res['direct_reduction_pct']:.1f}%")
        gr3.metric("扣除 N₂O 權衡增量", f"+{ghg_res['n2o_penalty_co2e']:,.2f} kg CO₂e", "IPCC EF 0.3% ➔ 0.5%（已扣抵）")
        gr4.metric("全生命週期淨減碳量", f"{ghg_res['total_net_saved_co2e']:,.1f} kg CO₂e", f"含化肥替代 {ghg_res['fert_saved_co2e']:.1f} ＋節電 {ghg_res['pump_saved_co2e']:.1f}")
        if ghg_org == "raw_manure":
            st.error("⚠️ 依 Qian et al. (2023)：施用未發酵生畜糞會使稻田 CH₄ 暴增約 +60%，顯著抵銷 AWD 減碳效益；這正是本案採用「厭氧發酵沼液＋AWD 落乾」雙重協同減排的關鍵科學依據！")
        else:
            st.success("✅ 依 Qian et al. (2023) 指出，只要避免在高土壤有效氮時立刻深曬（本系統已於曬田期鎖死沼液），AWD 抑制 CH₄ 的減碳效益將遠遠大於微幅 N₂O 增量！")

    # Interactive Multi-Axis Trend Chart
    trend_df = pd.DataFrame(hist_data["daily_trend"])
    st.plotly_chart(plot_war_room_trend(trend_df), use_container_width=True)

    # Scaled 10-Row Operation Log Table (Fixes GAS Quirk #2: ALL numbers & remarks scale dynamically!)
    st.markdown(f"#### 📑 全期沼液施灌與 AWD 補水實測明細表（09/02–12/21，已依 `{area_fen:.3f} 分地 / {area_ha:.4f} 公頃` 全面等比換算）")
    op_rows = []
    for op in hist_data["operations"]:
        vol_s = op["total_vol_m3"] * scale_factor
        slurry_s = op["slurry_t"] * scale_factor
        water_s = op["water_t"] * scale_factor
        n_kg_s = slurry_s * (op["tn_ppm"] / 1000.0)
        k2o_kg_s = slurry_s * (op["k_ppm"] / 1000.0) * 1.2046
        if slurry_s > 0 and water_s > 0:
            med_txt = f"沼液 {slurry_s:,.2f} t + 清水 {water_s:,.2f} t"
        elif slurry_s > 0:
            med_txt = f"純沼液 {slurry_s:,.2f} t"
        else:
            med_txt = f"純清水 {water_s:,.2f} t"
        note_scaled = op["note_template"].format(
            n_kg=n_kg_s, k2o_kg=k2o_kg_s, vol_m3=vol_s, vol_l=vol_s * 1000.0
        )
        op_rows.append({
            "日期": op["date"],
            "DAT": op["dat"],
            "操作類型": op["op_type"],
            "水位變動 (相對土面)": op["water_change"],
            "核算／實測水量 (m³)": round(vol_s, 2),
            "介質配比（已依面積換算）": med_txt,
            "農藝與水文備註（已同步換算）": note_scaled,
        })
    st.dataframe(pd.DataFrame(op_rows), use_container_width=True, hide_index=True)

    st.divider()

    # Customizable SOP & Farmer Labor-Savings Module
    sop_col, labor_col = st.columns([1.25, 1.0], gap="large")
    with sop_col:
        st.markdown(f"### ✅ 本期彈性田間作業標準 SOP（{stage_cfg['name']}）")
        for i, step in enumerate(stage_cfg["sop_actions"]):
            st.checkbox(step, value=False, key=f"sop_chk_{stage_cfg['key']}_{i}")

        custom_notes = st.text_area(
            "現場田野特殊情況備註（將自動寫入匯出工單）",
            placeholder="例如：北側田埂昨日發現些微滲水已補土；預計今日 17:30 開泵進水。",
            height=80,
        )

        work_order_md = generate_daily_work_order_md(
            site_name=hist_data["site_meta"]["site_name"],
            field_label=active_field,
            dat=dat,
            stage_cfg=stage_cfg,
            area_fen=area_fen,
            area_m2=area_m2,
            curr_cm=curr_cm,
            target_cm=target_cm,
            soil_ec=soil_ec,
            soil_ph=soil_ph,
            mix_res=mix_res,
            forecast=forecast_tab1,
            custom_notes=custom_notes,
        )
        st.download_button(
            label="📥 一鍵匯出當日農務作業工單 (.md)",
            data=work_order_md.encode("utf-8"),
            file_name=f"AWD_WorkOrder_{field_short}_DAT{dat}.md",
            mime="text/markdown",
            type="primary",
            use_container_width=True,
        )

        with st.expander("🚨 異常情境緊急處置速查卡（E1–E6，含鼴鼠急漏異常）", expanded=False):
            for ep in EMERGENCY_PROTOCOLS:
                st.markdown(
                    f"""
                    <div class="alert-card alert-{ep['severity']}">
                        <b>[{ep['code']}] 觸發條件：{ep['trigger']}</b><br/>
                        標準處置：{ep['action']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with labor_col:
        st.markdown("### ⏱️ 農民巡田工時與人力節省試算（可依實際調整）")
        st.caption("依據農業部二期作水稻灌溉管理工時基準，比較傳統巡田淹灌 vs. 導入智慧 AWD＋標準 SOP。")
        season_weeks = st.slider("單期作灌溉管理週數（週）", 8, 16, 12)
        conv_visits_wk = st.number_input("慣行農法每週巡田開關水次數", 1.0, 14.0, 5.0, step=0.5)
        smart_visits_wk = st.number_input("智慧 AWD＋SOP 每週巡田次數", 0.5, 7.0, 1.5, step=0.5)
        mins_per_visit = st.number_input("單次巡田＋操作閥門平均耗時 (分鐘)", 10, 120, 35, step=5)
        hourly_wage = st.number_input("農務人工換算時薪 (NT$/hr)", 180, 600, 250, step=10)

        conv_hrs = season_weeks * conv_visits_wk * (mins_per_visit / 60.0)
        smart_hrs = season_weeks * smart_visits_wk * (mins_per_visit / 60.0)
        saved_hrs = max(0.0, conv_hrs - smart_hrs)
        saved_pct = (saved_hrs / conv_hrs * 100.0) if conv_hrs > 0 else 0.0
        saved_ntd = saved_hrs * hourly_wage

        lc1, lc2 = st.columns(2)
        lc1.metric("慣行單期巡田總工時", f"{conv_hrs:.1f} 小時")
        lc2.metric("智慧 SOP 單期工時", f"{smart_hrs:.1f} 小時", f"-{saved_pct:.1f}% 人力")

        lc3, lc4 = st.columns(2)
        lc3.metric("每期淨節省人力", f"{saved_hrs:.1f} 小時/期", f"全年兩期省 {saved_hrs*2:.1f} 小時")
        lc4.metric("等效人力成本節省", f"NT$ {saved_ntd:,.0f}/期", f"全年 NT$ {saved_ntd*2:,.0f}")
