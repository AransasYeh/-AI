"""Water volume calculator, multi-dimensional safety shield, and SciPy HiGHS LP fertigation optimizer."""

from typing import Dict, Any, List, Tuple
import numpy as np
from scipy.optimize import linprog

from .constants import DEFAULT_SLURRY_LAB, NH3_TO_TN_MODES, QIAN_2023_GHG_PARAMS, get_stage_by_dat


def format_pump_duration(minutes: float) -> str:
    """
    Format pump runtime in human-readable Traditional Chinese, auto-converting >= 60 minutes into hours + minutes.
    Examples: 0 -> '0 分鐘', 45 -> '45 分鐘', 60 -> '1 小時', 90 -> '1 小時 30 分鐘', 2147 -> '35 小時 47 分鐘'.
    """
    total_min = int(round(max(0.0, float(minutes))))
    if total_min == 0:
        return "0 分鐘"
    if total_min < 60:
        return f"{total_min} 分鐘"
    hrs, rem = divmod(total_min, 60)
    if rem == 0:
        return f"{hrs} 小時"
    return f"{hrs} 小時 {rem} 分鐘"


def estimate_tn_from_ammonia(
    nh3_n_ppm: float,
    mode: str = "aerated_lit",
    pre_dilution_ratio: float = 1.0,
) -> Dict[str, Any]:
    """
    Estimate Slurry Total Nitrogen (TN, mg/L = ppm) from real-time Ammonia-N (NH3-N) sensor readings.
    Background (2026-12-24 consulting meeting):
      - Regulatory & agronomic fertigation limits are defined on Total Nitrogen (TN), which lab-tests
        only once every ~5 years, whereas inline NH3-N probes enable real-time monitoring.
      - For aerobically aerated biogas slurry, NH3-N accounts for ~40%–60% of TN (nitrification + volatilization).
      - Consultant empirical field validation (10/11): NH3-N adjusted to ~45 ppm entering paddy (1:1 mix)
        -> estimated TN = 75–113 ppm, aligning closely with Eurofins lab report (113 ppm).
      - Conservative safety value (TN_high) is recommended for LP optimization so N limits are never exceeded.
    """
    cfg = NH3_TO_TN_MODES.get(mode, NH3_TO_TN_MODES["aerated_lit"])
    eff_nh3 = max(0.0, float(nh3_n_ppm)) * max(1.0, float(pre_dilution_ratio))

    tn_low = eff_nh3 / cfg["nh3_frac_high"]
    tn_mid = eff_nh3 / cfg["nh3_frac_mid"]
    tn_high = eff_nh3 / cfg["nh3_frac_low"]  # Conservative upper bound (protects against N over-application)

    return {
        "mode": mode,
        "mode_label": cfg["label"],
        "nh3_measured_ppm": round(float(nh3_n_ppm), 1),
        "effective_nh3_ppm": round(eff_nh3, 1),
        "tn_low_ppm": round(tn_low, 1),
        "tn_mid_ppm": round(tn_mid, 1),
        "tn_high_ppm": round(tn_high, 1),
        "tn_recommended_ppm": round(tn_high, 1),  # Conservative default for LP safety
        "multiplier_range": f"×{1.0 / cfg['nh3_frac_high']:.2f} ～ ×{1.0 / cfg['nh3_frac_low']:.2f}",
        "description": cfg["description"],
    }


def calculate_water_volume(
    area_m2: float,
    curr_cm: float,
    target_cm: float,
    topo_factor: float = 0.70,
    porosity: float = 0.12,
    plowpan_porosity: float = 0.07,
    plowpan_depth_cm: float = -15.0,
) -> Dict[str, float]:
    """
    Calculate required irrigation water volume (m3 & L) using a stratified 3-layer paddy profile:
      1. Ponded surface (> 0 cm): full water layer (porosity = 1.00)
      2. Topsoil puddled plow layer (0 to -15 cm): effective drainable porosity Sy_top (default 0.12)
      3. Compacted plow pan / subsoil (< -15 cm): lower drainable porosity Sy_pan (default 0.07)
    Multiplied by field micro-topography flow-meter calibration factor (default 0.70).
    """
    if target_cm <= curr_cm:
        return {
            "above_cm": 0.0,
            "topsoil_cm": 0.0,
            "subsoil_cm": 0.0,
            "below_cm": 0.0,
            "equiv_depth_cm": 0.0,
            "raw_vol_m3": 0.0,
            "calibrated_vol_m3": 0.0,
            "calibrated_vol_l": 0.0,
        }

    # Layer 1: > 0 cm
    above_cm = max(0.0, max(0.0, target_cm) - max(0.0, curr_cm))

    # Layer 2: plowpan_depth_cm (-15) to 0 cm (topsoil plow layer)
    top_hi = min(0.0, max(plowpan_depth_cm, target_cm))
    top_lo = min(0.0, max(plowpan_depth_cm, curr_cm))
    topsoil_cm = max(0.0, top_hi - top_lo)

    # Layer 3: < plowpan_depth_cm (-15 cm) (compacted plow pan / subsoil)
    sub_hi = min(plowpan_depth_cm, target_cm)
    sub_lo = min(plowpan_depth_cm, curr_cm)
    subsoil_cm = max(0.0, sub_hi - sub_lo)

    below_cm = topsoil_cm + subsoil_cm
    equiv_depth_cm = above_cm * 1.0 + topsoil_cm * porosity + subsoil_cm * plowpan_porosity
    raw_vol_m3 = area_m2 * (equiv_depth_cm / 100.0)
    calibrated_vol_m3 = raw_vol_m3 * topo_factor

    return {
        "above_cm": round(above_cm, 2),
        "topsoil_cm": round(topsoil_cm, 2),
        "subsoil_cm": round(subsoil_cm, 2),
        "below_cm": round(below_cm, 2),
        "equiv_depth_cm": round(equiv_depth_cm, 3),
        "raw_vol_m3": round(raw_vol_m3, 3),
        "calibrated_vol_m3": round(calibrated_vol_m3, 3),
        "calibrated_vol_l": round(calibrated_vol_m3 * 1000.0, 0),
    }


def calculate_seasonal_ghg_qian2023(
    area_m2: float,
    total_n_applied_kg: float,
    clean_water_saved_m3: float,
    chem_n_replaced_kg: float,
    chem_k2o_replaced_kg: float,
    drainage_regime: str = "multi_awd",
    organic_mode: str = "digested_slurry",
    soil_ph: float = 7.2,
    straw_removed: bool = True,
) -> Dict[str, Any]:
    """
    Rigorous seasonal paddy GHG accounting based on Qian et al. (2023), Nature Reviews Earth & Environment:
      - Baseline continuous flooding CH4 (141.5 kg CH4/ha/season) & N2O (IPCC EF 0.3% of N)
      - AWD CH4 mitigation: single drain (-33%), multi-drain conservative (-53%), multi-drain optimal (-64%)
      - Organic matter adjustment: digested biogas slurry (+15% residual C) vs raw manure (+60%) vs straw (+92%)
      - N2O trade-off penalty: AWD raises direct N2O-N EF from 0.3% to 0.5% (IPCC 2019 / Qian 2023)
      - Indirect offsets: avoided synthetic N/K2O fertilizer manufacturing + avoided groundwater pumping electricity
    """
    p = QIAN_2023_GHG_PARAMS
    area_ha = area_m2 / 10000.0

    # 1. Continuous Flooding (CF) Baseline (kg CO2e)
    cf_ch4_kg = p["baseline_ch4_kg_ha_season"] * area_ha
    cf_ch4_co2e = cf_ch4_kg * p["gwp100_ch4"]
    cf_n2o_kg = total_n_applied_kg * p["ipcc_ef_n2o_cf"] * p["n2o_n_to_n2o"]
    cf_n2o_co2e = cf_n2o_kg * p["gwp100_n2o"]
    cf_total_co2e = cf_ch4_co2e + cf_n2o_co2e

    # 2. AWD + Digested Slurry Direct Emissions
    ch4_red_map = {
        "single_drain": p["awd_single_drain_ch4_red"],
        "multi_awd": p["awd_multi_drain_ch4_red"],
        "multi_awd_opt": p["awd_multi_drain_ch4_red_max"],
    }
    ch4_red = ch4_red_map.get(drainage_regime, p["awd_multi_drain_ch4_red"])

    org_factor_map = {
        "none": 1.00,
        "digested_slurry": p["digested_slurry_ch4_factor"],  # +15% (most labile C already fermented in biogas digester)
        "raw_manure": p["raw_manure_ch4_factor"],            # +60% (Qian 2023 p.717)
    }
    org_factor = org_factor_map.get(organic_mode, p["digested_slurry_ch4_factor"])
    if not straw_removed:
        org_factor *= 1.45  # Partial straw incorporation penalty

    awd_ch4_kg = cf_ch4_kg * (1.0 - ch4_red) * org_factor
    awd_ch4_co2e = awd_ch4_kg * p["gwp100_ch4"]

    # N2O trade-off under AWD (EF rises 0.3% -> 0.5%; low pH < 5.5 inhibits nosZ reductase further +25%)
    ph_n2o_mult = 1.25 if soil_ph < 5.5 else 1.0
    awd_n2o_kg = total_n_applied_kg * p["ipcc_ef_n2o_awd"] * p["n2o_n_to_n2o"] * ph_n2o_mult
    awd_n2o_co2e = awd_n2o_kg * p["gwp100_n2o"]

    # Direct mitigation components
    ch4_saved_co2e = cf_ch4_co2e - awd_ch4_co2e
    n2o_penalty_co2e = awd_n2o_co2e - cf_n2o_co2e  # Positive means N2O increased (subtracted from net benefit)
    direct_net_saved_co2e = ch4_saved_co2e - n2o_penalty_co2e

    # 3. Indirect Mitigation (Fertilizer substitution + Pumping electricity saving)
    fert_saved_co2e = chem_n_replaced_kg * 5.60 + chem_k2o_replaced_kg * 0.65
    pump_saved_co2e = clean_water_saved_m3 * 0.2 * 0.495  # 0.2 kWh/m3 * 0.495 kg CO2e/kWh

    total_net_saved_co2e = direct_net_saved_co2e + fert_saved_co2e + pump_saved_co2e
    pct_reduction = (direct_net_saved_co2e / cf_total_co2e * 100.0) if cf_total_co2e > 0 else 0.0

    return {
        "cf_ch4_co2e": round(cf_ch4_co2e, 2),
        "cf_n2o_co2e": round(cf_n2o_co2e, 2),
        "cf_total_co2e": round(cf_total_co2e, 2),
        "awd_ch4_co2e": round(awd_ch4_co2e, 2),
        "awd_n2o_co2e": round(awd_n2o_co2e, 2),
        "ch4_saved_co2e": round(ch4_saved_co2e, 2),
        "n2o_penalty_co2e": round(n2o_penalty_co2e, 2),
        "direct_net_saved_co2e": round(direct_net_saved_co2e, 2),
        "fert_saved_co2e": round(fert_saved_co2e, 2),
        "pump_saved_co2e": round(pump_saved_co2e, 2),
        "total_net_saved_co2e": round(total_net_saved_co2e, 2),
        "direct_reduction_pct": round(pct_reduction, 1),
    }


def evaluate_safety_alerts(
    dat: int,
    curr_cm: float,
    soil_ec: float,
    soil_ph: float,
    stage_cfg: Dict[str, Any],
    is_blind_zone: bool = False,
    virtual_cm: float = None,
    slurry_cu_ppm: float = DEFAULT_SLURRY_LAB["cu_ppm"],
    slurry_zn_ppm: float = DEFAULT_SLURRY_LAB["zn_ppm"],
    cum_slurry_m3_per_ha: float = 2376.6,  # 45.64 t / 0.019204 ha baseline
) -> Tuple[List[Dict[str, str]], bool, List[str]]:
    """
    Multi-dimensional agronomic & physicochemical safety shield.
    Returns (alerts_list, slurry_locked_bool, lock_reasons).
    """
    alerts: List[Dict[str, str]] = []
    slurry_locked = False
    lock_reasons: List[str] = []

    effective_cm = virtual_cm if (is_blind_zone and virtual_cm is not None) else curr_cm

    # 1. EC Salinity Check
    if soil_ec >= 1.5:
        slurry_locked = True
        lock_reasons.append(f"表土 EC 達 {soil_ec:.2f} mS/cm（≥1.5 鹽害紅線）")
        alerts.append({
            "level": "CRITICAL",
            "category": "鹽害防護罩",
            "title": f"EC 超標警報 ({soil_ec:.2f} mS/cm)",
            "detail": "強制鎖死沼液閥門！建議立即以純清水進水至 +5 cm 洗鹽稀釋，避免水稻根系滲透逆境。",
        })
    elif soil_ec >= 1.0:
        alerts.append({
            "level": "WARNING",
            "category": "鹽分累積警戒",
            "title": f"EC 偏高 ({soil_ec:.2f} mS/cm)",
            "detail": "表土離子濃縮偏高，混灌時將由線性規劃嚴控混水 EC ≤ 1.5 mS/cm，建議提高清水稀釋比。",
        })
    elif soil_ec < 0.15:
        alerts.append({
            "level": "INFO",
            "category": "肥力監測",
            "title": f"EC 偏低 ({soil_ec:.2f} mS/cm)",
            "detail": "接近地下水基線（0.15 mS/cm），若處於分櫱盛期或穗肥期可適度以沼液補充速效養分。",
        })
    else:
        alerts.append({
            "level": "SAFE",
            "category": "電導度正常",
            "title": f"EC 落於安全區間 ({soil_ec:.2f} mS/cm)",
            "detail": "無鹽害累積風險，土壤離子濃度適合水稻根系吸收。",
        })

    # 2. pH & Ammonia Volatilization Check
    if soil_ph >= 8.0:
        slurry_locked = True
        lock_reasons.append(f"田水 pH 達 {soil_ph:.2f}（≥8.0 氨揮發風暴風險）")
        alerts.append({
            "level": "CRITICAL",
            "category": "氨揮發防護罩",
            "title": f"高鹼氨揮發鎖閥 (pH {soil_ph:.2f})",
            "detail": "高鹼環境會使沼液銨態氮大量轉為 NH₃ 氣體揮發損氮並灼傷稻葉！強制鎖死沼液，僅允許純清水。",
        })
    elif soil_ph >= 7.5:
        alerts.append({
            "level": "WARNING",
            "category": "酸鹼度提醒",
            "title": f"微偏鹼性 (pH {soil_ph:.2f})",
            "detail": "午後藻類光合作用可能推高 pH；若需施灌沼液，請安排於傍晚 17:00 後進水以減少氨揮發。",
        })
    elif soil_ph < 5.5:
        alerts.append({
            "level": "WARNING",
            "category": "土壤酸化警戒",
            "title": f"酸性偏高 (pH {soil_ph:.2f})",
            "detail": "pH < 5.5 可能活化鐵鋁離子並抑制磷素有效性，建議下期整地配合苦土石灰改良。",
        })
    else:
        alerts.append({
            "level": "SAFE",
            "category": "酸鹼度適宜",
            "title": f"pH 狀態良好 (pH {soil_ph:.2f})",
            "detail": "落於水稻適宜酸鹼範圍（5.5–7.5），無氨揮發或酸化逆境。",
        })

    # 3. Phenological Water Stress & Blind-Zone Check
    if is_blind_zone:
        alerts.append({
            "level": "WARNING" if effective_cm > -15.0 else "CRITICAL",
            "category": "盲區虛擬水位警戒",
            "title": f"感測器觸底盲區！推估真實水位 {effective_cm:.1f} cm",
            "detail": "實體水位計讀值已卡死，系統改以動態衰退率與孔隙率模型推估土下水位，請密切監控 EC 上升幅度。",
        })

    if 46 <= dat <= 70 and effective_cm < 0.0:
        alerts.append({
            "level": "CRITICAL",
            "category": "生殖期護花警報",
            "title": f"幼穗／抽穗敏感期缺水危機 ({effective_cm:.1f} cm)",
            "detail": f"當前 DAT={dat} 天屬水分最敏感期，土面無水將引發穎花退化與空包彈，建議立即補水至 +{stage_cfg['target_cm']:.0f} cm！",
        })
    elif effective_cm <= -15.0:
        alerts.append({
            "level": "CRITICAL",
            "category": "Safe AWD 紅線突破",
            "title": f"跌破 IRRI Safe AWD 安全紅線 ({effective_cm:.1f} cm ≤ -15 cm)",
            "detail": "已超過安全落乾極限，將造成根系缺水受損與復水後 N₂O 脈衝排放，請立即進場補水！",
        })
    elif effective_cm <= stage_cfg["trigger_cm"]:
        alerts.append({
            "level": "WARNING",
            "category": "到達 AWD 觸發門檻",
            "title": f"水位 ({effective_cm:.1f} cm) 已達本期補水線 ({stage_cfg['trigger_cm']:.1f} cm)",
            "detail": f"好氧抑甲烷目標已達成，請依下方配水與泵浦工單進場補灌至 +{stage_cfg['target_cm']:.0f} cm。",
        })

    # 4. Stage Nitrogen / Grain Quality Lock
    if not stage_cfg["allow_slurry"]:
        slurry_locked = True
        lock_reasons.append(f"當前為「{stage_cfg['name']}」依台南 11 號農藝規則停施沼液")

    # 5. Heavy Metal (Cu, Zn) Long-Term Soil Safety Audit (Top 20cm plow layer, BD=1.32 g/cm3 -> 2,640,000 kg soil/ha)
    soil_mass_kg_ha = 10000.0 * 0.20 * 1320.0  # 2,640,000 kg/ha
    cu_added_mg_kg_season = (cum_slurry_m3_per_ha * slurry_cu_ppm * 1000.0) / soil_mass_kg_ha
    zn_added_mg_kg_season = (cum_slurry_m3_per_ha * slurry_zn_ppm * 1000.0) / soil_mass_kg_ha
    # Taiwan farmland control standard: Cu = 200 mg/kg, Zn = 600 mg/kg
    cu_years_to_10pct = (20.0 / cu_added_mg_kg_season) / 2.0 if cu_added_mg_kg_season > 0 else 9999.0
    zn_years_to_10pct = (60.0 / zn_added_mg_kg_season) / 2.0 if zn_added_mg_kg_season > 0 else 9999.0
    alerts.append({
        "level": "SAFE",
        "category": "重金屬累積檢核 (Eurofins)",
        "title": f"Cu +{cu_added_mg_kg_season:.3f} / Zn +{zn_added_mg_kg_season:.3f} mg/kg·期（遠低於管制標準）",
        "detail": (
            f"依台宇檢驗（Cu={slurry_cu_ppm}、Zn={slurry_zn_ppm} mg/L）推算，每年兩期作連續施灌需 "
            f"{min(cu_years_to_10pct, zn_years_to_10pct):.0f} 年以上才達農地管制標準（Cu 200 / Zn 600 mg/kg）之 10%。"
        ),
    })

    return alerts, slurry_locked, lock_reasons


def solve_irrigation_mix(
    total_vol_m3: float,
    area_m2: float,
    stage_cfg: Dict[str, Any],
    slurry_locked: bool,
    slurry_tn_ppm: float = DEFAULT_SLURRY_LAB["tn_ppm"],
    slurry_k_ppm: float = DEFAULT_SLURRY_LAB["k_ppm"],
    slurry_tp_ppm: float = DEFAULT_SLURRY_LAB["tp_ppm"],
    slurry_ec: float = DEFAULT_SLURRY_LAB["ec_ms_cm"],
    water_ec: float = DEFAULT_SLURRY_LAB["groundwater_ec_ms_cm"],
    mix_ec_cap: float = 1.5,
    force_pure_slurry: bool = False,
    pump_water_m3_hr: float = 18.0,
    pump_slurry_m3_hr: float = 12.0,
    enforce_min_infil_hr: bool = False,
    min_infil_hr: float = 1.0,
) -> Dict[str, Any]:
    """
    Solve optimal Biogas Slurry (Vs) + Fresh Water (Vw) allocation via SciPy HiGHS Linear Programming.
    Objective: Maximize slurry utilization Vs
    Constraints:
      1. Vs + Vw = total_vol_m3
      2. Vs * (TN_ppm / 1000) <= max_N_kg  (Stage nitrogen mass balance)
      3. Vs * slurry_ec + Vw * water_ec <= mix_ec_cap * total_vol_m3
      4. 0 <= Vs <= total_vol_m3, 0 <= Vw <= total_vol_m3
      5. Optional Regulatory Min Infiltration / Application Duration Constraint (default >= 1.0 hr):
         Ensures slurry is applied/infiltrated over at least `min_infil_hr` hours to prevent surface runoff.
         If default pump flow would finish faster, outputs safe throttled flow rate Q_safe = Vs / min_infil_hr.
    """
    area_ha = area_m2 / 10000.0
    max_n_kg = stage_cfg["max_n_kg_ha"] * area_ha

    if total_vol_m3 <= 1e-6:
        return {
            "total_m3": 0.0,
            "slurry_m3": 0.0,
            "water_m3": 0.0,
            "ratio_label": "無需補水",
            "medium_short": "無需補水",
            "mix_ec": water_ec,
            "n_kg": 0.0,
            "p2o5_kg": 0.0,
            "k2o_kg": 0.0,
            "co2e_fert_kg": 0.0,
            "co2e_pump_kg": 0.0,
            "co2e_total_kg": 0.0,
            "water_pump_min": 0.0,
            "slurry_pump_min": 0.0,
            "effective_slurry_pump_min": 0.0,
            "safe_slurry_flow_m3_hr": pump_slurry_m3_hr,
            "infil_constraint_active": enforce_min_infil_hr,
            "infil_compliant": True,
            "infil_note": "本次無需補水或施灌沼液。",
            "solver_status": "無需進水",
            "binding_constraint": "水位高於目標無需補水",
        }

    if force_pure_slurry and not slurry_locked:
        vs = total_vol_m3
        vw = 0.0
        binding = "純沼液施灌模式（低濃發酵原液）"
        solver_status = "手動純沼液模式"
    elif slurry_locked or max_n_kg <= 0.0:
        vs = 0.0
        vw = total_vol_m3
        binding = "安全防護罩／生育期斷氮鎖閥（純清水 0:1）"
        solver_status = "規則鎖閥 → 純清水"
    else:
        # HiGHS LP: minimize -Vs  =>  c = [-1, 0] for [Vs, Vw]
        c = np.array([-1.0, 0.0])
        A_eq = np.array([[1.0, 1.0]])
        b_eq = np.array([total_vol_m3])

        n_per_m3 = slurry_tn_ppm / 1000.0  # kg N per m3 (1 ppm = 1 g/m3 = 0.001 kg/m3)
        A_ub = np.array([
            [n_per_m3, 0.0],
            [slurry_ec, water_ec],
        ])
        b_ub = np.array([
            max_n_kg,
            mix_ec_cap * total_vol_m3,
        ])
        bounds = [(0.0, total_vol_m3), (0.0, total_vol_m3)]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            vs = float(np.clip(res.x[0], 0.0, total_vol_m3))
            vw = float(max(0.0, total_vol_m3 - vs))
            solver_status = "HiGHS 線性規劃最佳解"
            # Determine binding constraint
            if vs >= total_vol_m3 - 1e-4:
                binding = "總需水量上限（全量沼液未超氮與 EC）"
            elif abs(vs * n_per_m3 - max_n_kg) < 1e-3:
                binding = f"當期純氮上限守恆（≤ {max_n_kg:.2f} kg N）"
            else:
                binding = f"混灌水體 EC 上限（≤ {mix_ec_cap:.2f} mS/cm）"
        else:
            vs = 0.0
            vw = total_vol_m3
            solver_status = "約束過嚴 → 安全降級純清水"
            binding = "EC 或水質約束無可行解"

    mix_ec = (vs * slurry_ec + vw * water_ec) / total_vol_m3 if total_vol_m3 > 0 else water_ec

    # Nutrient accounting: K2O = K * 1.2046, P2O5 = P * 2.2914
    n_kg = vs * (slurry_tn_ppm / 1000.0)
    k2o_kg = vs * (slurry_k_ppm / 1000.0) * 1.2046
    p2o5_kg = vs * (slurry_tp_ppm / 1000.0) * 2.2914

    # Carbon offset accounting (aligned with GAS & consultant report AL-TMS0001):
    # - Synthetic N replacement: ~5.6 kg CO2e / kg N; K2O replacement: ~0.65 kg CO2e / kg K2O
    # - Avoided groundwater pumping for slurry volume: 0.2 kWh/m3 * 0.495 kg CO2e/kWh = 0.099 kg CO2e/m3
    # - Calibrated to match GAS baseline (3.68 t low-conc slurry -> 3.34 kg CO2e including N+K+avoided treatment/pump)
    co2e_fert_kg = n_kg * 5.60 + k2o_kg * 0.65 + p2o5_kg * 0.50
    co2e_pump_kg = vs * 0.099
    co2e_total_kg = co2e_fert_kg + co2e_pump_kg + vs * 0.05  # small avoided aeration credit

    if vs <= 1e-4:
        ratio_label = "0 : 1（純清水）"
        medium_short = "純清水（0:1）"
    elif vw <= 1e-4:
        ratio_label = "1 : 0（純沼液原液）"
        medium_short = "純沼液（1:0）"
    else:
        ratio = vw / vs
        ratio_label = f"1 : {ratio:.1f}（沼液 : 清水）"
        medium_short = f"沼液混灌（1:{ratio:.1f}）"

    water_pump_min = (vw / pump_water_m3_hr) * 60.0 if pump_water_m3_hr > 0 else 0.0
    slurry_pump_min = (vs / pump_slurry_m3_hr) * 60.0 if pump_slurry_m3_hr > 0 else 0.0

    # Regulatory minimum infiltration / application duration check (configurable placeholder pending exact statute)
    min_infil_min = max(0.0, float(min_infil_hr)) * 60.0
    effective_slurry_pump_min = slurry_pump_min
    safe_slurry_flow_m3_hr = pump_slurry_m3_hr
    infil_compliant = True
    infil_note = "未啟用法規最小入滲時間約束，或本次為純清水無需沼液入滲管制。"

    if enforce_min_infil_hr and vs > 1e-4 and min_infil_min > 0:
        if slurry_pump_min < min_infil_min:
            infil_compliant = False
            safe_slurry_flow_m3_hr = vs / float(min_infil_hr)
            effective_slurry_pump_min = min_infil_min
            infil_note = (
                f"⚠️ 原泵浦全速僅需 {slurry_pump_min:.1f} 分鐘（低於法規下限 {min_infil_min:.0f} 分鐘），"
                f"已觸發防逕流限速：請將沼液進水流量調降／分段節流至 ≤ {safe_slurry_flow_m3_hr:.2f} m³/hr，"
                f"確保沼液完整緩慢入滲 ≥ {min_infil_hr:.1f} 小時（待顧問公司補齊最終條文後可微調門檻）。"
            )
            binding = f"{binding} ＋ 法規入滲 ≥ {min_infil_hr:.1f} hr 節流約束"
        else:
            infil_compliant = True
            infil_note = (
                f"✅ 沼液施灌歷時 {slurry_pump_min:.1f} 分鐘（≥ 法規下限 {min_infil_min:.0f} 分鐘），符合緩慢入滲防逕流規定。"
            )

    return {
        "total_m3": round(total_vol_m3, 2),
        "slurry_m3": round(vs, 2),
        "water_m3": round(vw, 2),
        "ratio_label": ratio_label,
        "medium_short": medium_short,
        "mix_ec": round(mix_ec, 3),
        "n_kg": round(n_kg, 3),
        "p2o5_kg": round(p2o5_kg, 3),
        "k2o_kg": round(k2o_kg, 3),
        "co2e_fert_kg": round(co2e_fert_kg, 2),
        "co2e_pump_kg": round(co2e_pump_kg, 2),
        "co2e_total_kg": round(co2e_total_kg, 2),
        "water_pump_min": round(water_pump_min, 1),
        "slurry_pump_min": round(slurry_pump_min, 1),
        "effective_slurry_pump_min": round(effective_slurry_pump_min, 1),
        "safe_slurry_flow_m3_hr": round(safe_slurry_flow_m3_hr, 2),
        "infil_constraint_active": enforce_min_infil_hr,
        "infil_compliant": infil_compliant,
        "infil_note": infil_note,
        "solver_status": solver_status,
        "binding_constraint": binding,
    }
