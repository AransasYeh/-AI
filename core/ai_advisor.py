"""AI Agronomic Expert Diagnostic Engine (zero-cost quantitative rule engine + optional live Gemini API) and SOP Work Order exporter."""

from datetime import datetime
from typing import Dict, Any, List, Optional

from .optimizer import format_pump_duration


def generate_rule_based_briefing(
    dat: int,
    stage_cfg: Dict[str, Any],
    area_fen: float,
    area_m2: float,
    curr_cm: float,
    target_cm: float,
    soil_ec: float,
    soil_ph: float,
    soil_cfg: Dict[str, Any],
    mix_res: Dict[str, Any],
    forecast: Dict[str, Any],
    slurry_locked: bool,
    lock_reasons: List[str],
    is_blind_zone: bool,
) -> str:
    """Produce a structured 4-part expert agronomic diagnosis without requiring an external LLM key."""
    eff_cm = forecast["virtual_cm"] if is_blind_zone else curr_cm
    lock_text = "；".join(lock_reasons) if lock_reasons else "無鎖閥限制，允許於純氮與 EC 安全邊界內極大化消納沼液"

    water_status = (
        f"⚠️ **已進入感測器盲區**（實體卡死 {curr_cm:+.1f} cm，孔隙率模型推估真實土下水位約 **{eff_cm:+.1f} cm**）"
        if is_blind_zone
        else f"當前田間水位 **{curr_cm:+.1f} cm**（相對土面），目標補水至 **{target_cm:+.1f} cm**"
    )

    ph_timing_note = (
        "⛔ **嚴禁施灌沼液**：當前 pH ≥ 8.0 處於氨揮發高風險區，僅可進純清水。"
        if soil_ph >= 8.0
        else (
            "🌆 **建議傍晚 17:00 後施灌**：當前 pH 介於 7.5–7.9，待日落後藻類光合作用停止、水體 pH 下降再混灌沼液，可大幅降低氨氮損失。"
            if soil_ph >= 7.5 and mix_res["slurry_m3"] > 0
            else "✅ 酸鹼度無明顯氨揮發風險，可依正常排程執行。"
        )
    )

    infil_line = (
        f"\n* **法規入滲時間檢核**：{mix_res['infil_note']}"
        if mix_res.get("infil_constraint_active")
        else ""
    )
    water_run_str = f"**{format_pump_duration(mix_res['water_pump_min'])}**"
    eff_slurry_min = mix_res.get("effective_slurry_pump_min", mix_res["slurry_pump_min"])
    slurry_run_str = (
        f"**{format_pump_duration(eff_slurry_min)}**（節流至 ≤ `{mix_res['safe_slurry_flow_m3_hr']:.2f} m³/hr`）"
        if (mix_res.get("infil_constraint_active") and not mix_res.get("infil_compliant", True))
        else f"**{format_pump_duration(mix_res['slurry_pump_min'])}**"
    )

    return f"""### 🧠 AI 農藝專家情勢綜合診斷報告

#### 1. 物候生理與水分逆境評估
* **當前生育期**：**{stage_cfg['name']}**（插秧後 `DAT = {dat}` 天）｜策略定位：**{stage_cfg['awd_mode']}**。
* **水位現況**：{water_status}。
* **生理判讀**：{stage_cfg['focus']}

#### 2. 土壤質地水力與理化微環境診斷
* **選定土質**：**{soil_cfg['label']}**（有效孔隙率 $S_y = {soil_cfg['specific_yield']:.2f}$，農試所二期作對應 $ET_c = {stage_cfg['etc_mm_day']:.1f}\\text{{ mm/日}}$）。
* **MLR 動態消退速率**：預估表水流失速率 **{forecast['surface_rate_cm_day']:.2f} cm/日**、土下孔隙衰退速率 **{forecast['subsurface_rate_cm_day']:.2f} cm/日**。
* **水質與氨揮發檢核**：表土 EC = `{soil_ec:.2f} mS/cm`、pH = `{soil_ph:.2f}`。{ph_timing_note}

#### 3. 線性規劃水肥配比與減碳審核（{area_fen:.3f} 分地 / {area_m2:,.1f} m²）
* **決策狀態**：`{mix_res['solver_status']}`（約束條件：{mix_res['binding_constraint']}）。
* **防護罩稽核**：{lock_text}。
* **最佳灌注處方**：總需水量 **{mix_res['total_m3']:.2f} m³** ＝ **沼液 {mix_res['slurry_m3']:.2f} 公噸 ＋ 清水 {mix_res['water_m3']:.2f} 公噸**（配比 `{mix_res['ratio_label']}`，混灌後 EC 預估 `{mix_res['mix_ec']:.2f} mS/cm`）。{infil_line}
* **養分與減碳貢獻**：單次提供純氮 **{mix_res['n_kg']:.3f} kg**、氧化鉀 **{mix_res['k2o_kg']:.3f} kg**，等氮替代化肥與節電共減碳 **+{mix_res['co2e_total_kg']:.2f} kg CO₂e**。

#### 4. 現場致動器操作與下次補水排程指令
* **本次開泵作業**：清水抽水馬達開啟約 {water_run_str}；沼液計量泵開啟約 {slurry_run_str}。
* **下一次補水預警**：若依目前條件自然落乾，預計於 **{forecast['time_to_trigger'].strftime('%Y/%m/%d %H:%M')}**（約 **{forecast['days_to_trigger']:.1f} 天後**，信賴區間 `{forecast['days_to_trigger_early']:.1f}–{forecast['days_to_trigger_late']:.1f}` 天）到達觸發線 `{stage_cfg['trigger_cm']:+.1f} cm`，建議介質為 **{mix_res['medium_short']}**。
"""


def generate_gemini_briefing(
    api_key: str,
    context_summary: str,
    model_name: str = "gemini-2.5-flash",
) -> Optional[str]:
    """Optional live Gemini API upgrade when the user supplies a GEMINI_API_KEY."""
    if not api_key or not api_key.strip():
        return None
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key.strip())
        prompt = (
            "你是台灣水稻農藝與畜牧沼液資源化專家，專精台南 11 號水稻與 AWD 乾濕交替節水灌溉。"
            "請根據以下即時田間感測與線性規劃運算結果，用繁體中文撰寫精簡、專業、可直接給農民與評審教授閱讀的"
            "「即時診斷與操作建議」（分 4 點：物候水分、理化風險、水肥減碳、現場操作指令，約 300–450 字）：\n\n"
            + context_summary
        )
        resp = client.models.generate_content(model=model_name, contents=prompt)
        return resp.text
    except Exception as exc:
        return f"⚠️ Gemini API 連線失敗（已自動保留下方本地專家引擎診斷）：`{exc}`"


def generate_daily_work_order_md(
    site_name: str,
    field_label: str,
    dat: int,
    stage_cfg: Dict[str, Any],
    area_fen: float,
    area_m2: float,
    curr_cm: float,
    target_cm: float,
    soil_ec: float,
    soil_ph: float,
    mix_res: Dict[str, Any],
    forecast: Dict[str, Any],
    custom_notes: str = "",
) -> str:
    """Generate a printable / downloadable Markdown Daily Field Work Order (當日農務工單)."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    sop_lines = "\n".join([f"- [ ] {step}" for step in stage_cfg["sop_actions"]])
    return f"""# 🌾 智慧水稻 AWD 暨沼液混灌 — 當日農務作業工單

- **產出時間**：{now_str}
- **案場／田區**：{site_name}（{field_label}）
- **田區規模**：{area_fen:.3f} 分地（{area_m2:,.1f} m² / {area_m2/10000:.4f} 公頃）
- **水稻生育期**：{stage_cfg['name']}（DAT = {dat} 天）｜策略：{stage_cfg['awd_mode']}

---

## 一、現場水情與理化檢核
| 監測項目 | 當前數值 | 備註 |
| :--- | :---: | :--- |
| 感測器水位（相對土面） | {curr_cm:+.1f} cm | 推估真實水位：{forecast['virtual_cm']:+.1f} cm |
| 目標補水水位 | {target_cm:+.1f} cm | 本期觸發線：{stage_cfg['trigger_cm']:+.1f} cm |
| 表土電導度 EC | {soil_ec:.2f} mS/cm | 混灌上限 ≤ 1.50 mS/cm |
| 田水酸鹼度 pH | {soil_ph:.2f} | ≥ 8.0 嚴禁進沼液；7.5–7.9 傍晚後進水 |
| MLR 預估衰退速率 | 表水 {forecast['surface_rate_cm_day']:.2f} / 土下 {forecast['subsurface_rate_cm_day']:.2f} cm/日 | 下次預估補水：{forecast['time_to_trigger'].strftime('%Y/%m/%d %H:%M')} |

---

## 二、本次灌水與開泵作業指令
- **建議介質與配比**：**{mix_res['ratio_label']}**
- **總灌注水量**：**{mix_res['total_m3']:.2f} m³**（{mix_res['total_m3']*1000:,.0f} 公升）
  - 清水抽水馬達：**{mix_res['water_m3']:.2f} 公噸** ➔ 預計開啟 **{format_pump_duration(mix_res['water_pump_min'])}**
  - 沼液計量泵浦：**{mix_res['slurry_m3']:.2f} 公噸** ➔ 預計開啟 **{format_pump_duration(mix_res.get('effective_slurry_pump_min', mix_res['slurry_pump_min']))}**{f"（法規防逕流節流至 ≤ {mix_res['safe_slurry_flow_m3_hr']:.2f} m³/hr）" if (mix_res.get('infil_constraint_active') and not mix_res.get('infil_compliant', True)) else ""}
- **養分與減碳紀錄**：純氮 {mix_res['n_kg']:.3f} kg｜氧化鉀 {mix_res['k2o_kg']:.3f} kg｜減碳 +{mix_res['co2e_total_kg']:.2f} kg CO₂e

---

## 三、本期標準 SOP 現場檢核表
{sop_lines}
- [ ] 開泵前確認田埂與排水閘門已密閉，防止沼液外溢。
- [ ] 補水完成後確認水位達 {target_cm:+.1f} cm，記錄實際電表／流量計讀值。

## 四、現場巡田備註
{custom_notes.strip() if custom_notes.strip() else "（無額外備註）"}
"""
