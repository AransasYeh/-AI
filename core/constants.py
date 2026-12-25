"""Agronomic rules, Taiwan soil hydraulic library, TARI 113 ETc curves, and sensor BOM constants."""

from typing import Dict, Any, List

BASELINE_AREA_M2 = 192.04
FEN_TO_M2 = 969.92
HA_TO_M2 = 10000.0
BASELINE_FEN = BASELINE_AREA_M2 / FEN_TO_M2  # ~0.1980

# Eurofins (台宇環境) 2026/10/01 元民畜牧場沼液檢驗基準（顧問公司 2026/12/24 確認全系統統一採 113 ppm；舊報告 188 ppm 為 3–5 年前歷史數據）
DEFAULT_SLURRY_LAB: Dict[str, Any] = {
    "report_no": "AR-26-X4-011551-01(B)",
    "sample_date": "2026-10-01",
    "tn_ppm": 113.0,
    "tkn_ppm": 82.9,
    "no3_n_ppm": 26.9,
    "no2_n_ppm": 2.92,
    "tp_ppm": 19.0,
    "k_ppm": 127.0,
    "cu_ppm": 0.15,
    "zn_ppm": 1.07,
    "ec_ms_cm": 1.35,
    "ph": 6.44,
    "groundwater_ec_ms_cm": 0.15,
}

# 氨氮 (NH3-N) 即時感測器推估總氮 (TN) 換算模式（整合 2026/10/12 設備 20210426150103 實測與台宇檢驗率定）
NH3_TO_TN_MODES: Dict[str, Dict[str, Any]] = {
    "yuanchang_calibrated": {
        "label": "元民案場台宇實測率定（NH₃-N 佔 TN 62.4%，×1.60）",
        "nh3_frac_low": 0.60,   # 實測保守上限 (×1.67)
        "nh3_frac_high": 0.65,  # 實測下限 (×1.54)
        "nh3_frac_mid": 70.5 / 113.0,  # 10/12 原液穩態 70.5 ÷ 台宇 113.0 = 62.4%
        "description": "依 10/12 設備 20210426150103 原液穩態（70.5 mg/L）對照台宇檢驗（TN 113、TKN 82.9、NO₃-N 26.9）率定為 62.4%；16:00 混灌實測 49.18 mg/L ➔ 推估入田 TN 約 78.8 mg/L（區間 75.7–82.0）。",
    },
    "aerated_lit": {
        "label": "好氧曝氣處理沼液（文獻標準：NH₃-N 佔 TN 40%–60%）",
        "nh3_frac_low": 0.40,   # 保守上限：TN_high = NH3 / 0.40 (×2.50)
        "nh3_frac_high": 0.60,  # 下限：TN_low = NH3 / 0.60 (×1.67)
        "nh3_frac_mid": 0.50,
        "description": "經好氧曝氣處理後，部分氨氮硝化為硝酸鹽氮或揮發，氨氮佔總氮比值約 40%–60%。10/12 實測 49.18 mg/L ➔ 推估 TN 82.0–123.0 mg/L。",
    },
    "consultant_1_to_3": {
        "label": "顧問公司保守經驗倍數（1 : 3，即 NH₃-N 佔 TN 約 33.3%）",
        "nh3_frac_low": 0.30,
        "nh3_frac_high": 0.40,
        "nh3_frac_mid": 1.0 / 3.0,
        "description": "深度曝氣或法規嚴格防超氮情境下採 1:3 經驗換算（TN ≈ 3 × NH₃-N；49.18 mg/L ➔ 147.5 mg/L），最能確保總氮不超標。",
    },
    "anaerobic_raw": {
        "label": "厭氧發酵未曝氣原液（NH₃-N 佔 TN 65%–75%）",
        "nh3_frac_low": 0.65,
        "nh3_frac_high": 0.75,
        "nh3_frac_mid": 0.70,
        "description": "未經好氧曝氣之厭氧消化沼液，有機氮多已礦化為銨態氮，氨氮佔比高（65%–75%）。",
    },
}

# Tainan 11 Rice (二期作) Agronomic Phenology Shield + TARI 113 Annual Report ETc (mm/day)
AGRONOMIC_STAGES: List[Dict[str, Any]] = [
    {
        "key": "seedling",
        "name": "秧苗成活期 (DAT 0–15)",
        "dat_min": 0,
        "dat_max": 15,
        "trigger_cm": 1.0,
        "target_cm": 4.0,
        "allow_slurry": False,
        "max_n_kg_ha": 0.0,
        "etc_mm_day": 2.1,  # TARI 113: <= 21.7 mm/10-day
        "awd_mode": "淺水護苗（禁止落乾）",
        "focus": "保護剛插秧幼苗不受高溫與鹽害，維持 2–4 cm 淺水促進發根成活。",
        "sop_actions": [
            "維持田面 2–4 cm 穩定淺水，避免幼苗倒伏或日曬灼傷。",
            "暫停施灌畜牧沼液，防止高銨態氮或 EC 波動傷害新生幼根。",
            "確認水位計零點（土面 0 cm = 水位尺 10 cm）與田埂無明顯鼠洞滲漏。",
        ],
    },
    {
        "key": "tillering",
        "name": "分櫱旺盛期 (DAT 16–35)",
        "dat_min": 16,
        "dat_max": 35,
        "trigger_cm": -5.0,
        "target_cm": 4.0,
        "allow_slurry": True,
        "max_n_kg_ha": 21.87,  # Matches GAS baseline 0.42 kg N per 0.019204 ha
        "etc_mm_day": 4.4,  # TARI 113: 42.6–46.1 mm/10-day peak
        "awd_mode": "輕中度 AWD + 安全比例沼液追肥",
        "focus": "台南 11 號需速效氮促有效分櫱，但忌深水淹灌（>7 cm 阻礙分櫱透光）。",
        "sop_actions": [
            "待水位自然落乾至觸發門檻（約 -3 至 -5 cm）後啟動補水＋沼液混灌。",
            "進沼液前以手持 pH 計快篩表水：若 pH ≥ 8.0 嚴禁進沼液；pH 7.5–7.9 改於 17:00 傍晚後施灌。",
            "補水至 +3～+5 cm 淺水層即停泵，切忌深淹抑制分櫱。",
        ],
    },
    {
        "key": "mid_drainage",
        "name": "最高分櫱／曬田期 (DAT 36–45)",
        "dat_min": 36,
        "dat_max": 45,
        "trigger_cm": -8.0,
        "target_cm": 5.0,
        "allow_slurry": False,
        "max_n_kg_ha": 0.0,
        "etc_mm_day": 4.6,  # TARI 113 max tillering peak
        "awd_mode": "嚴格曬田斷氮抑甲烷（黃金 7–10 天）",
        "focus": "抑制無效分櫱防倒伏，使土壤 Eh 轉正 (+100~+300 mV) 抑制甲烷 50–80%。",
        "sop_actions": [
            "嚴格斷氮鎖死沼液閥門，避免無效分櫱徒長導致孕穗期倒伏與稻熱病。",
            "透過盲區虛擬水位監控土下真實深度：表土微裂 (0.5–1 cm) 踏之不陷足即可達標。",
            "切勿超過 10–14 天或掉破 -15 cm 紅線（防傷根與復水 N₂O 脈衝），達標後以純清水復水。",
        ],
    },
    {
        "key": "panicle",
        "name": "幼穗分化／穗肥期 (DAT 46–55)",
        "dat_min": 46,
        "dat_max": 55,
        "trigger_cm": -3.0,
        "target_cm": 5.0,
        "allow_slurry": True,
        "max_n_kg_ha": 12.50,  # Matches GAS baseline 0.24 kg N per 0.019204 ha
        "etc_mm_day": 4.5,
        "awd_mode": "淺水乾濕交替 + 適量穗肥沼液",
        "focus": "幼穗原基分化啟動，解除重曬田並補充適量穗肥（可輔少量水溶性磷肥）。",
        "sop_actions": [
            "停止重度曬田，於水位降至 -2 至 -3 cm 或表土微乾時即回補至 +4～+5 cm。",
            "施用穗肥沼液須嚴控純氮上限（避免貪青晚熟），並建議搭配少量磷酸一鉀補足沼液磷素不足。",
            "注意曬田後若表土乾裂導致滲漏速率飆升（>5 cm/日），應切換系統為「乾裂加速模式」縮短巡檢期距。",
        ],
    },
    {
        "key": "heading",
        "name": "孕穗至抽穗開花期 (DAT 56–70)",
        "dat_min": 56,
        "dat_max": 70,
        "trigger_cm": 1.0,
        "target_cm": 5.0,
        "allow_slurry": False,
        "max_n_kg_ha": 0.0,
        "etc_mm_day": 4.3,
        "awd_mode": "全期水分最敏感期（純清水淺水護花）",
        "focus": "花粉母細胞極度怕旱，必須維持 +3～+5 cm 淺水防止穎花退化，並停氮防倒伏。",
        "sop_actions": [
            "強制關閉沼液閥門（純清水 0:1），嚴格禁止表水排乾或深度落乾。",
            "水位一旦接近 0 cm 立即觸發補水警報，維持 +3～+5 cm 護穎花確保高稔實率。",
            "每日檢視水溫與 EC，避免高鹽累積影響授粉結實。",
        ],
    },
    {
        "key": "ripening",
        "name": "齊穗登熟灌漿期 (DAT 71–95)",
        "dat_min": 71,
        "dat_max": 95,
        "trigger_cm": -5.0,
        "target_cm": 6.0,
        "allow_slurry": False,
        "max_n_kg_ha": 0.0,
        "etc_mm_day": 3.0,  # TARI 113 2nd-crop autumn decline
        "awd_mode": "後期輕度 AWD 純清水保米質",
        "focus": "嚴格鎖死沼液避免稻穀蛋白質超標降低台南 11 號食味值，維持根系活度助充實。",
        "sop_actions": [
            "全面鎖死沼液施灌，僅以純清水執行輕度乾濕交替（-5 cm 回補至 +5～+6 cm）。",
            "二期作後期氣溫轉涼，蒸發散量遞減，依 MLR 動態預測拉長補水間隔以節水節電。",
            "收割前 10–14 天（DAT > 95）全面斷水落乾，方便聯合收割機進場。",
        ],
    },
    {
        "key": "harvest_drain",
        "name": "收穫前排水期 (DAT > 95)",
        "dat_min": 96,
        "dat_max": 150,
        "trigger_cm": -20.0,
        "target_cm": -10.0,
        "allow_slurry": False,
        "max_n_kg_ha": 0.0,
        "etc_mm_day": 2.0,
        "awd_mode": "全面斷水落乾待收割",
        "focus": "停止一切灌水與施肥，促進稻穗齊熟與田面承載力以利農機收割。",
        "sop_actions": [
            "關閉進水閥與沼液泵，開啟田間排水口自然落乾。",
            "匯出本季水碳帳本（AL-TMS0001）與實測感測器歸檔資料。",
            "收割前拆除並清潔水位計與 EC 探頭，避免收割機碰損。",
        ],
    },
]

# Taiwan 6 Soil Textures (Tang et al. 2023 Table 4 Ks1 + IRRI Safe AWD Plow-Pan Percolation & Stratified Sy)
# Note: Paddy soils are stratified into a looser puddled topsoil (0 to -15 cm, Sy_top)
#       and a compacted plow pan / subsoil (< -15 cm, Sy_pan ~ 55-60% of Sy_top).
SOIL_TEXTURES: Dict[str, Dict[str, Any]] = {
    "yuanchang_alluvial_loam": {
        "label": "元長實測率定：沖積壤土／砂壤土（預設案場）",
        "ks_upland_cm_day": 18.50,
        "paddy_perc_cm_day": 1.10,
        "cracked_perc_cm_day": 4.80,
        "specific_yield": 0.12,        # Topsoil (0 to -15 cm) effective drainable porosity
        "plowpan_yield": 0.07,         # Compacted plow pan / subsoil (< -15 cm)
        "safe_awd_trigger_cm": -6.0,
        "bulk_density": 1.32,
        "description": "濁水溪－北港溪沖積扇中偏粗質地；耕作層孔隙較高 (Sy=0.12)，-15 cm 以下犁底層壓實 (Sy=0.07)。",
        "source": "元長試驗田 FD-1081/FD-1082 實測率定 ＋ 農試所 113 年報嘉南灌區基準",
    },
    "silty_clay_loam": {
        "label": "坋質黏壤土 (Silty Clay Loam)",
        "ks_upland_cm_day": 4.46,
        "paddy_perc_cm_day": 0.45,
        "cracked_perc_cm_day": 2.20,
        "specific_yield": 0.09,
        "plowpan_yield": 0.05,
        "safe_awd_trigger_cm": -5.0,
        "bulk_density": 1.28,
        "description": "台灣最常見保水型水稻土，犁底層緻密、滲漏低，但深曬後收縮裂隙明顯。",
        "source": "唐上恩等 (2023) 表 4（Ks1=4.46 cm/d）＋ IRRI Safe AWD 水田折減",
    },
    "silt_loam": {
        "label": "坋質壤土 (Silt Loam)",
        "ks_upland_cm_day": 6.82,
        "paddy_perc_cm_day": 0.65,
        "cracked_perc_cm_day": 2.80,
        "specific_yield": 0.11,
        "plowpan_yield": 0.06,
        "safe_awd_trigger_cm": -5.0,
        "bulk_density": 1.30,
        "description": "中細質地平原水田土，保水力與透氣性均衡，接近農試所 113 年報標準水田表現。",
        "source": "唐上恩等 (2023) 表 4（Ks1=6.82 cm/d）＋ 農試所 113 年報",
    },
    "clay_loam": {
        "label": "黏質壤土 (Clay Loam)",
        "ks_upland_cm_day": 10.18,
        "paddy_perc_cm_day": 0.55,
        "cracked_perc_cm_day": 2.50,
        "specific_yield": 0.10,
        "plowpan_yield": 0.055,
        "safe_awd_trigger_cm": -5.0,
        "bulk_density": 1.26,
        "description": "黏粒含量 28–30%，保肥力佳、滲漏緩慢，適合拉長 AWD 落乾期距。",
        "source": "唐上恩等 (2023) 表 4（Ks1=10.18 cm/d）＋ IRRI Safe AWD",
    },
    "loam": {
        "label": "壤土 (Loam)",
        "ks_upland_cm_day": 12.79,
        "paddy_perc_cm_day": 0.95,
        "cracked_perc_cm_day": 3.80,
        "specific_yield": 0.14,
        "plowpan_yield": 0.08,
        "safe_awd_trigger_cm": -6.0,
        "bulk_density": 1.34,
        "description": "砂坋黏比例適中，滲漏與蒸散速率皆屬中等，需定期依實測斜率微調。",
        "source": "唐上恩等 (2023) 表 4（Ks1=12.79 cm/d）＋ IRRI Safe AWD",
    },
    "sandy_loam": {
        "label": "砂質壤土 (Sandy Loam)",
        "ks_upland_cm_day": 32.04,
        "paddy_perc_cm_day": 1.85,
        "cracked_perc_cm_day": 6.50,
        "specific_yield": 0.18,
        "plowpan_yield": 0.10,
        "safe_awd_trigger_cm": -7.0,
        "bulk_density": 1.40,
        "description": "高透水沖積土（如元長偏砂田塊 FD-1082），滲漏佔總耗水逾 75%，建議採少量多次淺灌。",
        "source": "唐上恩等 (2023) 表 4（Ks1=32.04 cm/d）＋ IRRI Safe AWD",
    },
    "sandy_clay_loam": {
        "label": "砂質黏壤土 (Sandy Clay Loam)",
        "ks_upland_cm_day": 92.06,
        "paddy_perc_cm_day": 2.20,
        "cracked_perc_cm_day": 7.20,
        "specific_yield": 0.16,
        "plowpan_yield": 0.09,
        "safe_awd_trigger_cm": -7.0,
        "bulk_density": 1.38,
        "description": "粗砂比例高、導水度大，落乾後水位急降，須仰賴盲區模型嚴密預警防過乾。",
        "source": "唐上恩等 (2023) 表 4（Ks1=92.06 cm/d）＋ IRRI Safe AWD",
    },
}

# Qian et al. (2023), Nature Reviews Earth & Environment 4:716-732 GHG Mitigation Parameters
QIAN_2023_GHG_PARAMS: Dict[str, Any] = {
    "citation": "Qian et al. (2023), Nature Reviews Earth & Environment, 4, 716–732 (DOI: 10.1038/s43017-023-00482-1)",
    "gwp100_ch4": 27.2,                 # IPCC AR6 non-fossil CH4 GWP100
    "gwp100_n2o": 273.0,                # IPCC AR6 N2O GWP100
    "baseline_ch4_kg_ha_season": 141.5, # Half of global annual 283 kg CH4/ha/yr (1 season in double-rice Taiwan)
    "baseline_n2o_kg_ha_season": 0.85,  # Half of global annual 1.7 kg N2O/ha/yr
    "awd_single_drain_ch4_red": 0.33,   # Single mid-season drainage (-33% CH4)
    "awd_multi_drain_ch4_red": 0.53,    # Conservative NCF average (-53% CH4; multi-drain up to -64%)
    "awd_multi_drain_ch4_red_max": 0.64,
    "ipcc_ef_n2o_cf": 0.003,            # Continuous flooding direct N2O-N emission factor (0.3%)
    "ipcc_ef_n2o_awd": 0.005,           # Non-continuous flooding / AWD direct N2O-N EF (0.5%)
    "raw_manure_ch4_factor": 1.60,      # Raw livestock manure stimulates CH4 by +60%
    "digested_slurry_ch4_factor": 1.15, # Anaerobically digested slurry has far lower labile C than fresh manure
    "n2o_n_to_n2o": 44.0 / 28.0,        # Stoichiometric conversion N2O-N -> N2O
}

# Sensor BOM & Soft-Sensor Replacement Matrix
# Calibrated to actual vendor quotation (2026-12-25): NT$ 30,000 / set (2 sets = NT$ 60,000)
# Package includes: Solar+Li-ion Cat.1 Gateway & Mounting + Electronic Staff Gauge + 3-in-1 Soil (Temp/Moist/EC) + Inline pH
ACTUAL_QUOTE_PER_SET_NTD = 30000

DEFAULT_SENSOR_BOM: List[Dict[str, Any]] = [
    {
        "id": "iot_gateway",
        "name": "長距離 Cat.1 無線主機＋太陽能／鋰電充放系統＋角鋼（實報拆算）",
        "category": "現有套件・核心必留",
        "in_actual_quote": True,
        "unit_cost_ntd": 12000,
        "annual_maint_ntd": 1200,
        "keep_recommended": True,
        "ablation_impact": "支援太陽能／市電雙供電，並附帶免費 solar_voltage（日照代理）與 inner_temperature",
        "replacement": "保留（一機多用，免加購獨立微氣象站與氣溫計）",
    },
    {
        "id": "water_level",
        "name": "電子式水尺水位計（阿龜微氣候，精度 1 cm、埋深 -10 cm）（實報拆算）",
        "category": "現有套件・核心必留",
        "in_actual_quote": True,
        "unit_cost_ntd": 8000,
        "annual_maint_ntd": 800,
        "keep_recommended": True,
        "ablation_impact": "核心應變數來源（1 cm 階梯解析度、埋深 -10 cm；搭盲區模型可免挖深井）",
        "replacement": "保留（結合分層盲區演算法，免加裝昂貴深層地下水位井）",
    },
    {
        "id": "ec_probe",
        "name": "土壤電導度 (EC) 感測核心（0–20,000 µS/cm，現封裝於三合一）（實報拆算）",
        "category": "現有套件・核心必留",
        "in_actual_quote": True,
        "unit_cost_ntd": 3500,
        "annual_maint_ntd": 800,
        "keep_recommended": True,
        "ablation_impact": "全季移除 EC 會使 Adj R² 驟降 -0.087；盲區期間唯一持續響應指標",
        "replacement": "保留（同時負責鹽害鎖閥、滾動基準自癒與盲區蒸散濃縮驗證）",
    },
    {
        "id": "soil_moist_temp",
        "name": "土壤三合一附加通道（濕度 0–50% ＋ 土溫 0–70°C）（實報差價拆算）",
        "category": "現有套件・改單EC可精簡",
        "in_actual_quote": True,
        "unit_cost_ntd": 1500,
        "annual_maint_ntd": 0,
        "keep_recommended": False,
        "ablation_impact": "全季濕度 CV 僅 1.9% 鎖死、土溫無增益；若廠商僅售三合一可維持，新採購改單 EC 探頭可省差價",
        "replacement": "由「水位計＋孔隙率 Sy」與「主機內溫＋DAT」完全替代",
    },
    {
        "id": "inline_ph",
        "name": "獨立埋設式連網土壤 pH 感測器（實報拆算）",
        "category": "現有套件・建議刪減",
        "in_actual_quote": True,
        "unit_cost_ntd": 5000,
        "annual_maint_ntd": 2500,
        "keep_recommended": False,
        "ablation_impact": "顧問公司實務確認長期埋設易漂移失真（8.1–9.4 未傷稻），且玻璃電極每年需頻繁校正／更換耗材",
        "replacement": "刪減單站常駐埋設 pH，改用全場共用 1 支「手持式 pH 計（NT$1,500）」施灌前快篩",
    },
    {
        "id": "weather_station",
        "name": "【擴場免加購】田間微氣象站（日照／風速／溫濕度）",
        "category": "軟感測免加購",
        "in_actual_quote": False,
        "unit_cost_ntd": 28000,
        "annual_maint_ntd": 3500,
        "keep_recommended": False,
        "ablation_impact": "農試所二期作 ETc 曲線＋Cat.1 主機免費 solar_voltage 已可代理蒸散與陰雨",
        "replacement": "免加購（軟感測替代）",
    },
    {
        "id": "eh_meter",
        "name": "【擴場免加購】土壤氧化還原電位 (Eh) 監測探頭",
        "category": "軟感測免加購",
        "in_actual_quote": False,
        "unit_cost_ntd": 15000,
        "annual_maint_ntd": 2500,
        "keep_recommended": False,
        "ablation_impact": "極易受水田硫化物毒化且維護成本高昂",
        "replacement": "免加購（以 AWD 水位 ≤ -5 cm 落乾天數軟感測推估 Eh +100~+300 mV）",
    },
    {
        "id": "deep_piezometer",
        "name": "【擴場免加購】深層地下水位觀測井（-30 cm 專用壓力計）",
        "category": "軟感測免加購",
        "in_actual_quote": False,
        "unit_cost_ntd": 12000,
        "annual_maint_ntd": 1200,
        "keep_recommended": False,
        "ablation_impact": "實體水尺僅埋深 -10 cm，傳統須另鑽深井量測 Safe AWD -15 cm 紅線",
        "replacement": "免加購（由表土／犁底層分層孔隙率盲區演算法軟感測推估）",
    },
]

EMERGENCY_PROTOCOLS: List[Dict[str, str]] = [
    {
        "code": "E1",
        "trigger": "表土／田水 EC > 1.5 mS/cm（重度鹽害風險）",
        "severity": "CRITICAL",
        "action": "立即鎖死沼液泵浦，改以純清水灌至 +5 cm 進行洗鹽稀釋，並於 24 小時後複測 EC 降至 1.0 以下再恢復常規 AWD。",
    },
    {
        "code": "E2",
        "trigger": "田水 pH ≥ 8.0（藻類光合作用高鹼／氨揮發風暴）",
        "severity": "CRITICAL",
        "action": "強制禁止白天施灌沼液（防 NH₄⁺ 轉為 NH₃ 揮發損氮與燒葉）；若必須補水請改純清水，或待 17:00 後 pH 回落 < 7.5 再少量混灌。",
    },
    {
        "code": "E3",
        "trigger": "水位計連續 ≥ 6 小時卡死觸底（進入感測器盲區）",
        "severity": "WARNING",
        "action": "系統自動啟動土下虛擬水位推估並追蹤 EC 濃縮增幅；若虛擬水位逼近 -12 cm 或 EC 單日上升 > 0.03 mS/cm，立即安排進場復水防破 -15 cm 紅線。",
    },
    {
        "code": "E4",
        "trigger": "孕穗／抽穗開花期（DAT 56–70）水位 < 0 cm",
        "severity": "CRITICAL",
        "action": "最高優先級緊急純清水補灌至 +5 cm，嚴禁等待排程，防止花粉母細胞缺水導致空包彈與穎花退化。",
    },
    {
        "code": "E5",
        "trigger": "曬田後期實測衰退速率突增 > 5 cm/日（表土乾裂優勢流）",
        "severity": "WARNING",
        "action": "勾選系統「曬田後乾裂加速」模式並將補水目標改採少量多次（+4～+6 cm），避免一次灌深水造成高水頭滲漏浪費。",
    },
    {
        "code": "E6",
        "trigger": "高水頭湛水期（水位 > +3 cm）突發異常急漏（> 6 cm/日）且補水後迅速漏乾",
        "severity": "CRITICAL",
        "action": "高度疑似田埂鼴鼠挖洞或鼠穴管湧漏水（參考 11/17–11/23 實測案例）！立即巡檢田埂補土填洞，並在感測紀錄標註異常區間供模型自動剔除。",
    },
]


def get_stage_by_dat(dat: int) -> Dict[str, Any]:
    """Return the agronomic stage config matching Days After Transplanting (DAT)."""
    for st in AGRONOMIC_STAGES:
        if st["dat_min"] <= dat <= st["dat_max"]:
            return st
    return AGRONOMIC_STAGES[-1] if dat > 95 else AGRONOMIC_STAGES[0]


def get_stage_by_key(key: str) -> Dict[str, Any]:
    for st in AGRONOMIC_STAGES:
        if st["key"] == key:
            return st
    return AGRONOMIC_STAGES[1]
