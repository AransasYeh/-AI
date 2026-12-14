# 🌾 智慧水稻 AWD 乾濕交替灌溉與沼液資源化 AI 決策系統

本系統為雲林縣元長鄉三和段（台南 11 號水稻二期作 × 元民畜牧場沼液資源化）設計之 **Python Streamlit 雲端整合決策平台**，完整合併既有 AI Studio 決策架構與 Google Apps Script 模擬戰情室，並導入 5 大工程升級模組：

1. **低共線性多元線性回歸（MLR）補水預測與盲區虛擬水位引擎**：以田區實測 `FD-1081` / `FD-1082` 逐時數據訓練 OLS 模型（滑動 24h $R^2=0.7292$，獨立 24h 驗證 $R^2=0.9260$，Max VIF 2.15），相較原 GAS 固定 `3.0 cm/日` 誤差大幅降低 **68.8%**；觸底卡死時自動以孔隙率 $S_y$ 與 EC 濃縮驗證推估土下真實水位。
2. **台灣六大土壤質地差異化模型**：整合唐上恩等 (2023)《農業工程學報 69(3)》表 4 土壤水力參數、IRRI Safe AWD 犁底層折減與《農試所 113 年年報》二期作水稻 $ET_c$ 實測（3 成蒸發散＋7 成滲漏）。
3. **數據驅動感測器冗餘分析與降本試算**：以實測變異係數 (CV%) 與 MLR 消融實驗證實「水位計＋EC」為最佳性價比核心，提供互動式 BOM 降本試算器。
4. **SciPy HiGHS 線性規劃水肥優化與多維防護罩**：於純氮守恆與混灌 EC 上限下極大化沼液消納，整合鹽害鎖閥、pH ≥ 8.0 氨揮發鎖閥、生殖期護花與 Eurofins 重金屬（Cu/Zn）長期累積檢核，並換算抽水馬達開泵分鐘數。
5. **彈性田間標準 SOP 與升級版水碳戰情室**：修復原 GAS 面積縮放與介質連動問題，內建生育期 SOP 檢核表、異常處置速查卡（E1–E5）、一鍵匯出當日農務工單與農民工時節省試算。

---

## 專案結構

```text
smart-rice-awd-streamlit/
├── app.py                     # Streamlit 主程式（5 大整合分頁＋全局側邊欄）
├── requirements.txt           # 雲端部署相依套件
├── .streamlit/config.toml     # 農業主題配色與設定
├── data/
│   ├── FD-1081_clean_raw.csv  # 清洗去重後 A 試驗田逐時感測資料（565 筆）
│   ├── FD-1082_clean_raw.csv  # 清洗去重後 B 試驗田逐時感測資料（901 筆）
│   └── historical_logs.json   # 09/02–11/20 水碳戰情室紀錄與台宇檢驗基準
└── core/
    ├── constants.py           # 台南 11 號物候規則、台灣六大土質庫、感測器 BOM、SOP
    ├── optimizer.py           # 體積微地形率定、安全預警防護罩、HiGHS 線性規劃求解器
    ├── mlr_engine.py          # CSV 自動清洗、OLS MLR 訓練、消融分析、回測與兩階段預測
    ├── charts.py              # Plotly 互動圖表模組
    └── ai_advisor.py          # 本地量化專家診斷引擎、選用 Gemini API 與工單匯出
```

---

## 一、免費部署到 Streamlit Community Cloud（推薦，期末簡報可直接掃 QR Code）

1. 將整個 `smart-rice-awd-streamlit` 資料夾上傳到你的 **GitHub Repository**（公開或私人皆可）。
2. 前往 [https://share.streamlit.io/](https://share.streamlit.io/) 並使用 GitHub 帳號登入。
3. 點擊 **Create app** ➔ 選擇你的 Repository、Branch（`main`）、Main file path 填 `app.py` ➔ 按 **Deploy**。
4. 約 1–2 分鐘自動安裝 `requirements.txt` 後即可取得公開雲端網址，直接轉成 QR Code 放入期末報告投影片！
5. **後續更新顧問公司 11 月資料**：完全不需修改程式碼，打開網頁左側欄「雲端匯入最新感測 CSV」直接拖曳上傳，系統會自動清洗並重算 MLR 係數與圖表。

---

## 二、本機電腦執行方式（選用）

若想先在 Windows 本機預覽，請先安裝 Python 3.10+（[python.org](https://www.python.org/downloads/)），再於專案目錄執行：

```powershell
pip install -r requirements.txt
streamlit run app.py
```
