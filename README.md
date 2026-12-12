# Copper Sulfate AI

硫酸銅溶液 RGB/HSV 顏色資料與莫耳濃度預測網站。

## 本機啟動（SQLite）
1. 安裝 Python 3.10 或更新版本。
2. 解壓縮專案，開啟終端機並切換到此資料夾。
3. 安裝套件：
   ```bash
   pip install -r requirements.txt
   ```
4. 啟動：
   ```bash
   streamlit run app.py
   ```
5. 瀏覽器開啟終端機顯示的網址，通常是 http://localhost:8501 。

本機資料會保存在 `copper_sulfate.db`。

## 部署到 Streamlit Community Cloud（建議搭配 PostgreSQL）
Streamlit Community Cloud 的本機檔案系統不應視為永久資料庫；若要在雲端重啟後保留資料，請使用 PostgreSQL（例如 Supabase）。

1. 將 `app.py`、`requirements.txt`、`README.md` 推送到 GitHub repository。
2. 建立 Supabase 專案，進入 Project Settings → Database，取得 PostgreSQL connection string（URI）。
3. 在 Streamlit Community Cloud 登入，選擇 **Create app**，連接 GitHub repository，Main file 設為 `app.py`。
4. 開啟 App 的 **Settings → Secrets**，加入：
   ```toml
   DATABASE_URL = "postgresql://postgres:你的資料庫密碼@你的主機:5432/postgres?sslmode=require"
   ```
   請使用 Supabase 提供的連線字串；不要把密碼放進 GitHub 程式碼。
5. 儲存 Secrets 後重新啟動 App。程式會自動建立 `measurements` 資料表。

## Excel 資料規則
- 必須有 R、G、B 三欄，以及每筆資料對應的已知濃度 M。
- HSV 可選；若缺少，會由 RGB 計算。
- 可上傳多個 Excel、多工作表，匯入時可手動指定欄位。
- 若 Excel 標題列不在第一列，請先整理成第一列欄名。
- 網站會嘗試辨識常見中英文欄名，但請在匯入前預覽確認。

## 重要
- 只有 RGB/HSV、沒有已知 M 標籤的資料，無法訓練濃度預測模型。
- 雲端永久保存需設定 PostgreSQL `DATABASE_URL`。未設定時使用 SQLite，適合本機測試，不適合 Streamlit Cloud 永久保存。
- 模型分數僅為初步交叉驗證估計。若同一溶液重複拍攝，應以獨立溶液／批次做分組驗證。
- 照片顏色受光源、曝光、白平衡、容器及背景影響；此工具不能取代經驗證的分析化學定量方法。
