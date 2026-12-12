import io
import os
import re
import math
import colorsys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import joblib

st.set_page_config(page_title="Copper Sulfate AI", page_icon="🧪", layout="wide")

# ---------- Database: SQLite locally; PostgreSQL when DATABASE_URL is configured ----------
DATABASE_URL = st.secrets.get("DATABASE_URL", os.getenv("DATABASE_URL", "")).strip()

def get_connection():
    if DATABASE_URL:
        import psycopg
        return psycopg.connect(DATABASE_URL)
    return sqlite3.connect("copper_sulfate.db", check_same_thread=False)

def init_db():
    with get_connection() as conn:
        cur = conn.cursor()
        if DATABASE_URL:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    id BIGSERIAL PRIMARY KEY,
                    concentration REAL NOT NULL,
                    r REAL NOT NULL, g REAL NOT NULL, b REAL NOT NULL,
                    h REAL NOT NULL, s REAL NOT NULL, v REAL NOT NULL,
                    source TEXT, sheet_name TEXT, created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)
        else:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    concentration REAL NOT NULL,
                    r REAL NOT NULL, g REAL NOT NULL, b REAL NOT NULL,
                    h REAL NOT NULL, s REAL NOT NULL, v REAL NOT NULL,
                    source TEXT, sheet_name TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
        conn.commit()

def run_query(sql, params=()):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        if sql.lstrip().upper().startswith("SELECT"):
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
            return pd.DataFrame(rows, columns=cols)
        conn.commit()
        return cur.rowcount

def load_data():
    return run_query("""SELECT id, concentration, r, g, b, h, s, v,
                        source, sheet_name, created_at
                        FROM measurements ORDER BY id DESC""")

init_db()

# ---------- Color helpers ----------
def rgb_to_hsv(r, g, b):
    h, s, v = colorsys.rgb_to_hsv(
        np.clip(r, 0, 255) / 255.0,
        np.clip(g, 0, 255) / 255.0,
        np.clip(b, 0, 255) / 255.0
    )
    return h * 360.0, s * 100.0, v * 100.0

def features_from_rgb(r, g, b):
    h, s, v = rgb_to_hsv(r, g, b)
    # Hue is circular; sine/cosine avoids the 0/360-degree discontinuity.
    hr = math.radians(h)
    return [r, g, b, math.sin(hr), math.cos(hr), s, v]

def norm_name(x):
    return re.sub(r"[\s_\-（）()【】\[\]％%]+", "", str(x).strip().lower())

ALIASES = {
    "r": ["r", "red", "紅", "紅色", "紅色值", "平均r", "r平均", "r值", "red值"],
    "g": ["g", "green", "綠", "綠色", "綠色值", "平均g", "g平均", "g值", "green值"],
    "b": ["b", "blue", "藍", "藍色", "藍色值", "平均b", "b平均", "b值", "blue值"],
    "h": ["h", "hue", "色相", "平均h", "h平均", "h值"],
    "s": ["s", "saturation", "飽和度", "平均s", "s平均", "s值"],
    "v": ["v", "value", "明度", "亮度", "平均v", "v平均", "v值"],
    "m": ["m", "濃度", "莫耳濃度", "莫耳濃度m", "濃度m", "mol/l", "mol/liter", "molarity"]
}

def guess_column(columns, key):
    normalized = {c: norm_name(c) for c in columns}
    aliases = {norm_name(a) for a in ALIASES[key]}
    for c, n in normalized.items():
        if n in aliases:
            return c
    for c, n in normalized.items():
        if any(a and a in n for a in aliases):
            return c
    return None

def read_excel_sheets(uploaded_file):
    raw = uploaded_file.getvalue()
    try:
        return pd.read_excel(io.BytesIO(raw), sheet_name=None, engine=None)
    except Exception as e:
        raise ValueError(f"無法讀取 Excel：{e}")

def clean_numeric(series):
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False)
                    .str.replace("M", "", regex=False)
                    .str.replace("％", "", regex=False)
                    .str.replace("%", "", regex=False)
                    .str.strip(),
        errors="coerce"
    )

def prepare_import(df, mapping, source, sheet):
    required = ["r", "g", "b", "m"]
    if any(mapping.get(k) is None for k in required):
        raise ValueError("至少需要指定 R、G、B 與已知濃度 M 欄位。")
    out = pd.DataFrame()
    out["r"] = clean_numeric(df[mapping["r"]])
    out["g"] = clean_numeric(df[mapping["g"]])
    out["b"] = clean_numeric(df[mapping["b"]])
    out["concentration"] = clean_numeric(df[mapping["m"]])
    if mapping.get("h") is not None:
        out["h"] = clean_numeric(df[mapping["h"]])
    if mapping.get("s") is not None:
        out["s"] = clean_numeric(df[mapping["s"]])
    if mapping.get("v") is not None:
        out["v"] = clean_numeric(df[mapping["v"]])
    hsv = out.apply(lambda row: rgb_to_hsv(row.r, row.g, row.b), axis=1)
    computed = pd.DataFrame(hsv.tolist(), columns=["h_calc", "s_calc", "v_calc"], index=out.index)
    for k in ["h", "s", "v"]:
        if k not in out or out[k].isna().all():
            out[k] = computed[f"{k}_calc"]
        else:
            out[k] = out[k].fillna(computed[f"{k}_calc"])
    out = out.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["r", "g", "b", "concentration", "h", "s", "v"]
    )
    out = out[
        out["r"].between(0, 255) & out["g"].between(0, 255) &
        out["b"].between(0, 255) & out["h"].between(0, 360) &
        out["s"].between(0, 100) & out["v"].between(0, 100) &
        (out["concentration"] >= 0)
    ]
    out["source"] = source
    out["sheet_name"] = sheet
    return out[["concentration", "r", "g", "b", "h", "s", "v", "source", "sheet_name"]]

def insert_rows(df):
    placeholders = "%s" if DATABASE_URL else "?"
    sql = f"""INSERT INTO measurements
        (concentration, r, g, b, h, s, v, source, sheet_name)
        VALUES ({placeholders}, {placeholders}, {placeholders}, {placeholders},
                {placeholders}, {placeholders}, {placeholders}, {placeholders}, {placeholders})"""
    records = [tuple(x) for x in df[
        ["concentration", "r", "g", "b", "h", "s", "v", "source", "sheet_name"]
    ].itertuples(index=False, name=None)]
    with get_connection() as conn:
        cur = conn.cursor()
        cur.executemany(sql, records)
        conn.commit()
    return len(records)

def delete_all():
    run_query("DELETE FROM measurements")

# ---------- Model ----------
FEATURES = ["r", "g", "b", "h_sin", "h_cos", "s", "v"]

def model_matrix(df):
    x = df[["r", "g", "b", "h", "s", "v"]].copy()
    rad = np.deg2rad(x["h"].astype(float))
    x["h_sin"] = np.sin(rad)
    x["h_cos"] = np.cos(rad)
    return x[FEATURES].astype(float)

def train_model(df):
    if len(df) < 6:
        raise ValueError("至少需要 6 筆有效標準資料，才能進行初步訓練。")
    y = df["concentration"].astype(float)
    if y.nunique() < 2:
        raise ValueError("訓練資料至少要包含兩種不同的已知濃度。")
    X = model_matrix(df)
    n_splits = min(5, len(df))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    candidates = {
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=1, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=1, random_state=42),
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    }
    results = []
    for name, estimator in candidates.items():
        try:
            pred = cross_val_predict(estimator, X, y, cv=cv)
            rmse = mean_squared_error(y, pred) ** 0.5
            mae = mean_absolute_error(y, pred)
            results.append((rmse, mae, name, estimator))
        except Exception:
            continue
    if not results:
        raise ValueError("模型訓練失敗，請檢查資料。")
    results.sort(key=lambda z: z[0])
    rmse, mae, name, best = results[0]
    best.fit(X, y)
    return best, name, rmse, mae, results

def clamp_prediction(value, y):
    return float(np.clip(value, y.min(), y.max()))

# ---------- UI ----------
st.title("🧪 Copper Sulfate AI")
st.caption("硫酸銅溶液顏色分析與莫耳濃度預測｜研究與教學用途")

with st.sidebar:
    st.header("功能導覽")
    page = st.radio("選擇功能", ["資料匯入", "資料庫", "模型訓練", "未知溶液預測", "使用說明"])
    st.divider()
    st.caption("資料儲存：" + ("PostgreSQL（雲端）" if DATABASE_URL else "SQLite（本機）"))

if page == "資料匯入":
    st.subheader("匯入標準溶液 Excel")
    st.write("可多選 `.xlsx`、`.xls`、`.xlsm`。每筆訓練資料必須有已知濃度 M，以及 R、G、B；若沒有 HSV，程式會由 RGB 計算。")
    files = st.file_uploader("選擇 Excel 檔案（可多選）", type=["xlsx", "xls", "xlsm"], accept_multiple_files=True)
    if files:
        for file in files:
            st.markdown(f"#### 📄 {file.name}")
            try:
                sheets = read_excel_sheets(file)
            except Exception as e:
                st.error(str(e))
                continue
            sheet_name = st.selectbox(f"工作表：{file.name}", list(sheets.keys()), key=f"sheet_{file.name}")
            df = sheets[sheet_name]
            st.dataframe(df.head(8), use_container_width=True)
            st.caption(f"目前讀取 {len(df)} 列、{len(df.columns)} 欄。若標題列不在第一列，請先在 Excel 整理成第一列欄名。")
            options = ["（不使用／自動計算）"] + list(df.columns)
            mapping = {}
            cols = st.columns(4)
            for i, key in enumerate(["r", "g", "b", "m", "h", "s", "v"]):
                guess = guess_column(df.columns, key)
                default = (list(df.columns).index(guess) + 1) if guess in df.columns else 0
                with cols[i % 4]:
                    chosen = st.selectbox(
                        {"r":"R 欄","g":"G 欄","b":"B 欄","m":"已知濃度 M 欄","h":"H 欄（可選）","s":"S 欄（可選）","v":"V 欄（可選）"}[key],
                        options, index=default, key=f"{key}_{file.name}_{sheet_name}"
                    )
                mapping[key] = None if chosen == options[0] else chosen
            if st.button(f"預覽匯入資料：{file.name}", key=f"preview_{file.name}"):
                try:
                    preview = prepare_import(df, mapping, file.name, sheet_name)
                    st.session_state[f"preview_{file.name}"] = preview
                    st.success(f"成功辨識 {len(preview)} 筆有效資料。")
                    st.dataframe(preview.head(20), use_container_width=True)
                except Exception as e:
                    st.error(str(e))
            preview = st.session_state.get(f"preview_{file.name}")
            if preview is not None:
                if st.button(f"確認寫入資料庫：{file.name}", key=f"insert_{file.name}"):
                    count = insert_rows(preview)
                    st.success(f"已新增 {count} 筆資料。")
                    del st.session_state[f"preview_{file.name}"]

elif page == "資料庫":
    st.subheader("已保存的標準資料")
    data = load_data()
    st.metric("資料總筆數", len(data))
    if not data.empty:
        st.dataframe(data, use_container_width=True)
        st.download_button("下載資料庫 CSV 備份", data.drop(columns=["id"]).to_csv(index=False).encode("utf-8-sig"),
                          "copper_sulfate_backup.csv", "text/csv")
        st.warning("刪除資料不可復原。建議先下載備份。")
        confirm = st.checkbox("我確認要清空全部標準資料")
        if st.button("清空資料庫", disabled=not confirm):
            delete_all()
            st.success("資料庫已清空。")
            st.rerun()
    else:
        st.info("目前尚無資料，請先到「資料匯入」上傳標準溶液 Excel。")

elif page == "模型訓練":
    st.subheader("訓練濃度預測模型")
    data = load_data()
    if data.empty:
        st.warning("請先匯入標準資料。")
    else:
        st.write(f"目前資料：**{len(data)} 筆**；濃度種類：**{data['concentration'].nunique()} 種**")
        st.dataframe(data.groupby("concentration").size().rename("筆數").reset_index(), use_container_width=True)
        st.warning("交叉驗證分數是初步估計。若同一份溶液有多次拍照，這些資料並非完全獨立，分數可能過度樂觀；正式使用前請用不同批次的獨立樣本驗證。")
        if st.button("開始訓練／更新模型"):
            try:
                model, name, rmse, mae, results = train_model(data)
                st.session_state["model"] = model
                st.session_state["model_name"] = name
                st.session_state["model_rmse"] = rmse
                st.session_state["model_mae"] = mae
                st.session_state["model_ymin"] = float(data["concentration"].min())
                st.session_state["model_ymax"] = float(data["concentration"].max())
                st.success(f"完成！目前選用：{name}")
                st.metric("交叉驗證 RMSE（M）", f"{rmse:.4f}")
                st.metric("交叉驗證 MAE（M）", f"{mae:.4f}")
                st.dataframe(pd.DataFrame([
                    {"模型": x[2], "RMSE（M）": x[0], "MAE（M）": x[1]} for x in results
                ]), use_container_width=True)
            except Exception as e:
                st.error(str(e))
        if "model" in st.session_state:
            st.info(f"本次工作階段已訓練：{st.session_state['model_name']}。若重新整理或重啟，請重新訓練。")

elif page == "未知溶液預測":
    st.subheader("未知溶液濃度預測")
    st.write("選擇上傳照片或手動輸入 RGB。照片分析會取中央區域平均色彩，請盡量保持光源、背景、容器、距離與曝光一致。")
    mode = st.radio("輸入方式", ["手動輸入 RGB", "上傳照片"])
    rgb = None
    if mode == "手動輸入 RGB":
        c1, c2, c3 = st.columns(3)
        with c1: r = st.number_input("R（0–255）", 0.0, 255.0, 100.0)
        with c2: g = st.number_input("G（0–255）", 0.0, 255.0, 100.0)
        with c3: b = st.number_input("B（0–255）", 0.0, 255.0, 100.0)
        rgb = (r, g, b)
    else:
        photo = st.file_uploader("上傳未知溶液照片", type=["png", "jpg", "jpeg"])
        if photo:
            image = Image.open(photo).convert("RGB")
            st.image(image, caption="上傳照片", use_container_width=True)
            arr = np.asarray(image)
            h0, w0, _ = arr.shape
            crop = arr[int(h0*0.35):int(h0*0.65), int(w0*0.35):int(w0*0.65), :]
            if crop.size:
                rgb = tuple(np.mean(crop.reshape(-1, 3), axis=0))
                st.write("中央區域平均 RGB：", tuple(round(x, 1) for x in rgb))
    if rgb:
        hsv = rgb_to_hsv(*rgb)
        st.write("換算 HSV：", {"H（度）": round(hsv[0], 2), "S（%）": round(hsv[1], 2), "V（%）": round(hsv[2], 2)})
        if st.button("預測莫耳濃度"):
            data = load_data()
            if data.empty or data["concentration"].nunique() < 2:
                st.error("資料庫至少要有兩種不同已知濃度，才能訓練預測。")
            else:
                try:
                    model, name, rmse, mae, _ = train_model(data)
                    X = pd.DataFrame([{
                        "r": rgb[0], "g": rgb[1], "b": rgb[2],
                        "h": hsv[0], "s": hsv[1], "v": hsv[2]
                    }])
                    prediction = float(model.predict(model_matrix(X))[0])
                    prediction = clamp_prediction(prediction, data["concentration"])
                    st.success(f"預測濃度：約 **{prediction:.4f} M**")
                    st.caption(f"模型：{name}｜交叉驗證 RMSE：{rmse:.4f} M。此值是估計，不是實驗室定量結果。")
                except Exception as e:
                    st.error(str(e))

else:
    st.subheader("使用說明")
    st.markdown("""
1. 在「資料匯入」上傳標準溶液 Excel。
2. 選擇工作表，確認 R、G、B 與已知濃度 M 欄位配對正確。
3. 按「預覽匯入資料」，檢查資料，再按「確認寫入資料庫」。
4. 到「模型訓練」查看各濃度筆數並訓練模型。
5. 到「未知溶液預測」手動輸入 RGB 或上傳照片。
6. 定期到「資料庫」下載 CSV 備份。

**Excel 格式要求**
- 至少包含 R、G、B 三個數值欄位，以及每筆資料對應的已知莫耳濃度 M。
- HSV 欄位可有可無；若缺少，系統會由 RGB 計算。
- 欄位名稱可不同，請在匯入時手動確認欄位配對。
- 每列代表一筆測量資料；請避免把說明文字或圖表標題混在資料列中。

**重要限制**
- 網站不可能從只有 RGB/HSV、完全沒有濃度標籤的資料中學會莫耳濃度。
- 照片顏色受光源、相機白平衡、曝光、容器和背景影響；建議固定拍攝條件並使用空白校正。
- 本工具是教學／研究用預測工具，不能取代經驗證的分析化學方法。
""")
