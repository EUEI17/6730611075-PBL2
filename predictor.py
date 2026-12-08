"""
predictor.py — โมดูลพยากรณ์ PM2.5 ล่วงหน้า 6 ชั่วโมง

ขั้นตอน:
  1) เติมค่า PM2.5 ที่หาย "เฉพาะช่วงที่หายต่อเนื่องไม่เกิน MAX_GAP ชม." ด้วย forward-fill
  2) สร้างฟีเจอร์: hour/month แบบ sin-cos และ one-hot ทิศลม (NW, NE, SE, cv)
  3) MinMax scaling ด้วยค่า min/max จากชุด Train (เก็บใน scaler_params.json)
  4) สร้างหน้าต่างย้อนหลัง LOOKBACK ชม. แล้วให้โมเดลทำนายค่า PM2.5 ที่เวลา t + HORIZON
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(BASE, "artifacts")

RAW_COLS = ["pm2.5", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]

# ระดับคุณภาพอากาศตามเกณฑ์ US EPA (ปรับปรุง พ.ค. 2024) — ใช้ค่ารายชั่วโมงเทียบโดยประมาณ
AQI_LEVELS = [
    (9.0, "ดี (Good)", "#2e9e5b"),
    (35.4, "ปานกลาง (Moderate)", "#d9b300"),
    (55.4, "มีผลต่อกลุ่มเสี่ยง (Unhealthy for Sensitive)", "#f28c28"),
    (125.4, "มีผลต่อสุขภาพ (Unhealthy)", "#d64545"),
    (225.4, "มีผลต่อสุขภาพมาก (Very Unhealthy)", "#8e44ad"),
    (float("inf"), "อันตราย (Hazardous)", "#7b1e3a"),
]


def aqi_level(v: float):
    """คืน (ชื่อระดับ, สี) ของค่า PM2.5 (µg/m³)"""
    for upper, name, color in AQI_LEVELS:
        if v <= upper:
            return name, color
    return AQI_LEVELS[-1][1], AQI_LEVELS[-1][2]


class Predictor:
    def __init__(self, art_dir: str = ART):
        # import ที่นี่เพื่อให้หน้าแอปโหลดเร็วและแสดง error ได้ชัดเจนถ้า TensorFlow มีปัญหา
        from tensorflow import keras

        with open(os.path.join(art_dir, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        with open(os.path.join(art_dir, "scaler_params.json"), encoding="utf-8") as f:
            sp = json.load(f)
        self.num_cols = self.cfg["num_cols"]
        assert sp["columns"] == self.num_cols, "ลำดับคอลัมน์ของ scaler ไม่ตรงกับ config"
        self.s_min = np.array(sp["data_min"], dtype="float64")
        self.s_rng = np.array(sp["data_range"], dtype="float64")

        self.features = self.cfg["features"]
        self.wind = self.cfg["wind_categories"]
        self.lookback = int(self.cfg["lookback"])
        self.horizon = int(self.cfg["horizon"])
        self.max_gap = int(self.cfg["max_gap"])
        self.target_idx = int(self.cfg["target_idx"])
        self.pm_min = float(self.cfg["pm_min"])
        self.pm_range = float(self.cfg["pm_range"])

        self.model = keras.models.load_model(os.path.join(art_dir, "best_model.keras"))

    # ------------------------------------------------------------------ preprocessing
    def _fill_short_gaps(self, s: pd.Series) -> pd.Series:
        na = s.isna()
        grp = (na != na.shift()).cumsum()
        gap_len = na.groupby(grp).transform("sum")
        return s.ffill().where(~(na & (gap_len > self.max_gap)), np.nan)

    def make_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """raw: index = datetime รายชั่วโมง, คอลัมน์ตาม RAW_COLS → DataFrame ฟีเจอร์ (สเกลแล้ว) + pm25_observed"""
        d = raw[RAW_COLS].copy()
        d["pm2.5"] = pd.to_numeric(d["pm2.5"], errors="coerce")
        d["pm25_observed"] = d["pm2.5"].notna()
        d["pm2.5"] = self._fill_short_gaps(d["pm2.5"])
        h, m = d.index.hour, d.index.month
        d["hour_sin"] = np.sin(2 * np.pi * h / 24)
        d["hour_cos"] = np.cos(2 * np.pi * h / 24)
        d["month_sin"] = np.sin(2 * np.pi * (m - 1) / 12)
        d["month_cos"] = np.cos(2 * np.pi * (m - 1) / 12)
        for w in self.wind:
            d["wd_" + w] = (d["cbwd"] == w).astype(float)
        # MinMax scaling (ใช้ค่าจาก Train เท่านั้น เหมือนตอนเทรน)
        vals = d[self.num_cols].astype("float64").values
        d[self.num_cols] = (vals - self.s_min) / self.s_rng
        return d[self.features + ["pm25_observed"]]

    def to_ugm3(self, v):
        return np.asarray(v) * self.pm_range + self.pm_min

    # ------------------------------------------------------------------ windows
    def make_windows(self, feat: pd.DataFrame):
        """สร้างหน้าต่างเลื่อน (sliding window) ทุกตำแหน่ง → X, ค่าจริง y (µg/m³; NaN ถ้าไม่ได้วัดจริง),
        เวลาสุดท้ายของหน้าต่าง (t) และเวลาเป้าหมาย (t+HORIZON), mask ว่าหน้าต่างใช้ได้ (ไม่มี NaN)"""
        from numpy.lib.stride_tricks import sliding_window_view

        arr = feat[self.features].values.astype(np.float32)
        obs = feat["pm25_observed"].values
        n = len(arr) - self.lookback - self.horizon + 1
        if n <= 0:
            return None
        X = sliding_window_view(arr, self.lookback, axis=0)[:n].transpose(0, 2, 1)
        tgt = np.arange(n) + self.lookback - 1 + self.horizon
        y_scaled = arr[tgt, self.target_idx]
        y = np.where(obs[tgt], self.to_ugm3(y_scaled), np.nan)
        t_end = feat.index[np.arange(n) + self.lookback - 1]
        t_tgt = feat.index[tgt]
        ok = ~np.isnan(X).any(axis=(1, 2))
        return X, y, t_end, t_tgt, ok

    # ------------------------------------------------------------------ prediction
    def predict_scaled_windows(self, X: np.ndarray) -> np.ndarray:
        p = self.model.predict(X, batch_size=512, verbose=0).ravel()
        return np.clip(self.to_ugm3(p), 0, None)

    def predict_series(self, raw: pd.DataFrame) -> pd.DataFrame:
        """พยากรณ์ทุกหน้าต่างที่ใช้ได้ในช่วงข้อมูล raw → DataFrame (time_end, time_target, pred, actual, naive, ma6)"""
        feat = self.make_features(raw)
        res = self.make_windows(feat)
        if res is None:
            return pd.DataFrame()
        X, y, t_end, t_tgt, ok = res
        pred = np.full(len(X), np.nan)
        if ok.any():
            pred[ok] = self.predict_scaled_windows(X[ok])
        pm = self.to_ugm3(X[:, :, self.target_idx])
        return pd.DataFrame(
            {
                "time_end": t_end,
                "time_target": t_tgt,
                "pred": pred,
                "actual": y,
                "naive": pm[:, -1],
                "ma6": pm[:, -6:].mean(axis=1),
            }
        )

    def predict_one(self, raw48: pd.DataFrame):
        """พยากรณ์จากข้อมูลย้อนหลัง LOOKBACK ชม. ชุดเดียว (index ต้องต่อเนื่องรายชั่วโมง)
        คืน (pred µg/m³, เวลาเป้าหมาย) หรือ raise ValueError พร้อมข้อความอธิบาย"""
        if len(raw48) != self.lookback:
            raise ValueError(f"ต้องมีข้อมูลย้อนหลัง {self.lookback} ชั่วโมง (ตอนนี้มี {len(raw48)} แถว)")
        diffs = np.diff(raw48.index.values).astype("timedelta64[h]").astype(int)
        if not (diffs == 1).all():
            raise ValueError("เวลาต้องเรียงต่อเนื่องทีละ 1 ชั่วโมง")
        bad = [c for c in ["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"] if raw48[c].isna().any()]
        if bad:
            raise ValueError("มีค่าว่างในคอลัมน์: " + ", ".join(bad))
        if not raw48["cbwd"].isin(self.wind).all():
            raise ValueError("ทิศลม (cbwd) ต้องเป็นหนึ่งใน " + ", ".join(self.wind))
        feat = self.make_features(raw48)
        X = feat[self.features].values.astype(np.float32)[None, :, :]
        if np.isnan(X).any():
            raise ValueError(
                f"ค่า PM2.5 หายต่อเนื่องเกิน {self.max_gap} ชม. หรือหายตั้งแต่ชั่วโมงแรก จึงเติมไม่ได้ — กรอกค่า PM2.5 เพิ่ม"
            )
        pred = float(self.predict_scaled_windows(X)[0])
        t_target = raw48.index[-1] + pd.Timedelta(hours=self.horizon)
        return pred, t_target


def load_demo_data() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(ART, "demo_data_2014.csv"), index_col=0, parse_dates=True)
    d.index.name = "datetime"
    return d


def metrics(y_true, y_pred) -> dict:
    """ตัวชี้วัดเหมือนฟังก์ชัน evaluate ในโน้ตบุ๊ก (MAPE คิดเฉพาะค่าจริง >= 1)"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    err = y_pred - y_true
    m = y_true >= 1
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE(%)": float(np.mean(np.abs(err[m] / y_true[m])) * 100),
        "R2": float(1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)),
    }
