"""
PM2.5 Forecast Dashboard — Project 2: Sequential Learning
แอปพยากรณ์ PM2.5 ล่วงหน้า 6 ชั่วโมง ด้วยโมเดล GRU (ใช้ข้อมูลย้อนหลัง 48 ชั่วโมง)
รัน:  streamlit run app.py
"""
import io
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predictor import (ART, AQI_LEVELS, RAW_COLS, Predictor, aqi_level,
                       load_demo_data, metrics)

st.set_page_config(page_title="PM2.5 Forecast (GRU)", page_icon="🌫️", layout="wide")

# สีกราฟ (แยกด้วยรูปแบบเส้น/สัญลักษณ์ด้วย ไม่พึ่งสีอย่างเดียว)
C_ACT, C_PRED, C_BASE = "#4C78A8", "#E8742A", "#8A8F98"


# ------------------------------------------------------------------ โหลดทรัพยากร (cache)
@st.cache_resource(show_spinner="กำลังโหลดโมเดล GRU ...")
def get_predictor() -> Predictor:
    return Predictor()


@st.cache_data
def get_demo() -> pd.DataFrame:
    return load_demo_data()


@st.cache_data(show_spinner="กำลังพยากรณ์ย้อนหลังทั้งปี 2014 ...")
def get_all_predictions() -> pd.DataFrame:
    return get_predictor().predict_series(get_demo())


@st.cache_data
def get_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(ART, name))


try:
    P = get_predictor()
except Exception as e:  # แสดงสาเหตุให้ชัดเจนแทนหน้าขาว
    st.error(f"โหลดโมเดลไม่สำเร็จ: {e}")
    st.info("ตรวจสอบว่าติดตั้ง TensorFlow 2.21 / Keras 3 และมีโฟลเดอร์ artifacts/ ครบ")
    st.stop()

RAW = get_demo()
LB, HZ = P.lookback, P.horizon
T_FIRST = RAW.index[LB - 1]          # เวลาแรกที่มีข้อมูลย้อนหลังครบ 48 ชม.
T_LAST = RAW.index[-1]
TRAIN_LO = dict(zip(P.num_cols, P.s_min))
TRAIN_HI = dict(zip(P.num_cols, P.s_min + P.s_rng))


# ------------------------------------------------------------------ ฟังก์ชันช่วย
def level_badge(v: float) -> str:
    name, color = aqi_level(v)
    return (f"<span style='background:{color};color:#fff;padding:4px 12px;border-radius:14px;"
            f"font-weight:600;font-size:0.95rem'>{name}</span>")


def style_layout(fig: go.Figure, title: str = "", h: int = 420, ytitle: str = "PM2.5 (µg/m³)") -> go.Figure:
    fig.update_layout(title=title, height=h, hovermode="x unified", yaxis_title=ytitle,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
    return fig


def window_at(t_end: pd.Timestamp) -> pd.DataFrame:
    return RAW.loc[t_end - pd.Timedelta(hours=LB - 1): t_end].copy()


def history_figure(win: pd.DataFrame, t_target, pred, actual=None, naive=None, ma6=None,
                   compare: pd.DataFrame | None = None, pred2=None, title="") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=win.index, y=win["pm2.5"], name="PM2.5 ที่วัดได้ (48 ชม.ย้อนหลัง)",
                             mode="lines", line=dict(color=C_ACT, width=2)))
    if compare is not None:
        fig.add_trace(go.Scatter(x=compare.index, y=compare["pm2.5"], name="ข้อมูลหลังปรับเงื่อนไข",
                                 mode="lines", line=dict(color=C_PRED, width=2, dash="dot")))
    t_end = win.index[-1]
    fig.add_vrect(x0=t_end, x1=t_target, fillcolor=C_BASE, opacity=0.10, line_width=0,
                  annotation_text=f"ล่วงหน้า {HZ} ชม.", annotation_position="top left")
    last = win["pm2.5"].dropna()
    if len(last):
        fig.add_trace(go.Scatter(x=[last.index[-1], t_target], y=[last.iloc[-1], pred], mode="lines",
                                 line=dict(color=C_PRED, width=1.5, dash="dash"), showlegend=False,
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[t_target], y=[pred], name="ค่าพยากรณ์ (GRU)", mode="markers",
                             marker=dict(color=C_PRED, size=14, symbol="diamond",
                                         line=dict(color="white", width=1))))
    if pred2 is not None:
        fig.add_trace(go.Scatter(x=[t_target], y=[pred2], name="ค่าพยากรณ์หลังปรับเงื่อนไข", mode="markers",
                                 marker=dict(color=C_PRED, size=13, symbol="diamond-open",
                                             line=dict(color=C_PRED, width=2))))
    if actual is not None and not np.isnan(actual):
        fig.add_trace(go.Scatter(x=[t_target], y=[actual], name="ค่าจริง", mode="markers",
                                 marker=dict(color=C_ACT, size=12, symbol="circle",
                                             line=dict(color="white", width=1))))
    if naive is not None:
        fig.add_trace(go.Scatter(x=[t_target], y=[naive], name="Baseline: Naïve", mode="markers",
                                 marker=dict(color=C_BASE, size=10, symbol="x")))
    if ma6 is not None:
        fig.add_trace(go.Scatter(x=[t_target], y=[ma6], name="Baseline: Moving Avg 6h", mode="markers",
                                 marker=dict(color=C_BASE, size=10, symbol="square-open")))
    return style_layout(fig, title)


# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("⚙️ เลือกช่วงเวลา")
    st.caption("เลือก “เวลาปัจจุบัน” (ชั่วโมงสุดท้ายของข้อมูลย้อนหลัง) แล้วโมเดลจะพยากรณ์ล่วงหน้า "
               f"{HZ} ชั่วโมง โดยดูข้อมูลย้อนหลัง {LB} ชั่วโมง")
    d_default = pd.Timestamp("2014-02-10").date()
    sel_date = st.date_input("วันที่", value=d_default,
                             min_value=(T_FIRST + pd.Timedelta(hours=1)).date(),
                             max_value=T_LAST.date(), format="YYYY-MM-DD")
    sel_hour = st.slider("ชั่วโมง (0–23)", 0, 23, 12)
    t_now = pd.Timestamp(sel_date) + pd.Timedelta(hours=sel_hour)
    if t_now < T_FIRST:
        t_now = T_FIRST
    st.markdown(f"**เวลาปัจจุบัน:** `{t_now:%Y-%m-%d %H:00}`  \n"
                f"**เวลาเป้าหมาย:** `{t_now + pd.Timedelta(hours=HZ):%Y-%m-%d %H:00}`")
    st.divider()
    st.markdown("**โมเดล:** " + P.cfg["best_model"])
    st.markdown(f"**Test RMSE:** {P.cfg['test_metrics']['RMSE']:.2f} µg/m³  \n"
                f"**Test MAE:** {P.cfg['test_metrics']['MAE']:.2f} µg/m³  \n"
                f"**Test R²:** {P.cfg['test_metrics']['R2']:.3f}")
    st.caption("ข้อมูล: Beijing PM2.5 (US Embassy), UCI ML Repository — Chen, S. (2015) "
               "[doi:10.24432/C5JS49](https://doi.org/10.24432/C5JS49)")

st.title("🌫️ พยากรณ์ PM2.5 ล่วงหน้า 6 ชั่วโมง")
st.caption("Project 2: Sequential Learning — โมเดล GRU เรียนรู้จากข้อมูลอนุกรมเวลารายชั่วโมงของกรุงปักกิ่ง (2010–2014)")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 พยากรณ์", "🧪 ลองปรับเงื่อนไข (What-if)",
                                   "📈 ย้อนหลังทั้งช่วงเทียบ Baseline", "📊 ผลการทดลองและข้อจำกัด"])

# ================================================================== TAB 1
with tab1:
    win = window_at(t_now)
    try:
        pred, t_tgt = P.predict_one(win)
    except ValueError as e:
        st.error(f"พยากรณ์ไม่ได้ ณ เวลานี้: {e}")
        st.info("ลองเลือกเวลาอื่น — ข้อมูลช่วงนี้ในชุดข้อมูลมีค่า PM2.5 หายต่อเนื่องนาน")
    else:
        actual = RAW["pm2.5"].get(t_tgt, np.nan)
        pm_hist = P.to_ugm3(P.make_features(win)["pm2.5"].values)   # หลังเติมช่วงสั้น ใช้คิด baseline
        naive, ma6 = float(pm_hist[-1]), float(np.mean(pm_hist[-6:]))
        lvl_name, _ = aqi_level(pred)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"ค่าพยากรณ์ ({t_tgt:%d/%m %H:00})", f"{pred:.1f} µg/m³",
                  delta=f"{pred - naive:+.1f} เทียบค่าล่าสุด", delta_color="off")
        c2.metric(f"ค่าล่าสุดที่วัดได้ ({t_now:%d/%m %H:00})", f"{naive:.1f} µg/m³")
        if not np.isnan(actual):
            c3.metric("ค่าจริงที่เวลาเป้าหมาย", f"{actual:.1f} µg/m³")
            c4.metric("ความคลาดเคลื่อนสัมบูรณ์", f"{abs(pred - actual):.1f} µg/m³",
                      delta=f"Naïve พลาด {abs(naive - actual):.1f}", delta_color="off")
        else:
            c3.metric("ค่าจริงที่เวลาเป้าหมาย", "ไม่มีข้อมูล")
            c4.metric("ความคลาดเคลื่อน", "—")
        st.markdown("ระดับคุณภาพอากาศที่พยากรณ์: " + level_badge(pred), unsafe_allow_html=True)
        st.caption("ระดับอ้างอิงเกณฑ์ US EPA AQI (ปรับปรุง พ.ค. 2024) ซึ่งกำหนดจากค่าเฉลี่ย 24 ชม. — "
                   "ที่นี่ใช้กับค่ารายชั่วโมงเพื่อประกอบการอ่านผลเท่านั้น")

        st.plotly_chart(history_figure(win, t_tgt, pred, actual, naive, ma6,
                                       title=f"ข้อมูลย้อนหลัง {LB} ชม. และค่าพยากรณ์ล่วงหน้า {HZ} ชม."),
                        width="stretch")

        with st.expander("ดูข้อมูลย้อนหลัง 48 ชั่วโมงที่โมเดลใช้ (ตาราง)"):
            st.dataframe(win.reset_index().rename(columns={"datetime": "เวลา"}), hide_index=True,
                         width="stretch", height=300)
        with st.expander("ตารางเปรียบเทียบวิธีพยากรณ์ ณ เวลานี้"):
            rows = [("GRU (โมเดลหลัก)", pred), ("Naïve (ใช้ค่าล่าสุด)", naive), ("Moving Avg 6 ชม.", ma6)]
            cmp_df = pd.DataFrame(rows, columns=["วิธี", "ค่าพยากรณ์ (µg/m³)"])
            if not np.isnan(actual):
                cmp_df["คลาดเคลื่อน (µg/m³)"] = (cmp_df["ค่าพยากรณ์ (µg/m³)"] - actual).round(1)
            cmp_df["ค่าพยากรณ์ (µg/m³)"] = cmp_df["ค่าพยากรณ์ (µg/m³)"].round(1)
            st.dataframe(cmp_df, hide_index=True, width="stretch")
            st.caption("ผลจากจุดเดียวไม่ได้บอกว่าวิธีใดดีกว่า — ดูตัวชี้วัดทั้งปีในแท็บ “ย้อนหลังทั้งช่วง” และ “ผลการทดลอง”")

# ================================================================== TAB 2
with tab2:
    st.subheader("ลองปรับเงื่อนไขแล้วดูว่าค่าพยากรณ์เปลี่ยนอย่างไร")
    st.caption("เริ่มจากข้อมูลจริง 48 ชม. ย้อนหลังของเวลาที่เลือกในแถบด้านซ้าย จากนั้นปรับด้วยตัวเลื่อน "
               "หรือแก้ตัวเลขในตารางโดยตรงได้ — ผลที่ได้เป็น “ความไวของโมเดลต่อข้อมูลนำเข้า” "
               "ไม่ใช่การพิสูจน์เหตุและผลในโลกจริง")
    base = window_at(t_now)

    c1, c2, c3, c4 = st.columns(4)
    f_pm = c1.slider("ปรับ PM2.5 ย้อนหลัง (เท่า)", 0.25, 2.0, 1.0, 0.05)
    f_ws = c2.slider("ปรับความเร็วลม Iws (เท่า)", 0.25, 3.0, 1.0, 0.05)
    d_tp = c3.slider("ปรับอุณหภูมิ (°C)", -10, 10, 0)
    w_ov = c4.selectbox("ทิศลม (ทุกชั่วโมง)", ["ตามข้อมูลจริง"] + P.wind)

    scen = base.copy()
    scen["pm2.5"] = scen["pm2.5"] * f_pm
    scen["Iws"] = (scen["Iws"] * f_ws).clip(lower=TRAIN_LO["Iws"])
    scen["TEMP"] = scen["TEMP"] + d_tp
    if w_ov != "ตามข้อมูลจริง":
        scen["cbwd"] = w_ov

    st.markdown("**ตารางข้อมูลนำเข้า (แก้ไขได้)**")
    ed_in = scen.reset_index().rename(columns={"datetime": "เวลา"})
    ed_key = f"ed_{t_now}_{f_pm}_{f_ws}_{d_tp}_{w_ov}"
    edited = st.data_editor(
        ed_in, key=ed_key, hide_index=True, width="stretch", height=300, disabled=["เวลา"],
        column_config={"cbwd": st.column_config.SelectboxColumn("cbwd (ทิศลม)", options=P.wind, required=True),
                       "pm2.5": st.column_config.NumberColumn("pm2.5", min_value=0.0, format="%.1f")})
    scen_final = edited.rename(columns={"เวลา": "datetime"}).set_index("datetime")
    scen_final.index = pd.to_datetime(scen_final.index)

    try:
        p_base, t_tgt2 = P.predict_one(base)
        p_scen, _ = P.predict_one(scen_final)
    except ValueError as e:
        st.error(f"พยากรณ์ไม่ได้: {e}")
    else:
        out = [c for c in P.num_cols if c != "pm2.5" and
               ((scen_final[c] < TRAIN_LO[c]).any() or (scen_final[c] > TRAIN_HI[c]).any())]
        if out:
            st.warning("มีค่าในคอลัมน์ " + ", ".join(out) + " อยู่นอกช่วงที่โมเดลเคยเห็นตอนเทรน — ผลพยากรณ์อาจไม่น่าเชื่อถือ")
        if (scen_final["pm2.5"] > TRAIN_HI["pm2.5"]).any():
            st.warning("ค่า PM2.5 สูงกว่าค่าสูงสุดในชุดเทรน — โมเดลอาจประเมินต่ำกว่าจริง")
        m1, m2, m3 = st.columns(3)
        m1.metric("พยากรณ์จากข้อมูลจริง", f"{p_base:.1f} µg/m³")
        m2.metric("พยากรณ์หลังปรับเงื่อนไข", f"{p_scen:.1f} µg/m³",
                  delta=f"{p_scen - p_base:+.1f} µg/m³", delta_color="off")
        m3.markdown("ระดับหลังปรับ:<br>" + level_badge(p_scen), unsafe_allow_html=True)
        st.plotly_chart(history_figure(base, t_tgt2, p_base, compare=scen_final, pred2=p_scen,
                                       title="เปรียบเทียบก่อน/หลังปรับเงื่อนไข"), width="stretch")

    with st.expander("📤 หรืออัปโหลดข้อมูลของตัวเองเป็นไฟล์ CSV"):
        st.markdown(f"ไฟล์ต้องมีคอลัมน์ `datetime, {', '.join(RAW_COLS)}` เรียงเวลารายชั่วโมงต่อเนื่อง "
                    f"อย่างน้อย {LB} แถว (ระบบใช้ {LB} แถวสุดท้าย) · ทิศลม `cbwd` ∈ {{{', '.join(P.wind)}}}")
        tmpl = io.StringIO()
        base.reset_index().to_csv(tmpl, index=False)
        st.download_button("ดาวน์โหลดไฟล์ตัวอย่าง (48 ชม.)", tmpl.getvalue(), "template_48h.csv", "text/csv")
        up = st.file_uploader("เลือกไฟล์ CSV", type="csv")
        if up is not None:
            try:
                u = pd.read_csv(up)
                miss = [c for c in ["datetime"] + RAW_COLS if c not in u.columns]
                if miss:
                    raise ValueError("ไม่พบคอลัมน์: " + ", ".join(miss))
                u["datetime"] = pd.to_datetime(u["datetime"])
                u = u.set_index("datetime").sort_index().tail(LB)
                p_up, t_up = P.predict_one(u)
                st.success(f"พยากรณ์ PM2.5 ที่ {t_up:%Y-%m-%d %H:00} = **{p_up:.1f} µg/m³**")
                st.markdown("ระดับ: " + level_badge(p_up), unsafe_allow_html=True)
                st.plotly_chart(history_figure(u, t_up, p_up, title="ข้อมูลที่อัปโหลดและค่าพยากรณ์"),
                                width="stretch")
            except Exception as e:
                st.error(f"อ่านไฟล์/พยากรณ์ไม่สำเร็จ: {e}")

# ================================================================== TAB 3
with tab3:
    st.subheader("พยากรณ์ย้อนหลังทั้งปี 2014 (Test Set) เทียบกับ Baseline")
    allp = get_all_predictions()
    valid = allp.dropna(subset=["pred", "actual"])
    d0, d1 = valid["time_target"].min().date(), valid["time_target"].max().date()
    r = st.date_input("เลือกช่วงวันที่ (ตามเวลาเป้าหมาย)", value=(d0, d1),
                      min_value=d0, max_value=d1, format="YYYY-MM-DD")
    if isinstance(r, tuple) and len(r) == 2:
        a, b = pd.Timestamp(r[0]), pd.Timestamp(r[1]) + pd.Timedelta(hours=23)
        sub = valid[(valid["time_target"] >= a) & (valid["time_target"] <= b)]
        if len(sub) < 2:
            st.warning("ช่วงที่เลือกมีข้อมูลน้อยเกินไป")
        else:
            show_base = st.checkbox("แสดงเส้น Baseline: Naïve", value=False)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sub["time_target"], y=sub["actual"], name="ค่าจริง", mode="lines",
                                     line=dict(color=C_ACT, width=2)))
            fig.add_trace(go.Scatter(x=sub["time_target"], y=sub["pred"], name="GRU พยากรณ์ล่วงหน้า 6 ชม.",
                                     mode="lines", line=dict(color=C_PRED, width=2)))
            if show_base:
                fig.add_trace(go.Scatter(x=sub["time_target"], y=sub["naive"], name="Naïve",
                                         mode="lines", line=dict(color=C_BASE, width=1.5, dash="dash")))
            st.plotly_chart(style_layout(fig, f"ค่าจริงเทียบค่าพยากรณ์ ({len(sub):,} จุดข้อมูล)"), width="stretch")

            mt = pd.DataFrame({"GRU (โมเดลหลัก)": metrics(sub["actual"], sub["pred"]),
                               "Naïve (last value)": metrics(sub["actual"], sub["naive"]),
                               "Moving Avg (6h)": metrics(sub["actual"], sub["ma6"])}).T.round(3)
            st.markdown("**ตัวชี้วัดในช่วงที่เลือก**")
            st.dataframe(mt, width="stretch")
            if len(sub) < 500:
                st.caption("ช่วงสั้นมีความแปรปรวนสูง ตัวชี้วัดอาจต่างจากผลทั้งปี — ดูผลทั้งปีที่แท็บ “ผลการทดลอง”")

            with st.expander("ดาวน์โหลดผลพยากรณ์ของช่วงนี้ (CSV)"):
                st.download_button("ดาวน์โหลด CSV", sub.round({"pred": 2, "actual": 2, "naive": 2, "ma6": 2}).to_csv(index=False), "forecast_range.csv", "text/csv")

# ================================================================== TAB 4
with tab4:
    st.subheader("ผลการทดลองบน Test Set (ปี 2014)")
    final = get_csv("final_test_results.csv").set_index("model")
    st.dataframe(final.round(3), width="stretch")
    gain_rmse = (1 - final.iloc[-1]["RMSE"] / final.loc["Naive (last value)", "RMSE"]) * 100
    gain_mae = (1 - final.iloc[-1]["MAE"] / final.loc["Naive (last value)", "MAE"]) * 100
    st.markdown(f"เมื่อเทียบกับ Naïve โมเดลที่ดีที่สุดลด RMSE ได้ **{gain_rmse:.1f}%** และ MAE ได้ **{gain_mae:.1f}%**")
    fig = go.Figure()
    for k, col in [("MAE", "#4C78A8"), ("RMSE", "#E8742A")]:
        fig.add_trace(go.Bar(x=final.index, y=final[k], name=k, marker_color=col, text=final[k].round(1),
                             textposition="outside"))
    fig.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="µg/m³", legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig, width="stretch")

    st.subheader("การทดลองปรับ Hyperparameters (เรียงตาม Validation RMSE)")
    ex = get_csv("experiment_results.csv")
    st.dataframe(ex.round(3), hide_index=True, width="stretch")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=ex["model"], y=ex["val_RMSE"], name="Validation RMSE", marker_color="#4C78A8"))
    fig2.add_trace(go.Bar(x=ex["model"], y=ex["test_RMSE"], name="Test RMSE", marker_color="#E8742A"))
    fig2.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="RMSE (µg/m³)",
                       legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig2, width="stretch")
    st.caption("ผลต่างระหว่างโมเดลน้อย (Test RMSE 53.2–55.6) และรันเพียง 1 seed จึงไม่ควรสรุปว่า GRU ดีกว่า LSTM อย่างชัดเจน")

    st.subheader("โมเดลพลาดที่ระดับ PM2.5 ใด")
    v = get_all_predictions().dropna(subset=["pred", "actual"]).copy()
    v["err"] = v["pred"] - v["actual"]
    v["level"] = pd.cut(v["actual"], [0, 35, 75, 150, 250, 1000], right=False,
                        labels=["0–35 (ต่ำ)", "35–75", "75–150", "150–250", ">250 (รุนแรง)"])
    lv = v.groupby("level", observed=True).agg(จำนวน=("actual", "size"), MAE=("err", lambda s: s.abs().mean()),
                                              bias_เฉลี่ย=("err", "mean")).round(2)
    c1, c2 = st.columns([1, 1.4])
    c1.dataframe(lv, width="stretch")
    fig3 = go.Figure(go.Bar(x=lv.index.astype(str), y=lv["bias_เฉลี่ย"],
                            marker_color=["#4C78A8" if x >= 0 else "#E8742A" for x in lv["bias_เฉลี่ย"]],
                            text=lv["bias_เฉลี่ย"], textposition="outside"))
    fig3.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), title="ค่าเอนเอียงเฉลี่ย (พยากรณ์ − จริง)",
                       yaxis_title="µg/m³")
    c2.plotly_chart(fig3, width="stretch")
    st.markdown("โมเดลมีแนวโน้ม **พยากรณ์สูงเกินจริงเมื่อฝุ่นต่ำ** และ **ต่ำเกินจริงเมื่อฝุ่นสูงมาก** (ถูกดึงเข้าหาค่าเฉลี่ย) "
                "และตามจังหวะที่ค่าพุ่งหรือดิ่งอย่างรวดเร็วไม่ทัน")

    with st.expander("🧠 โครงสร้างโมเดลและการเตรียมข้อมูล"):
        st.markdown(f"""
- **โครงสร้าง:** Input (48×15) → GRU 64 หน่วย → Dropout 0.2 → Dense 32 (ReLU) → Dense 1 · Adam (lr=1e‑3) · loss = MSE
- **ฟีเจอร์ 15 ตัว:** PM2.5, DEWP, TEMP, PRES, Iws, Is, Ir, one‑hot ทิศลม (NW/NE/SE/cv), hour sin‑cos, month sin‑cos
- **เติมค่าหาย:** forward‑fill เฉพาะช่วงที่หายต่อเนื่อง ≤ {P.max_gap} ชม.; ช่วงที่ยาวกว่าไม่เติม และตัดหน้าต่างนั้นออก
- **Scaling:** MinMax โดยใช้ค่า min/max จากชุด Train เท่านั้น (กัน data leakage)
- **แบ่งข้อมูลตามเวลา:** Train 2010–2012 · Validation 2013 · Test 2014
- **เป้าหมาย:** PM2.5 ที่เวลา t+{HZ} ชม. · **Baseline:** Naïve (ค่าล่าสุด) และ Moving Average 6 ชม.
- **เลือกโมเดล** จาก Validation RMSE เท่านั้น แล้วรายงานผล Test ครั้งเดียว
""")

    st.subheader("⚠️ ข้อจำกัดและการใช้งานอย่างรับผิดชอบ (Responsible AI)")
    st.markdown(f"""
- **ไม่ใช่เครื่องมือเตือนภัยทางการ:** ผลพยากรณ์มีความคลาดเคลื่อนเฉลี่ยราว {P.cfg['test_metrics']['MAE']:.0f} µg/m³ และ R² ≈ {P.cfg['test_metrics']['R2']:.2f}
  ห้ามใช้ตัดสินใจด้านสุขภาพหรือความปลอดภัยเพียงลำพัง ควรตรวจสอบกับข้อมูลตรวจวัดจริงจากหน่วยงานทางการ
- **ข้อมูลเฉพาะพื้นที่และช่วงเวลา:** เทรนจากสถานีเดียวในปักกิ่ง ปี 2010–2014 อาจใช้กับเมืองอื่นหรือปัจจุบันไม่ได้ (data drift)
- **ช่วงฝุ่นสูงรุนแรง** โมเดลมักพยากรณ์ต่ำกว่าจริงมาก ซึ่งเป็นช่วงที่ผลกระทบสูงสุด — ควรระวังเป็นพิเศษ
- **ค่าที่หาย:** ไม่ได้เติมช่วงที่หายนานเกิน {P.max_gap} ชม. จึงไม่สามารถพยากรณ์ในบางช่วงได้ (แอปจะแจ้งเตือน)
- **What‑if:** แสดงความไวของโมเดล ไม่ใช่ความสัมพันธ์เชิงเหตุผล และค่านอกช่วงเทรนจะเชื่อถือไม่ได้
- **ความเป็นส่วนตัว:** ข้อมูลที่ใช้เป็นข้อมูลสภาพอากาศ/มลพิษ ไม่มีข้อมูลส่วนบุคคล; ไฟล์ที่ผู้ใช้อัปโหลดถูกประมวลผลชั่วคราวในหน่วยความจำ ไม่ถูกบันทึก
""")
    st.caption("แหล่งที่มา: ข้อมูล — Chen, S. (2015), Beijing PM2.5, UCI ML Repository, https://www.kaggle.com/datasets/djhavera/beijing-pm25-data-data-set · "
               "เครื่องมือ — Python, TensorFlow/Keras, Streamlit, Plotly, pandas, NumPy, scikit‑learn")
