# PM2.5 Forecast Dashboard (Project 2: Sequential Learning)

แอปพยากรณ์ PM2.5 ล่วงหน้า 6 ชั่วโมงจากข้อมูลย้อนหลัง 48 ชั่วโมง ด้วยโมเดล GRU (Keras/TensorFlow)
ข้อมูล: Beijing PM2.5 (US Embassy) — Chen, S. (2015), UCI ML Repository, https://www.kaggle.com/datasets/djhavera/beijing-pm25-data-data-set

## โครงสร้าง
```
app.py            หน้าเว็บ Streamlit (4 แท็บ)
predictor.py      preprocessing + โหลดโมเดล + พยากรณ์ (ตรงกับโน้ตบุ๊กตอนเทรน)
requirements.txt
artifacts/        best_model.keras, scaler.joblib, scaler_params.json, config.json,
                  demo_data_2014.csv, experiment_results.csv, final_test_results.csv, test_predictions.csv
```

## รันบนเครื่อง (VS Code)
วิธีติดตั้งวิธีแรก
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py

วิธีติดตั้งวิธีวิธีทีสอง (หากวิธีแรกไม่ได้)
cd pm25_app
python -m pip install -r requirements.txt
streamlit run app.py

วิธีรัน
cd pm25_app
streamlit run app.py

ใช้ Python 3.10–3.13 · โมเดลเทรนด้วย TensorFlow 2.21 / Keras 3.15 (Keras 3 ขึ้นไปจึงจะโหลดไฟล์ .keras ได้)

ลิงค์เข้าใช้ Ai Application สาธารณะ https://6730611075-pbl2.streamlit.app/

## Deploy ให้มีลิงก์ (Streamlit Community Cloud)
1. อัปโหลดโฟลเดอร์นี้ทั้งหมดขึ้น GitHub repo (ต้องรวมโฟลเดอร์ artifacts/)
2. เข้า https://share.streamlit.io → New app → เลือก repo/branch และ Main file path = `app.py`
3. Advanced settings → เลือก Python 3.12 → Deploy
