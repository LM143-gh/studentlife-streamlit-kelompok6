# StudentLife Lab — Streamlit

Aplikasi eksplorasi data dan prediksi `Mental_Health_Score` dari kebiasaan digital dan aktivitas harian. Halaman evaluasi juga menampilkan hasil grid search Random Forest serta permutation importance dan ablation untuk membandingkan kontribusi prediktif tidur, belajar, dan aktivitas fisik. Repository ini berisi berkas yang diperlukan untuk menjalankan aplikasi Streamlit.

## Jalankan lokal

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat lokal yang dicetak Streamlit, biasanya `http://localhost:8501`.

## Deploy melalui Streamlit Community Cloud

1. Masuk ke Streamlit Community Cloud menggunakan akun GitHub yang memiliki akses ke repository ini.
2. Pilih **Create app**.
3. Pilih repository `LM143-gh/studentlife-streamlit-kelompok6`, branch `main`, dan file `app.py`.
4. Pilih **Deploy**.

Aplikasi memakai dataset Kaggle yang disertakan, pipeline model tersimpan, dan artefak evaluasi. Jangan memindahkan `app.py` terpisah dari `core.py`, `models/`, `artifacts/`, dataset, dan `.streamlit/`.
