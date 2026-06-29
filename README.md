# Prediksi Harga Close EUR/USD — Multiple Linear Regression

Proyek machine learning yang memprediksi harga Close candle 15 menit berikutnya pada pasangan forex EUR/USD menggunakan model Multiple Linear Regression yang dibangun dari awal dan dilatih dengan Gradient Descent**, disajikan melalui aplikasi web Streamlit yang interaktif.


## Struktur Proyek

ML - EURUSD Prediction/
│
├── ML_EURUSD_MLR_Prediction.ipynb   # Notebook Jupyter utama (pipeline pelatihan)
├── streamlit_app.py                 # Aplikasi web Streamlit untuk prediksi langsung
├── mlr_eurusd_model.pkl             # Model terlatih + parameter scaling (terserialisasi)
├── EURUSD_M15.csv                   # Data historis OHLC EUR/USD 15 menit (~5.9 MB)
└── requirements.txt                 # Dependensi Python

## Rumusan Masalah
Diberikan harga **Open, High, Low, dan Close (OHLC)** candle 15 menit saat ini pada EUR/USD, prediksi harga Close candle berikutnya (t+1).

## Model: Multiple Linear Regression (dari Awal)
Model diimplementasikan dari awal menggunakan NumPy murni — tidak ada model scikit-learn yang digunakan untuk pelatihan. Bentuk matematisnya adalah:

ŷ = w₁·Open + w₂·High + w₃·Low + w₄·Close + b

Bobot (`w`) dan bias (`b`) dipelajari melalui Gradient Descent dengan meminimalkan Mean Squared Error (MSE):

| Hyperparameter  | Nilai |
|-----------------|-------|
| Learning Rate   | 0.1   |
| Iterasi         | 1.000 |
| Fungsi Loss     | MSE   |
| Inisialisasi Bobot | Nol |


## 📓 Penjelasan Notebook — `ML_EURUSD_MLR_Prediction.ipynb`

Notebook disusun dalam 10 bagian bernomor:

### 1. Import Libraries
Mengimpor dependensi utama: `numpy`, `pandas`, `matplotlib`, `seaborn`, dan `sklearn.metrics` (hanya untuk metrik evaluasi).

### 2. Load & Inspect Dataset
- Membaca `EURUSD_M15.csv` (dipisah tab) dengan indeks datetime
- Memperbaiki pergeseran nama kolom akibat format file mentah
- Menginspeksi bentuk data, rentang tanggal, tipe data, dan memeriksa nilai yang hilang

### 3. Exploratory Data Analysis (EDA)
Empat jenis visualisasi dihasilkan:
- **Line plot** — Riwayat harga Close keseluruhan dan 500 candle terakhir (rentang OHLC)
- **Histogram** — Distribusi setiap kolom OHLC beserta penanda rata-rata
- **Heatmap Korelasi** — Korelasi Pearson antara Open, High, Low, Close
- **Scatter Plot** — Setiap fitur (Open, High, Low) diplot terhadap Close
- **Boxplot** — Distribusi harga Close dikelompokkan per tahun

### 4. Data Preprocessing
Tiga langkah utama:
1. **Feature Engineering (Time Shift)** — Membuat kolom `Close_Next` menggunakan `.shift(-1)` pada Close, sehingga model memprediksi satu langkah ke depan
2. **Train-Test Split** — Pembagian kronologis 70% / 30% (tanpa pengacakan untuk menjaga urutan data time series)
3. **Normalisasi Min-Max** — Menskalakan semua fitur dan target ke rentang `[0, 1]` menggunakan hanya statistik dari data training untuk mencegah kebocoran data

### 5. Pelatihan Model — Multiple Linear Regression (Gradient Descent)
- Kelas `MultipleLinearRegression` kustom dengan metode `.fit()` dan `.predict()`
- Pembaruan gradien per iterasi:
  ```
  dw = (2/n) · Xᵀ · (ŷ - y)
  db = (2/n) · Σ(ŷ - y)
  ```
- Mencetak loss setiap 100 iterasi
- Menampilkan Loss Curve (penuh dan diperbesar dari iterasi ke-50 dan seterusnya)

### 6. Baseline — Naive Forecast
Baseline **Naïve Forecast** dibuat dengan menggunakan harga Close candle saat ini sebagai prediksi untuk candle berikutnya (`Close[t] → Close[t+1]`). Benchmark ini menguji apakah model memberikan nilai prediktif yang nyata dibanding tebakan sederhana.

### 7. Evaluasi & Perbandingan
Kedua model dievaluasi pada data test menggunakan empat metrik:

|  Metrik  | Deskripsi                                              |
|----------|--------------------------------------------------------|
| **RMSE** | Root Mean Squared Error — menghukum error besar        |
| **MAE**  | Mean Absolute Error — rata-rata deviasi absolut        |
| **R²**   | Koefisien determinasi — variansi yang dijelaskan model |
| **MAPE** | Mean Absolute Percentage Error — akurasi relatif       |

Hasil ditampilkan sebagai tabel perbandingan dan diagram batang (MLR vs Naive Forecast).

### 8. Simpan Model
Objek model terlatih beserta parameter scaling Min-Max (`X_min`, `X_max`, `y_min`, `y_max`) diserialisasi ke `mlr_eurusd_model.pkl` menggunakan modul `pickle` Python.

### 9. Visualisasi Hasil Prediksi
- **Overlay time-series** — Harga Close aktual vs prediksi pada seluruh data test dan diperbesar ke 500 candle pertama (termasuk Naive Forecast)
- **Scatter plot** — Nilai aktual vs prediksi dengan garis ideal diagonal

### 10. Prediksi Manual & Loop Interaktif
Dua mode untuk prediksi manual:
- **Fungsi prediksi tunggal** `predict_close_next(open, high, low, close)` — mengembalikan prediksi Close untuk input OHLC tertentu
- **Loop CLI interaktif** — berjalan dalam `while True`, menerima input OHLC dari pengguna yang dipisahkan spasi, mengembalikan prediksi hingga pengguna mengetik `keluar`


## Aplikasi Web — `streamlit_app.py`

Antarmuka prediksi berbasis browser yang interaktif, dibangun dengan Streamlit.


## Fitur
- Empat kolom input angka: **Open, High, Low, Close** (presisi 5 desimal, format forex)
- Memuat model terlatih dari `mlr_eurusd_model.pkl` menggunakan `@st.cache_resource` untuk efisiensi
- Menerapkan scaling Min-Max yang sama seperti saat pelatihan
- Menampilkan:
  - Metrik **Harga Close Saat Ini**
  - Metrik **Prediksi Close Berikutnya** beserta selisih harga
  - **Sinyal Pasar**: 🟢 UPTREND / 🔴 DOWNTREND / 🟡 SIDEWAYS berdasarkan arah prediksi


## Cara Menjalankan Aplikasi

```bash
# Instal dependensi
pip install -r requirements.txt

# Jalankan aplikasi
streamlit run streamlit_app.py
```

Buka browser di `http://localhost:8501`.


## 📦 Dataset — `EURUSD_M15.csv`

| Properti      | Detail                              |
|---------------|-------------------------------------|
| Pasangan      | EUR/USD (Euro / Dolar Amerika)      |
| Timeframe     | M15 (candle 15 menit)               |
| Kolom         | Datetime (indeks), Open, High, Low, Close, Volume, Spread |
| Ukuran File   | ~5,9 MB                             |
| Format        | Dipisah tab (`.csv`)                |


## 🛠️ Tumpukan Teknologi

| Lapisan             | Teknologi / Library            | Kegunaan                                              |
|---------------------|--------------------------------|-------------------------------------------------------|
| Bahasa              | Python 3.9                     | Bahasa utama                                          |
| Notebook            | Jupyter Notebook / Google Colab | Lingkungan pelatihan dan eksperimen                  |
| Pengolahan Data     | `pandas`                       | Load data, indexing, shifting, pembagian data         |
| Numerik             | `numpy`                        | Matematika array, gradient descent, scaling Min-Max   |
| Visualisasi         | `matplotlib`                   | Line chart, histogram, scatter plot, loss curve       |
| Visualisasi         | `seaborn`                      | Heatmap korelasi, manajemen palet warna               |
| Evaluasi            | `scikit-learn` (metrik saja)   | Perhitungan RMSE, MAE, R²                            |
| Serialisasi Model   | `pickle`                       | Simpan/muat model terlatih dan parameter scaler       |
| Aplikasi Web        | `streamlit`                    | Antarmuka prediksi berbasis browser                   |


## ⚙️ Dependensi — `requirements.txt`

```
streamlit
numpy
scikit-learn
```

> `pandas`, `matplotlib`, dan `seaborn` digunakan di notebook untuk pelatihan dan EDA, tetapi tidak diperlukan untuk menjalankan aplikasi Streamlit.


## 🔄 Ringkasan Pipeline Lengkap

```
EURUSD_M15.csv
      │
      ▼
  Load & Inspeksi (pandas)
      │
      ▼
  EDA (matplotlib / seaborn)
      │
      ▼
  Feature Engineering (geser Close → Close_Next)
      │
      ▼
  Train/Test Split (70/30 kronologis)
      │
      ▼
  Normalisasi Min-Max (fit hanya pada data training)
      │
      ▼
  Latih MLR dengan Gradient Descent (numpy)
      │
      ▼
  Evaluasi vs Baseline Naive (metrik sklearn)
      │
      ▼
  Simpan Model (pickle → mlr_eurusd_model.pkl)
      │
      ▼
  Aplikasi Web Streamlit → Input OHLC → Prediksi Close
```
