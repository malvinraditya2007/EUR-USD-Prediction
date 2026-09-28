import os

# Buat folder dan file config.toml otomatis jika belum ada
os.makedirs(".streamlit", exist_ok=True)
config_path = os.path.join(".streamlit", "config.toml")
if not os.path.exists(config_path):
    with open(config_path, "w") as f:
        f.write('[theme]\nbase="light"\n')

import streamlit as st
import numpy as np
import pickle

class MultipleLinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def predict(self, X):
        return X @ self.weights + self.bias

st.set_page_config(page_title="EUR/USD price prediction", layout="centered")

st.title("EUR/USD Price Prediction")
st.markdown("Masukkan nilai tukar **1 Euro terhadap US Dollar** dalam format **Open, High, Low, dan Close (OHLC)** pada form di bawah untuk memprediksi harga penutupan (Close) pada interval 15 menit berikutnya. *(Contoh: 1.08500 berarti 1 EUR = 1.08500 USD)*")
st.markdown("---")

@st.cache_resource
def load_saved_model():
    with open('mlr_eurusd_model.pkl', 'rb') as f:
        return pickle.load(f)

try:
    data = load_saved_model()
    model = data['model']
    X_min = data['X_min']
    X_max = data['X_max']
    y_min = data['y_min']
    y_max = data['y_max']

    st.subheader("Input Harga Saat Ini")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        open_val = st.number_input("Open", value=None, placeholder="Ketik Open...", format="%.5f", step=0.0001)
    with col2:
        high_val = st.number_input("High", value=None, placeholder="Ketik High...", format="%.5f", step=0.0001)
    with col3:
        low_val = st.number_input("Low", value=None, placeholder="Ketik Low...", format="%.5f", step=0.0001)
    with col4:
        close_val = st.number_input("Close", value=None, placeholder="Ketik Close...", format="%.5f", step=0.0001)

    st.markdown("<br>", unsafe_allow_html=True) 

    if st.button("Hitung Prediksi Harga", use_container_width=True):
        if open_val is None or high_val is None or low_val is None or close_val is None:
            st.warning("Mohon isi semua nilai (Open, High, Low, Close) terlebih dahulu sebelum memprediksi.")
        else:
            with st.spinner('Memproses data...'):
                X_input = np.array([open_val, high_val, low_val, close_val])
                X_scaled = (X_input - X_min) / (X_max - X_min)
                
                pred_scaled = model.predict(X_scaled.reshape(1, -1))[0]
                
                pred_actual = pred_scaled * (y_max - y_min) + y_min
                pred_actual = np.clip(pred_actual, y_min, y_max)
                
                delta_price = pred_actual - close_val

                st.markdown("---")
                st.subheader("Hasil Analisis Prediksi")
                
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.metric(label="Harga Close Saat Ini (t)", value=f"{close_val:.5f}")
                with res_col2:
                    st.metric(label="Prediksi Close Berikutnya (t+1)", value=f"{pred_actual:.5f}", delta=f"{delta_price:.5f}")

                st.markdown("<br>", unsafe_allow_html=True)
                if pred_actual > close_val:
                    st.success(f"🟢 Sinyal Pasar: UPTREND (Harga diprediksi NAIK sebesar {delta_price:.5f} poin)")
                elif pred_actual < close_val:
                    st.error(f"🔴 Sinyal Pasar: DOWNTREND (Harga diprediksi TURUN sebesar {abs(delta_price):.5f} poin)")
                else:
                    st.warning("🟡 Sinyal Pasar: SIDEWAYS (Harga diprediksi stabil/datar)")

except FileNotFoundError:
    st.error("File mlr_eurusd_model.pkl tidak ditemukan! Pastikan file tersebut berada di satu folder yang sama dengan file aplikasi web ini.")
except Exception as e:
    st.error(f"Terjadi kesalahan teknis: {e}")