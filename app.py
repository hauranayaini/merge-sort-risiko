"""
Web Streamlit - Topik 16: Merge Sort pada Ranking Risiko Diabetes
Tugas Besar Analisis Kompleksitas Algoritma
"""
import math, random, time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Merge Sort - Ranking Risiko Diabetes", page_icon="📊", layout="wide")

# (nama kolom, label, bobot awal, arah) arah +1: nilai tinggi = berisiko, -1: nilai tinggi = protektif
FITUR = [
    ("hba1c", "HbA1c", 30, +1),
    ("glucose_fasting", "Glukosa puasa", 25, +1),
    ("bmi", "BMI", 15, +1),
    ("systolic_bp", "Tekanan sistolik", 10, +1),
    ("triglycerides", "Trigliserida", 8, +1),
    ("age", "Usia", 7, +1),
    ("hdl_cholesterol", "HDL (dibalik)", 5, -1),
]

# ---------------- Merge Sort buatan sendiri (stable, menurun) ----------------
def merge(kiri, kanan):
    hasil, i, j = [], 0, 0
    while i < len(kiri) and j < len(kanan):
        if kiri[i][0] >= kanan[j][0]:      # >= menjaga stabilitas
            hasil.append(kiri[i]); i += 1
        else:
            hasil.append(kanan[j]); j += 1
    hasil.extend(kiri[i:]); hasil.extend(kanan[j:])
    return hasil

def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    tengah = len(arr) // 2
    return merge(merge_sort(arr[:tengah]), merge_sort(arr[tengah:]))

# ---------------- Data & skor ----------------
@st.cache_data
def data_demo(n=100200, seed=42):
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": r.integers(18, 90, n), "bmi": r.normal(27, 5, n).clip(15, 50),
        "systolic_bp": r.normal(120, 15, n).clip(80, 200),
        "hdl_cholesterol": r.normal(54, 14, n).clip(20, 100),
        "triglycerides": r.normal(130, 50, n).clip(30, 400),
        "glucose_fasting": r.normal(100, 18, n).clip(60, 250),
        "hba1c": r.normal(5.6, 0.8, n).clip(4, 12)})

def hitung_skor(df, bobot):
    pakai = [(k, bobot[k], a) for k, _, _, a in FITUR if k in df.columns and bobot[k] > 0]
    if not pakai:
        return None, []
    total = sum(w for _, w, _ in pakai)
    skor = np.zeros(len(df))
    for k, w, a in pakai:
        x = pd.to_numeric(df[k], errors="coerce")
        x = x.fillna(x.median())
        mn, mx = x.min(), x.max()
        norm = (x - mn) / (mx - mn) if mx > mn else x * 0
        if a < 0:
            norm = 1 - norm
        skor += (w / total) * norm.to_numpy()
    return skor * 100, [k for k, _, _ in pakai]

def waktu(data, ulang=3):
    t_min = float("inf")
    for _ in range(ulang):
        t0 = time.perf_counter(); merge_sort(data)
        t_min = min(t_min, time.perf_counter() - t0)
    return t_min

# ---------------- Tampilan ----------------
st.title("Merge Sort pada Ranking Risiko Diabetes")
st.caption("Tugas Besar Analisis Kompleksitas Algoritma · Topik 16 · Diabetes Health Indicators Dataset")

with st.sidebar:
    st.header("1. Data")
    file = st.file_uploader("Unggah CSV dataset", type="csv")
    if file is not None:
        df = pd.read_csv(file); sumber = file.name
    else:
        df = data_demo(); sumber = "data demo (sintetis, bukan data pasien sungguhan)"
    st.header("2. Bobot indikator")
    bobot = {}
    for k, label, w, _ in FITUR:
        ada = k in df.columns
        bobot[k] = st.slider(label, 0, 100, w, disabled=not ada,
                             help=None if ada else f"Kolom '{k}' tidak ada di CSV")

skor, dipakai = hitung_skor(df, bobot)
if skor is None:
    st.error("Tidak ada kolom indikator yang cocok atau semua bobot 0. Cek nama kolom CSV dan bobot.")
    st.stop()

pasangan = list(zip(skor.tolist(), range(len(df))))
t0 = time.perf_counter(); urut = merge_sort(pasangan); dt = time.perf_counter() - t0
ref = sorted(pasangan, key=lambda p: p[0], reverse=True)
cocok = [p[1] for p in urut] == [p[1] for p in ref]
idx = [p[1] for p in urut]
rank = df.iloc[idx].copy()
rank.insert(0, "skor_risiko", skor[idx].round(2))
rank.insert(0, "peringkat", range(1, len(rank) + 1))

st.write(f"Sumber data: **{sumber}** · kolom dipakai: `{', '.join(dipakai)}`")
tab1, tab2, tab3 = st.tabs(["Ranking", "Benchmark", "Cara kerja"])

with tab1:
    c = st.columns(4)
    c[0].metric("Jumlah record", f"{len(df):,}")
    c[1].metric("Waktu Merge Sort", f"{dt*1000:.0f} ms")
    c[2].metric("Verifikasi vs sorted()", "Cocok" if cocok else "Beda!")
    c[3].metric("Skor tertinggi", f"{skor[idx[0]]:.1f}")
    n_top = st.selectbox("Tampilkan pasien risiko tertinggi", [10, 20, 50, 100], index=1)
    st.dataframe(rank.head(n_top), width="stretch", hide_index=True)
    st.subheader("Distribusi skor risiko")
    fig, ax = plt.subplots(figsize=(7, 2.6)); ax.hist(skor, bins=50)
    ax.set_xlabel("Skor risiko (0-100)"); ax.set_ylabel("Jumlah pasien"); st.pyplot(fig)
    st.download_button("Unduh ranking lengkap (CSV)", rank.to_csv(index=False).encode(),
                       "ranking_risiko.csv", "text/csv")

with tab2:
    st.write("Mengukur waktu Merge Sort untuk beberapa ukuran n, lalu membandingkannya dengan kurva teoretis c · n log n.")
    if st.button("Jalankan benchmark"):
        random.seed(42)
        ukuran = [n for n in [1000, 5000, 10000, 25000, 50000, 100000] if n <= len(pasangan)]
        baris, bar = [], st.progress(0)
        for i, n in enumerate(ukuran):
            t = waktu(random.sample(pasangan, n)); nl = n * math.log2(n)
            baris.append({"n": n, "waktu_detik": t, "n_log2_n": nl, "waktu_per_nlogn": t / nl})
            bar.progress((i + 1) / len(ukuran))
        b1 = pd.DataFrame(baris); cst = b1["waktu_per_nlogn"].mean()
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(b1["n"], b1["waktu_detik"], "o-", label="Waktu terukur")
        ax.plot(b1["n"], cst * b1["n_log2_n"], "--", label="Kurva teoretis c·n·log n")
        ax.set_xlabel("n"); ax.set_ylabel("Waktu (detik)"); ax.legend(); ax.grid(alpha=.3)
        st.pyplot(fig)
        tampil = b1.copy()
        tampil["waktu_ms"] = tampil["waktu_detik"] * 1000
        tampil["ns_per_nlogn"] = tampil["waktu_per_nlogn"] * 1e9
        st.dataframe(tampil[["n", "waktu_ms", "n_log2_n", "ns_per_nlogn"]].round(2), hide_index=True, width="stretch")

        n = min(50000, len(pasangan)); acak = random.sample(pasangan, n)
        terurut = sorted(acak, key=lambda p: p[0], reverse=True)
        kasus = pd.DataFrame({"kasus": ["acak", "sudah terurut", "terbalik"],
                              "waktu_detik": [waktu(acak), waktu(terurut), waktu(terurut[::-1])]})
        st.subheader(f"Tiga jenis input (n = {n:,})")
        st.bar_chart(kasus.set_index("kasus"))
        st.caption("Waktu bisa sedikit berbeda, tetapi pertumbuhannya tetap n log n: kasus terbaik, rata-rata, dan terburuk sama-sama Θ(n log n).")

with tab3:
    st.markdown("""
**Ide:** bagi array jadi dua, urutkan tiap bagian secara rekursif, lalu gabungkan dua bagian yang sudah terurut.
Diurutkan menurun, sehingga skor tertinggi menjadi peringkat 1.

**Rekurensi:** `T(n) = 2·T(n/2) + Θ(n)` → `T(n) = Θ(n log n)`

Tinggi pohon rekursi log₂ n, kerja gabung per level n. Memori tambahan O(n). Algoritma ini *stable*:
skor yang sama mempertahankan urutan awal.
""")
    if st.button("Acak contoh 8 skor") or "contoh" not in st.session_state:
        st.session_state["contoh"] = [random.randint(10, 99) for _ in range(8)]
    arr = st.session_state["contoh"]; log = []
    def ms(x):
        if len(x) < 2: return x
        m = len(x) // 2; l, r = ms(x[:m]), ms(x[m:]); o = merge([(v, 0) for v in l], [(v, 0) for v in r])
        o = [v for v, _ in o]; log.append(f"gabung {l} + {r} → **{o}**"); return o
    ms(arr)
    st.write(f"Input: `{arr}`")
    for i, s in enumerate(log, 1): st.write(f"{i}. {s}")
