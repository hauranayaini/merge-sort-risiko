"""
Web Streamlit - Topik 16: Merge Sort pada Ranking Risiko Diabetes
Tugas Besar Analisis Kompleksitas Algoritma
"""
import math, random, time
from pathlib import Path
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

# ---------------- Merge Sort Rekursif & Iteratif (stable, menurun) ----------------
def merge_desc(kiri, kanan):
    hasil, i, j = [], 0, 0
    while i < len(kiri) and j < len(kanan):
        if kiri[i][0] >= kanan[j][0]:  # >= menjaga stabilitas
            hasil.append(kiri[i]); i += 1
        else:
            hasil.append(kanan[j]); j += 1
    hasil.extend(kiri[i:]); hasil.extend(kanan[j:])
    return hasil

def merge_sort_recursive(arr):
    if len(arr) <= 1:
        return arr[:]
    tengah = len(arr) // 2
    kiri = merge_sort_recursive(arr[:tengah])
    kanan = merge_sort_recursive(arr[tengah:])
    return merge_desc(kiri, kanan)

def merge_sort_iterative(arr):
    n = len(arr)
    if n <= 1:
        return arr[:]
    data = arr[:]
    ukuran = 1
    while ukuran < n:
        for kiri in range(0, n, 2 * ukuran):
            tengah = min(kiri + ukuran, n)
            kanan = min(kiri + 2 * ukuran, n)
            data[kiri:kanan] = merge_desc(data[kiri:tengah], data[tengah:kanan])
        ukuran *= 2
    return data

def kasus_terburuk(urut):
    """Susun data terurut menjadi input terburuk Merge Sort top-down:
    isi kedua paruh berselang-seling sehingga setiap merge butuh n-1 perbandingan."""
    if len(urut) <= 1:
        return urut[:]
    return kasus_terburuk(urut[1::2]) + kasus_terburuk(urut[0::2])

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

@st.cache_data
def baca_csv(path):
    return pd.read_csv(path)

def cari_dataset():
    """CSV bawaan: file .csv / .csv.gz / .zip di folder yang sama dengan app ini."""
    folder = Path(__file__).parent
    for pola in ("*.csv", "*.csv.gz", "*.zip"):
        ada = sorted(folder.glob(pola))
        if ada:
            return ada[0]
    return None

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

def ukur_waktu(func, data, ulang=7):
    t_min = float("inf")
    for _ in range(ulang):
        salinan = data[:]
        t0 = time.perf_counter()
        func(salinan)
        t_min = min(t_min, time.perf_counter() - t0)
    return t_min

# ---------------- Tampilan ----------------
st.markdown("""
<style>
.kepala {background: linear-gradient(135deg, #0b1f4d, #1d4ed8 70%, #38bdf8); border-radius: 18px; padding: 28px 32px; margin-bottom: 18px;}
.kepala h1 {color: #ffffff; margin: 0; padding: 0;}
.kepala p {color: #dbeafe; margin: 8px 0 0;}
[data-testid="stSidebar"] {background: #0b1f4d;}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] label, [data-testid="stSidebar"] label p, [data-testid="stSidebar"] [data-testid="stWidgetLabel"] *, [data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {color: #ffffff;}
[data-testid="stMetric"] {background: #12336f; border-radius: 14px; padding: 14px 16px; border-bottom: 5px solid #38bdf8;}
[data-testid="stMetric"] * {color: #ffffff;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-size: 1.6rem;}
</style>
<div class="kepala">
<h1>📊 Merge Sort pada Ranking Risiko Diabetes</h1>
<p>Tugas Besar Analisis Kompleksitas Algoritma · Topik 16 · Diabetes Health Indicators Dataset</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("1. Data")
    file = st.file_uploader("Unggah CSV dataset", type="csv")
    bawaan = cari_dataset()
    if file is not None:
        df = pd.read_csv(file); sumber = file.name
    elif bawaan is not None:
        df = baca_csv(str(bawaan)); sumber = bawaan.name
    else:
        df = data_demo(); sumber = "data demo (sintetis, bukan data pasien sungguhan)"
    st.header("2. Bobot indikator")
    if st.toggle("Ubah bobot (percobaan)"):
        bobot = {}
        for k, label, w, _ in FITUR:
            ada = k in df.columns
            bobot[k] = st.slider(label, 0, 100, w, disabled=not ada,
                                 help=None if ada else f"Kolom '{k}' tidak ada di CSV")
        st.markdown("<div style='color:#fff'>Matikan tombol untuk kembali ke bobot awal.</div>", unsafe_allow_html=True)
    else:
        bobot = {k: w for k, _, w, _ in FITUR}  # bobot awal
        for _, label, w, _ in FITUR:
            st.markdown(f"<div style='color:#fff'>{label}: <b>{w}%</b></div>", unsafe_allow_html=True)

skor, dipakai = hitung_skor(df, bobot)
if skor is None:
    st.error("Tidak ada kolom indikator yang cocok atau semua bobot 0. Cek nama kolom CSV dan bobot.")
    st.stop()

pasangan = list(zip(skor.tolist(), range(len(df))))
t0 = time.perf_counter(); urut_rec = merge_sort_recursive(pasangan); dt_rec = time.perf_counter() - t0
t1 = time.perf_counter(); urut_itr = merge_sort_iterative(pasangan); dt_itr = time.perf_counter() - t1
ref = sorted(pasangan, key=lambda p: p[0], reverse=True)

idx_rec = [p[1] for p in urut_rec]
idx_itr = [p[1] for p in urut_itr]
idx_ref = [p[1] for p in ref]
cocok = (idx_rec == idx_ref) and (idx_itr == idx_ref)

rank = df.iloc[idx_rec].copy()
rank.insert(0, "skor_risiko", skor[idx_rec].round(2))
rank.insert(0, "peringkat", range(1, len(rank) + 1))

st.write(f"Sumber data: **{sumber}** · kolom dipakai: `{', '.join(dipakai)}`")
tab1, tab2, tab3 = st.tabs(["Ranking", "Benchmark", "Cara kerja"])

with tab1:
    c = st.columns(4)
    c[0].metric("Jumlah record", f"{len(df):,}")
    c[1].metric("Waktu Rekursif / Iteratif", f"{dt_rec*1000:.0f} / {dt_itr*1000:.0f} ms")
    c[2].metric("Verifikasi vs sorted()", "Cocok" if cocok else "Beda!")
    c[3].metric("Skor tertinggi", f"{skor[idx_rec[0]]:.1f}")
    n_top = st.selectbox("Tampilkan pasien risiko tertinggi", [10, 20, 50, 100], index=1)
    st.dataframe(rank.head(n_top), width="stretch", hide_index=True)
    st.subheader("Distribusi skor risiko")
    fig, ax = plt.subplots(figsize=(7, 2.6)); ax.hist(skor, bins=50)
    ax.set_xlabel("Skor risiko (0-100)"); ax.set_ylabel("Jumlah pasien"); st.pyplot(fig)
    st.download_button("Unduh ranking lengkap (CSV)", rank.to_csv(index=False).encode(),
                       "ranking_risiko.csv", "text/csv")

with tab2:
    st.write("Membandingkan waktu **Merge Sort Rekursif** vs **Merge Sort Iteratif** hingga $n = 10.000$ beserta kurva teoretis $c \\cdot n \\log n$.")
    if st.button("Jalankan benchmark"):
        random.seed(42)
        ukuran = [n for n in [1, 10, 20, 50, 100, 500, 1000, 2500, 5000, 10000] if n <= len(pasangan)]
        baris, bar = [], st.progress(0)
        for i, n in enumerate(ukuran):
            sampel = random.sample(pasangan, n)
            t_rec = ukur_waktu(merge_sort_recursive, sampel)
            t_itr = ukur_waktu(merge_sort_iterative, sampel)
            nl = n * math.log2(n) if n > 1 else 1.0
            baris.append({
                "n": n,
                "rekursif_detik": t_rec,
                "iteratif_detik": t_itr,
                "selisih_detik": t_rec - t_itr,
                "n_log2_n": nl,
            })
            bar.progress((i + 1) / len(ukuran))

        b1 = pd.DataFrame(baris)
        valid = b1[b1["n"] > 1]
        cst = (valid["rekursif_detik"] / valid["n_log2_n"]).mean() if not valid.empty else 0.0

        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(b1["n"], b1["rekursif_detik"], "o-", label="Rekursif (top-down)")
        ax.plot(b1["n"], b1["iteratif_detik"], "s-", label="Iteratif (bottom-up)")
        if cst > 0:
            ax.plot(b1["n"], cst * b1["n_log2_n"], "--", label="Teoretis c·n·log n (fit rekursif)")
            cst_itr = (valid["iteratif_detik"] / valid["n_log2_n"]).mean()
            ax.plot(b1["n"], cst_itr * b1["n_log2_n"], ":", label="Teoretis c·n·log n (fit iteratif)")
        ax.set_xlabel("n"); ax.set_ylabel("Waktu (detik)"); ax.legend(); ax.grid(alpha=.3)
        st.pyplot(fig)
        st.dataframe(b1, hide_index=True, width="stretch")

        n_kasus = min(10000, len(pasangan))
        acak = random.sample(pasangan, n_kasus)
        terurut = sorted(acak, key=lambda p: p[0], reverse=True)
        buruk = kasus_terburuk(terurut)
        kasus = pd.DataFrame({
            "kasus": ["acak", "sudah terurut", "terbalik", "terburuk"],
            "rekursif_detik": [ukur_waktu(merge_sort_recursive, acak), ukur_waktu(merge_sort_recursive, terurut), ukur_waktu(merge_sort_recursive, terurut[::-1]), ukur_waktu(merge_sort_recursive, buruk)],
            "iteratif_detik": [ukur_waktu(merge_sort_iterative, acak), ukur_waktu(merge_sort_iterative, terurut), ukur_waktu(merge_sort_iterative, terurut[::-1]), ukur_waktu(merge_sort_iterative, buruk)],
        })
        st.subheader(f"Empat jenis input (n = {n_kasus:,})")
        st.bar_chart(kasus.set_index("kasus"), stack=False)
        st.caption("Pertumbuhan tetap Θ(n log n) untuk kasus terbaik, rata-rata, dan terburuk pada kedua versi.")

with tab3:
    st.markdown("""
**Ide:** membandingkan dua implementasi Merge Sort menurun (skor tertinggi = peringkat 1):
- **Rekursif (top-down):** membelah array jadi dua, mengurutkan tiap bagian, lalu menggabungkannya lewat *call stack*.
- **Iteratif (bottom-up):** menggabung potongan ukuran `1`, `2`, `4`, ... dengan perulangan tanpa rekursi.

**Kompleksitas:** `T(n) = 2·T(n/2) + Θ(n)` → `Θ(n log n)` pada kedua versi, memori tambahan `O(n)`, dan *stable*.
""")
    if st.button("Acak contoh 8 skor") or "contoh" not in st.session_state:
        st.session_state["contoh"] = [random.randint(10, 99) for _ in range(8)]
    arr = st.session_state["contoh"]; log = []
    def ms(x):
        if len(x) < 2: return x
        m = len(x) // 2; l, r = ms(x[:m]), ms(x[m:]); o = merge_desc([(v, 0) for v in l], [(v, 0) for v in r])
        o = [v for v, _ in o]; log.append(f"gabung {l} + {r} → **{o}**"); return o
    ms(arr)
    st.write(f"Input: `{arr}`")
    for i, s in enumerate(log, 1): st.write(f"{i}. {s}")
