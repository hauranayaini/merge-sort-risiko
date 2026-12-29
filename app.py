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

st.set_page_config(page_title="Merge Sort - Ranking Risiko Diabetes", layout="wide")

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
BIRU, BIRU_MUDA = "#101c9e", "#7f9cf5"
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
    ubah = st.toggle("Ubah bobot (percobaan)")
    bobot = {}
    for k, label, w, _ in FITUR:
        if ubah:
            bobot[k] = st.slider(label, 0, 100, w, disabled=k not in df.columns)
        else:
            bobot[k] = w
            st.markdown(f"{label}: **{w}%**")

skor, dipakai = hitung_skor(df, bobot)
if skor is None:
    st.error("Tidak ada kolom indikator yang cocok atau semua bobot 0.")
    st.stop()

pasangan = list(zip(skor.tolist(), range(len(df))))
t0 = time.perf_counter(); urut_rec = merge_sort_recursive(pasangan); dt_rec = time.perf_counter() - t0
t0 = time.perf_counter(); urut_itr = merge_sort_iterative(pasangan); dt_itr = time.perf_counter() - t0
ref = sorted(pasangan, key=lambda p: p[0], reverse=True)
cocok = urut_rec == ref and urut_itr == ref
idx = [p[1] for p in urut_rec]
n = len(df)
rank = df.iloc[idx].copy()
rank.insert(0, "skor_risiko", skor[idx].round(2))
rank.insert(0, "peringkat", range(1, len(rank) + 1))
depan = ["peringkat", "skor_risiko"] + dipakai
rank = rank[depan + [k for k in rank.columns if k not in depan]]

st.markdown("""<style>
.hero {background: repeating-linear-gradient(90deg, rgba(255,255,255,0) 0 34px, rgba(255,255,255,.07) 68px), linear-gradient(180deg, #05083d 0%, #101c9e 65%, #4f7df0 100%);
  border-radius: 20px; padding: 40px 24px 30px; text-align: center; margin-bottom: 18px;}
.hero h1 {color: #fff; font-size: 2.5rem; line-height: 1.2; padding: 0;}
.hero p {color: #cdd6ff; margin: 12px 0 26px;}
.angka {display: flex; flex-wrap: wrap; gap: 16px; justify-content: center;}
.apung {background: #fff; border-radius: 16px; padding: 14px 22px; min-width: 170px; text-align: left;}
.apung span {display: block; color: #5b6385; font-size: .85rem;}
.apung b {color: #101c9e; font-size: 1.8rem;}
.fitur {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 20px;}
.fitur div {background: #fff; border: 1px solid #dfe4f6; border-radius: 14px; padding: 18px; color: #4a5275; font-size: .9rem;}
.fitur b {display: block; color: #0b1266; font-size: 1.05rem; margin-bottom: 6px;}
.fitur div:first-child {background: #101c9e; border-color: #101c9e; color: #dbe1ff;}
.fitur div:first-child b {color: #fff;}
[data-testid="stMetric"] {background: #eef1ff; border-radius: 14px; padding: 12px 16px;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-size: 1.5rem; color: #101c9e;}
</style>""", unsafe_allow_html=True)
st.markdown(f"""<div class="hero">
<h1>Ranking Risiko Diabetes<br>dengan Merge Sort</h1>
<p>Tugas Besar Analisis Kompleksitas Algoritma, Topik 16</p>
<div class="angka">
<div class="apung"><span>Data diurutkan</span><b>{len(df):,}</b></div>
<div class="apung"><span>Skor tertinggi</span><b>{skor[idx[0]]:.1f}</b></div>
<div class="apung"><span>Kompleksitas</span><b>O(n log n)</b></div>
</div></div>
<div class="fitur">
<div><b>Skor risiko</b>Tujuh indikator kesehatan digabung menjadi satu angka 0-100.</div>
<div><b>Merge Sort</b>Skor diurutkan dengan versi rekursif dan iteratif.</div>
<div><b>Ranking</b>Skor tertinggi menempati peringkat 1.</div>
<div><b>Uji waktu</b>Kedua versi dibandingkan dengan teori n log n.</div>
</div>""", unsafe_allow_html=True)

st.write(f"Sumber data: **{sumber}**. Kolom dipakai: {', '.join(dipakai)}.")
tab1, tab2, tab3 = st.tabs(["Ranking", "Benchmark", "Cara kerja"])
with tab1:
    if not cocok:
        st.error("Hasil urutan berbeda dengan sorted().")
    c = st.columns(3)
    c[0].metric("Jumlah record", f"{len(df):,}")
    c[1].metric("Waktu Rekursif / Iteratif", f"{dt_rec*1000:.0f} / {dt_itr*1000:.0f} ms")
    c[2].metric("Skor tertinggi", f"{skor[idx[0]]:.1f}")
    n_top = st.selectbox("Tampilkan pasien risiko tertinggi", [10, 20, 50, 100], index=1)
    st.dataframe(rank.head(n_top), width="stretch", hide_index=True)
    st.subheader("Distribusi skor risiko")
    fig, ax = plt.subplots(figsize=(7, 2.6)); ax.hist(skor, bins=50, color=BIRU)
    ax.set_xlabel("Skor risiko (0-100)"); ax.set_ylabel("Jumlah pasien"); st.pyplot(fig)
    st.download_button("Unduh ranking lengkap (CSV)", rank.to_csv(index=False).encode(), "ranking_risiko.csv", "text/csv")
with tab2:
    st.write("Membandingkan waktu **Merge Sort Rekursif** vs **Merge Sort Iteratif** beserta kurva teoretis $c \\cdot n \\log n$.")
    besar = st.checkbox("Uji sampai 100.000 data (lebih lama)")
    if st.button("Jalankan benchmark", type="primary"):
        random.seed(42)
        ukuran = [1, 10, 20, 50, 100, 500, 1000, 2500, 5000, 10000] + ([25000, 50000, 100000] if besar else [])
        ukuran = [u for u in ukuran if u <= n]
        baris, bar = [], st.progress(0)
        for j, u in enumerate(ukuran):
            sampel = random.sample(pasangan, u)
            ulang = 7 if u <= 10000 else 3
            baris.append({"n": u, "rekursif_detik": ukur_waktu(merge_sort_recursive, sampel, ulang),
                          "iteratif_detik": ukur_waktu(merge_sort_iterative, sampel, ulang),
                          "n_log2_n": u * math.log2(u) if u > 1 else 1.0})
            baris[-1]["selisih_detik"] = baris[-1]["rekursif_detik"] - baris[-1]["iteratif_detik"]
            bar.progress((j + 1) / len(ukuran))
        b1 = pd.DataFrame(baris)[["n", "rekursif_detik", "iteratif_detik", "selisih_detik", "n_log2_n"]]
        v = b1[b1["n"] > 1]
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.plot(b1["n"], b1["rekursif_detik"], "o-", color=BIRU_MUDA, label="Rekursif (top-down)")
        ax.plot(b1["n"], b1["iteratif_detik"], "s-", color=BIRU, label="Iteratif (bottom-up)")
        c = (v["rekursif_detik"] / v["n_log2_n"]).mean()
        ax.plot(b1["n"], c * b1["n_log2_n"], "--", color="gray", label="Teoretis c·n·log n (fit rekursif)")
        c_itr = (v["iteratif_detik"] / v["n_log2_n"]).mean()
        ax.plot(b1["n"], c_itr * b1["n_log2_n"], ":", color="#999999", label="Teoretis c·n·log n (fit iteratif)")
        ax.set_xlabel("n"); ax.set_ylabel("Waktu (detik)"); ax.legend(); ax.grid(alpha=.3)
        st.pyplot(fig)
        st.dataframe(b1, hide_index=True, width="stretch")
        m = min(10000, n)
        acak = random.sample(pasangan, m)
        urut = sorted(acak, key=lambda p: p[0], reverse=True)
        kasus = {"acak": acak, "sudah terurut": urut, "terbalik": urut[::-1], "terburuk": kasus_terburuk(urut)}
        st.subheader(f"Empat jenis input (n = {m:,})")
        hasil = pd.DataFrame({"kasus": list(kasus),
            "iteratif_detik": [ukur_waktu(merge_sort_iterative, d) for d in kasus.values()],
            "rekursif_detik": [ukur_waktu(merge_sort_recursive, d) for d in kasus.values()]})
        st.bar_chart(hasil.set_index("kasus"), stack=False, color=[BIRU, BIRU_MUDA])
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
    arr, log = st.session_state["contoh"], []
    def ms(x):
        if len(x) < 2: return x
        t = len(x) // 2; l, r = ms(x[:t]), ms(x[t:])
        o = [p[0] for p in merge_desc([(q, 0) for q in l], [(q, 0) for q in r])]
        log.append(f"gabung {l} + {r} → **{o}**"); return o
    ms(arr)
    st.write(f"Input: `{arr}`")
    for j, x in enumerate(log, 1): st.write(f"{j}. {x}")
