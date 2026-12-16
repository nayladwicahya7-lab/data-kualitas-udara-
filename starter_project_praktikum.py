"""
PROJECT PRAKTIKUM: Analisis Data Kualitas Udara & Iklim Kampus
Topik       : Scientific Computing Dasar untuk Sains Data (Python + NumPy)
Mata Kuliah : Pemrograman Dasar

Tujuan Project:
Mahasiswa mampu membangun pipeline analisis data numerik sederhana menggunakan NumPy:
1. Membaca dataset CSV dan memisahkan kolom teks & numerik menjadi NumPy Array 2D.
2. Mendeteksi dan menangani nilai hilang (NaN) menggunakan imputasi rata-rata kolom.
3. Menghitung statistika deskriptif (mean, median, std, min, max, persentil).
4. Melakukan normalisasi Min-Max dan menghitung Indeks Kualitas Lingkungan (berbobot)
   dengan operasi aljabar linear (dot product).
5. Menyaring hari dengan kualitas udara tidak sehat (PM2.5 > 45) menggunakan boolean masking.
6. Menyimpan ringkasan hasil analisis ke file CSV baru.

Jalankan dengan:
    python starter_project_praktikum.py
"""

import csv
from pathlib import Path
import numpy as np


BASE_DIR = Path(__file__).parent
INPUT_CSV = BASE_DIR / "data_kualitas_udara_kampus.csv"
OUTPUT_CSV = BASE_DIR / "laporan_analisis_kualitas_udara.csv"


def muat_data_csv(path_file: Path):
    """
    Membaca file CSV dan mengembalikan:
    - hari: np.ndarray (int)
    - stasiun: np.ndarray (str)
    - fitur_numerik: np.ndarray 2D (float) berisi kolom [suhu_c, kelembapan_pct, pm25_ugm3, co2_ppm]
    """
    hari_list = []
    stasiun_list = []
    numerik_list = []

    with open(path_file, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            hari_list.append(int(row["hari"]))
            stasiun_list.append(row["stasiun"])
            numerik_list.append([
                float(row["suhu_c"]),
                float(row["kelembapan_pct"]),
                float(row["pm25_ugm3"]),
                float(row["co2_ppm"]),
            ])

    return (
        np.array(hari_list, dtype=int),
        np.array(stasiun_list, dtype=str),
        np.array(numerik_list, dtype=float),
    )


def bersihkan_nan_dengan_mean(data: np.ndarray) -> tuple:
    """
    TODO 1:
    1. Hitung jumlah nilai NaN pada keseluruhan matriks `data`.
    2. Salin matriks `data` agar tidak mengubah data asli (`data_bersih = data.copy()`).
    3. Hitung rata-rata tiap kolom dengan mengabaikan NaN (`np.nanmean(data, axis=0)`).
    4. Ganti setiap nilai NaN di masing-masing kolom dengan rata-rata kolomnya.
    Kembalikan tuple: (data_bersih, jumlah_nan)
    """
    mask_nan = np.isnan(data)
    jumlah_nan = int(np.sum(mask_nan))

    data_bersih = data.copy()
    rata_kolom = np.nanmean(data, axis=0)

    # Isi setiap NaN dengan rata-rata kolomnya (broadcasting rata_kolom ke seluruh baris)
    idx_baris, idx_kolom = np.where(mask_nan)
    data_bersih[idx_baris, idx_kolom] = rata_kolom[idx_kolom]

    return data_bersih, jumlah_nan


def hitung_statistika_deskriptif(data_bersih: np.ndarray) -> dict:
    """
    TODO 2:
    Hitung statistika per kolom (axis=0) untuk [suhu_c, kelembapan_pct, pm25_ugm3, co2_ppm]:
    - mean, median, std, min, max, p90 (persentil ke-90)
    Kembalikan dalam bentuk dictionary.
    """
    return {
        "mean": np.mean(data_bersih, axis=0),
        "median": np.median(data_bersih, axis=0),
        "std": np.std(data_bersih, axis=0),
        "min": np.min(data_bersih, axis=0),
        "max": np.max(data_bersih, axis=0),
        "p90": np.percentile(data_bersih, 90, axis=0),
    }


def normalisasi_minmax(data_bersih: np.ndarray) -> np.ndarray:
    """
    TODO 3:
    Lakukan normalisasi Min-Max per kolom (rentang 0 s.d. 1):
        X_norm = (X - X_min) / (X_max - X_min)
    Gunakan vektorisasi & broadcasting NumPy!
    """
    x_min = data_bersih.min(axis=0)
    x_max = data_bersih.max(axis=0)
    return (data_bersih - x_min) / (x_max - x_min)


def hitung_indeks_risiko(data_norm: np.ndarray) -> np.ndarray:
    """
    TODO 4:
    Hitung Indeks Risiko Lingkungan (skala 0 - 100) untuk setiap baris
    menggunakan perkalian matriks (dot product / `@`) dengan bobot:
        bobot = np.array([0.20, 0.10, 0.45, 0.25])
    (Urutan: Suhu 20%, Kelembapan 10%, PM2.5 45%, CO2 25%)
    Lalu kalikan hasilnya dengan 100.
    """
    bobot = np.array([0.20, 0.10, 0.45, 0.25])
    return (data_norm @ bobot) * 100


def analisis_per_stasiun(stasiun: np.ndarray, data_bersih: np.ndarray, indeks_risiko: np.ndarray):
    """
    TODO 5:
    Untuk setiap stasiun unik (`np.unique(stasiun)`), gunakan boolean masking untuk menghitung:
    - rata-rata suhu
    - rata-rata PM2.5
    - rata-rata indeks risiko
    Cetak hasilnya dengan format rapi.
    """
    print(f"{'Stasiun':12s} | {'Rata2 Suhu (C)':>14s} | {'Rata2 PM2.5':>11s} | {'Rata2 Indeks Risiko':>19s}")
    print("-" * 66)
    for nama in np.unique(stasiun):
        mask = stasiun == nama
        print(
            f"{nama:12s} | {data_bersih[mask, 0].mean():14.2f} | "
            f"{data_bersih[mask, 2].mean():11.2f} | {indeks_risiko[mask].mean():19.2f}"
        )


def simpan_laporan_csv(path_output: Path, hari: np.ndarray, stasiun: np.ndarray,
                       data_bersih: np.ndarray, indeks_risiko: np.ndarray):
    """
    TODO 6:
    Simpan hasil pembersihan & indeks risiko ke file CSV baru dengan kolom:
    hari,stasiun,suhu_c,kelembapan_pct,pm25_ugm3,co2_ppm,indeks_risiko,status_pm25
    Status PM2.5: "WASPADA" jika pm25_ugm3 > 45.0, selain itu "NORMAL".
    """
    with open(path_output, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["hari", "stasiun", "suhu_c", "kelembapan_pct",
                         "pm25_ugm3", "co2_ppm", "indeks_risiko", "status_pm25"])
        for i in range(len(hari)):
            status = "WASPADA" if data_bersih[i, 2] > 45.0 else "NORMAL"
            writer.writerow([
                int(hari[i]), stasiun[i],
                f"{data_bersih[i, 0]:.2f}", f"{data_bersih[i, 1]:.2f}",
                f"{data_bersih[i, 2]:.2f}", f"{data_bersih[i, 3]:.2f}",
                f"{indeks_risiko[i]:.2f}", status,
            ])


def main():
    hari, stasiun, data_mentah = muat_data_csv(INPUT_CSV)
    print(f"Data berhasil dimuat: {data_mentah.shape[0]} baris x {data_mentah.shape[1]} fitur numerik.\n")

    data_bersih, jumlah_nan = bersihkan_nan_dengan_mean(data_mentah)
    print(f"Jumlah nilai NaN ditemukan & diimputasi: {jumlah_nan}\n")

    stats = hitung_statistika_deskriptif(data_bersih)
    nama_kolom = ["Suhu (C)", "Kelembapan (%)", "PM2.5 (ug/m3)", "CO2 (ppm)"]
    print("=== STATISTIKA DESKRIPTIF ===")
    for i, nama in enumerate(nama_kolom):
        print(
            f"{nama:15s} | Mean: {stats['mean'][i]:6.2f} | Median: {stats['median'][i]:6.2f} "
            f"| Std: {stats['std'][i]:5.2f} | Min: {stats['min'][i]:6.2f} | Max: {stats['max'][i]:6.2f}"
        )

    data_norm = normalisasi_minmax(data_bersih)
    indeks_risiko = hitung_indeks_risiko(data_norm)

    # Boolean masking untuk hari dengan PM2.5 > 45
    mask_waspada = data_bersih[:, 2] > 45.0
    print(f"\nJumlah hari status WASPADA (PM2.5 > 45): {np.sum(mask_waspada)} hari")
    print("Hari ke-:", hari[mask_waspada])

    print("\n=== RINGKASAN PER STASIUN ===")
    analisis_per_stasiun(stasiun, data_bersih, indeks_risiko)

    simpan_laporan_csv(OUTPUT_CSV, hari, stasiun, data_bersih, indeks_risiko)
    print(f"\nLaporan berhasil disimpan ke: {OUTPUT_CSV.name}")


if __name__ == "__main__":
    main()