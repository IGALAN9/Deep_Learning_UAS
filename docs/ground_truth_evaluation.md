# Evaluasi 60 foto eksternal melalui API crack dan pothole

Susunan gambar: 20 pothole saja, 20 crack saja, 10 kedua kelas, dan 10 tanpa kedua kelas.
`no both 5.jpg` sudah dipetakan ke `no_damage` sesudah foldernya diperbaiki.
Metadata berada di `data/ground_truth_evaluation/metadata.csv`; gambar tetap di
`data/ground truth- deep learning/`. Semua label folder masih `provisional` sampai
isi foto diperiksa. Metadata dan gambar asli tidak ditimpa oleh evaluator.

## Jalankan evaluasi awal sekarang

Buka PowerShell di root repository `Deep_Learning_UAS`. Lingkungan `.venv` proyek
sudah mempunyai dependensi. Jika menyiapkan lingkungan baru, pasang dependensi
sesuai README utama dan tambahkan `requirements-dev.txt` untuk httpx pada mode HTTP.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_ground_truth.py --allow-provisional
```

Perintah tersebut memuat dua checkpoint lokal dan memanggil fungsi route
`/predict/combined` dari `api.py` langsung dalam proses Python. Tidak perlu menjalankan
Uvicorn terpisah untuk cara ini. Perhitungan model dan pemetaan kelas menggunakan
fungsi API yang sama dengan UI upload. Cara ini tidak mengukur jaringan HTTP,
validasi request oleh server, atau kinerja deployment. Untuk menguji permintaan
HTTP sungguhan, gunakan opsi `--api-url` di bawah.

`--allow-provisional` berarti hasilnya **evaluasi awal berdasarkan kategori folder**.
Label dari folder belum otomatis menjadi ground truth yang terverifikasi.

Pengaturan default mengikuti API: confidence 0,25, IoU inferensi 0,70, maksimal
300 deteksi per model. IoU inferensi ini bukan ambang pencocokan bbox ground truth.
Untuk mencatat pengaturan secara eksplisit:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_ground_truth.py --allow-provisional --confidence 0.25 --iou 0.70 --max-det 300
```

Gunakan pengaturan yang ditetapkan sebelum pengujian final. Jika foto ini dipakai
untuk memilih threshold, laporkan penggunaannya sebagai pengembangan/validasi.

## Memakai server API yang sedang berjalan

Terminal pertama, jika server belum berjalan:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Terminal kedua:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_ground_truth.py --api-url http://127.0.0.1:8000 --allow-provisional
```

Cara ini mengunggah gambar ke server pada URL tersebut. URL contoh adalah server
lokal di komputer yang sama. Jangan memakai `/predict` untuk evaluasi dua kelas;
endpoint itu hanya menggunakan detektor pothole.

## Hasil yang diperiksa

Satu kelas dianggap terdeteksi pada gambar jika sedikitnya satu bbox kelas tersebut
lolos confidence. Contoh: label gambar adalah pothole=1 dan cracks=0. Prediksi
pothole=1 dan cracks=1 berarti pothole benar, crack false positive, dan exact match
gambar tersebut salah.

| Keluaran | Arti |
| --- | --- |
| Exact match | Proporsi gambar yang kedua labelnya benar sekaligus. |
| Confusion matrix per kelas | TP, FP, FN, TN untuk ada/tidaknya pothole dan crack pada gambar. |
| Precision, recall, F1 per kelas | Dihitung dari label kehadiran kelas per gambar. |
| Hasil per kategori | Exact match pada empat kelompok foto. |
| False alarm foto negatif | Foto tanpa kedua kelas yang mendapatkan deteksi pothole atau crack. |
| Waktu API dan waktu klien | Waktu proses yang dilaporkan API dan waktu permintaan dari evaluator; dibedakan. |

Hasil disimpan ke folder run baru di `data/ground_truth_results/`. Buka `report.md`
untuk ringkasan, `predictions.csv` untuk hasil per foto, dan `metrics.json` untuk
metrik serta konfigurasi. Respons JSON asli dan gambar dengan bbox prediksi juga
disimpan untuk pemeriksaan kesalahan. Gambar prediksi terpisah dari label ground truth.
Gunakan `--no-images` jika gambar anotasi prediksi tidak diperlukan.

Foto yang gagal diproses dicatat sebagai error, bukan dianggap tidak ada kerusakan.
Periksa jumlah berhasil, dilewati, dan error sebelum mengutip metrik. Error API
membuat run tidak lengkap dan menghasilkan exit code gagal.

## Evaluasi final setelah label diperiksa

Periksa setiap foto dan pastikan `expected_category`, `pothole_present`, dan
`cracks_present` sesuai isi gambar. Isi `reviewer`, `reviewed_at`, dan ubah
`label_status` menjadi `verified`. Biarkan gambar meragukan `needs_review`, atau
gunakan `excluded` dengan alasan. Kemudian jalankan:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_ground_truth.py
```

Tanpa `--allow-provisional`, evaluator hanya memakai baris `verified`. Evaluator
tidak mengubah status verifikasi secara otomatis berdasarkan hasil model.

## Untuk evaluasi lokasi dan mAP

Evaluator ini menghitung metrik **kehadiran kelas per gambar**. Ia belum menghitung
precision/recall objek atau mAP. Bbox ground truth saat ini masih kosong. Foto yang
prediksi kelasnya benar belum tentu mempunyai lokasi bbox yang tepat.

Untuk tahap berikutnya, anotasi seluruh objek pada `bbox_annotations.csv`, satu
baris per objek: `image_id`, `object_id`, kelas global `0=pothole` atau `1=cracks`,
serta `x_min,y_min,x_max,y_max` dalam piksel. Gunakan ukuran sesudah koreksi EXIF.
Jumlah objek harus sesuai bbox yang telah diperiksa; foto negatif terverifikasi
tidak mempunyai baris objek. Setelah anotasi lengkap, diperlukan evaluasi objek
yang memasangkan prediksi dengan bbox ground truth dan menghitung AP/mAP.
Mengisi file bbox saja belum membuat script kehadiran kelas ini menghitung mAP.
