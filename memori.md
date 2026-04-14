# Memori Proyek — Lumina Redline
Diperbarui: 2026-04-14 15:55

## Ringkasan Proyek
Dashboard Flask untuk analisis transaksi Bitcoin dengan UI forensik interaktif. Fokus sesi ini adalah merombak tampilan agar lebih modern, mengganti tema ke merah-hitam terang, dan menambahkan mapping dinamis berbasis D3.js.

## Stack Teknologi
- Backend: Flask, PyTorch
- Frontend: HTML, Tailwind CDN, JavaScript, D3.js
- Model: LSTM klasifikasi mixer Bitcoin

## Progres Terakhir
- [x] Rombak total `templates/index.html` ke tema merah-hitam terang
- [x] Tambahkan force graph D3 yang bisa di-drag, zoom, dan acak ulang
- [x] Hubungkan hasil analisis ke statistik dashboard dan mapping
- [x] Rapikan indeks detail keluaran di `detector_logic.py`
- [ ] Verifikasi visual langsung di browser

## Keputusan Teknis Penting
| Tanggal    | Keputusan | Alasan |
|------------|-----------|--------|
| 2026-04-14 | Gunakan D3 force simulation untuk view mapping | SVG statis lama tidak cukup interaktif dan tidak menjawab kebutuhan drag/zoom |
| 2026-04-14 | Tema digeser ke merah-hitam terang | Menyesuaikan permintaan visual terbaru pengguna |
| 2026-04-14 | Detail `input_count`, `output_count`, `size`, `fee`, dan alamat dibetulkan di backend | Statistik lama tidak memetakan indeks agregasi dengan benar |

## Catatan Aktif
- Cek hasil render di browser untuk memastikan proporsi node dan panel sesuai di resolusi target
- Jika diperlukan, tambahkan data edge/warna yang lebih spesifik dari backend

## Bug & Workaround Diketahui
| Bug | Workaround / Status |
|-----|----------------------|
| Belum ada verifikasi visual otomatis untuk JavaScript frontend | Perlu uji manual di browser |

## Konteks Penting Lainnya
- `templates/index.html` ditulis ulang lewat beberapa segmen shell karena patch tunggal mentok limit proses Windows.
- `python -m py_compile app.py detector_logic.py` sudah lolos.
