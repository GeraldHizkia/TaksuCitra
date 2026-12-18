# Laporan Akhir Proyek TaksuCitra

Dokumentasi akademik ini disusun berdasarkan kondisi final kode sumber dan hasil pengujian aktual pada repositori `TaksuCitra` (Platform Demo *Image Processing Programming* Semester 5).

## Daftar Segmen Laporan

1. [BAB I: Pendahuluan](BAB_1_PENDAHULUAN.md)
   Latar belakang permasalahan, rumusan masalah, tujuan pengembangan, batasan sistem, serta sistematika penulisan laporan.
2. [BAB II: Arsitektur Sistem dan Teknologi](BAB_2_ARSITEKTUR_DAN_TEKNOLOGI.md)
   Spesifikasi perangkat lunak, struktur direktori proyek, pola pemisahan *routing* dan logika pemrosesan, arsitektur antarmuka generik, serta manajemen *payload* dan galat.
3. [BAB III: Metode Pengolahan Citra dan Fitur Final](BAB_3_METODE_DAN_FITUR_FINAL.md)
   Rincian algoritma dan seluruh fitur final pada sepuluh kelompok modul: Operasi Piksel, Konversi Gambar, Operasi Histogram, Morfologi Citra, Peningkatan dan Analisis, AI Lab, Advanced Ops, Feature Extraction Lab, Matching Lab (termasuk CBIR 1-ke-N, EER, dan Audio DTW), serta Mode Khusus.
4. [BAB IV: Implementasi Antarmuka dan REST API](BAB_4_IMPLEMENTASI_API_DAN_ANTARMUKA.md)
   Daftar endpoint HTTP pada `app.py`, format pertukaran data JSON dan Base64, mekanisme panel interaktif pada `static/js/`, serta pengelolaan basis data bawaan citra dan suara.
5. [BAB V: Pengujian dan Evaluasi Sistem](BAB_5_PENGUJIAN_DAN_EVALUASI.md)
   Hasil eksekusi 44 kasus uji otomatis pada direktori `tests/`, verifikasi kondisi modul AI Lab tanpa model eksternal, temuan lingkungan virtual Python, dan evaluasi objektif keterbatasan sistem.
6. [BAB VI: Penutup](BAB_6_PENUTUP.md)
   Kesimpulan pencapaian sistem berdasarkan implementasi aktual dan rekomendasi teknis untuk pengembangan lanjutan.
