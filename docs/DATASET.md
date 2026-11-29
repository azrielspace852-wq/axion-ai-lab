# DATASET HANDLING
## Format yang Didukung
AI Lab mendukung format: `.txt` (teks biasa), `.jsonl` (JSON Lines), `.csv`, `.xml`.
## Multi-file Support
- **Folder Path**: Berikan path ke folder (`path/to/data/`) untuk memproses **semua** file di dalamnya secara rekursif.
- **Single File**: Berikan path file spesifik (`path/to/file.ext`).
- **File Extensions**: Gunakan opsi `extensions` di konfigurasi untuk memfilter jenis file.
## Multimodal Training
- **Deteksi Biner**: Sistem mendeteksi file media/biner (`.jpg`, `.png`, `.mp3`, `.pdf`, dll.).
- **Peringatan**: Jika `multimodal: false` di konfigurasi, training akan gagal saat mendeteksi file non-teks.
- **Aktivasi**: Setel `multimodal: true` di konfigurasi untuk melatih dengan data multimodal.
## Schema
- Gunakan `schema` di konfigurasi untuk memvalidasi struktur JSONL.
