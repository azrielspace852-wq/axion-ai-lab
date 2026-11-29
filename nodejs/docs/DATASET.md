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
## Marker Kustom di JSONL (`$.s`, `$.u`, `$.a`)
Tanda pengenal role tidak bergantung pada nama field JSON. Marker `$.s`, `$.u`, `$.a` ditempatkan **di dalam string content** pada baris JSONL apa pun. Sistem akan mendeteksi marker tersebut dan menetapkan role berdasarkan penempatan marker dalam string.

### Contoh format yang benar
```jsonl
{"content": "$.s Anda adalah asisten AI yang ramah dan menjawab dalam Bahasa Indonesia."}
{"content": "$.u halo, apa kabar?"}
{"content": "$.a Halo! Saya baik, terima kasih. Ada yang bisa saya bantu?"}
{"content": "$.u apa itu artificial intelligence?"}
{"content": "$.a Artificial intelligence adalah ilmu yang membuat komputer melakukan tugas yang memerlukan kecerdasan manusia."}
```

### Penjelasan marker
| Marker | Role | Keterangan |
|--------|------|------------|
| `$.s`  | system | Prompt sistem / instruksi awal |
| `$.u`  | user   | Pesan dari pengguna |
| `$.a`  | assistant | Balasan dari AI (dihitung dalam loss) |

### Catatan penting
- Marker tidak harus di field tertentu — bisa ada di field `content`, `text`, `message`, atau nama field apa pun.
- Marker dapat muncul berulang dalam satu string untuk percakapan multi-turn.
- Semua teks di antara marker akan dianggap sebagai content dari role yang ditandai.
- Jika tidak ada marker, JSONL akan diproses sebagai teks bebas (semua token dihitung dalam loss).