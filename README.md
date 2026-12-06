# Hand Tracking Filter HD — High-FPS Async (6 Gestures)

Aplikasi filter kamera real-time berbasis **Python + OpenCV + MediaPipe Tasks (`HandLandmarker` & `ImageSegmenter`)** dengan arsitektur **Multi-Threaded High-FPS Async**. Pembacaan kamera, pelacakan 21 titik tangan, segmentasi siluet tubuh, dan rendering visual berjalan di thread terpisah sehingga gerakan animasi tetap mulus hingga **120+ FPS**.

---

## Fitur Utama

- **6 Filter Gestur Tangan Real-Time:**
  - **Netral** — Kerangka tangan 21 titik hijau neon (`IDLE`)
  - **`👎` Jempol Bawah** — **`FILTER: EXTREME THUNDERSTORM` (`RAIN`)**: gradasi badai dingin, hujan deras miring 2 lapis, cipratan air oval di bawah layar, kilatan langit, dan petir bercabang.
  - **`🫶` Hati Dua Tangan** — **`FILTER: FLYING LOVE STORM` (`LOVE`)**: vignette pink-magenta, pusat cahaya di tengah tangan, gelombang cincin cinta, kilau bintang, dan ratusan hati neon terbang (mendukung gaya C-Heart, Segitiga Lancip `^`/`v`, maupun Inverted Heart).
  - **`🤘` Gestur Rock** — **`FILTER: CYBERPUNK LASER CLUB` (`DISCO`)**: bola disko berputar, sapuan laser warna-warni, lantai grid 3D cyan, bokeh panggung, *finger light trails*, dan equalizer pelangi. Menggunakan **Person Segmentation** agar subjek tetap tampil jelas **di depan** efek sambil terkena bias warna lampu disko dan *neon rim-light*.
  - **`👍` Jempol Atas** — **`FILTER: NIGHT SKY FIREWORKS` (`FIREWORKS`)**: meredupkan latar ruangan menjadi langit malam dengan pencahayaan wajah cerah dan ledakan kembang api radial *mint-cyan* & perak-putih **di belakang bahu subjek**.
  - **`☝️` Tunjuk Atas** — **`FILTER: FALLING STARS SPARKLE` (`SPARKLES`)**: bintang difraksi 4-sudut (`✦`) warna kuning emas & putih berlian dengan bokeh lembut & *Pro-Mist glow* yang menempel di kontur siluet rambut, bahu, dan jari telunjuk lalu jatuh perlahan.
  - **`✌️` Peace / V** — **`FILTER: FOTO KITA BLUR` (`BLUR`)**: efek *Uniform Full-Frame Gaussian Blur* merata dengan transisi *ease-out* halus saat gestur ditahan dan langsung kembali tajam saat dilepas.
- **Native HD Camera Pipeline (`720p` / `1080p`):** Mendukung *switch* resolusi kamera asli secara langsung (`[R]`) serta penajaman mikro *real-time* (`[H] HD Clarity`).
- **Auto-Download Model MediaPipe:** Model `hand_landmarker.task` dan `selfie_segmenter_landscape.tflite` otomatis diunduh ke folder `models/` saat dijalankan pertama kali.

---

## Prasyarat & Instalasi

Pastikan **Python 3.10+** dan **Webcam** sudah tersedia.

```bash
# 1. Clone repositori
git clone https://github.com/Regan-AGR/hand-tracking-filter-hd.git
cd hand-tracking-filter-hd

# 2. Buat virtual environment (disarankan)
python -m venv .venv

# Aktivasi di Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Atau di Windows (CMD):
# .venv\Scripts\activate.bat
# Atau di Linux / macOS:
# source .venv/bin/activate

# 3. Instal library yang diperlukan
pip install -r requirements.txt
```

---

## Cara Menjalankan

**Via Terminal:**
```bash
python hand_tracking_filter.py
```

**Opsi Tambahan:**
```bash
python hand_tracking_filter.py --res 1080p    # Mulai langsung dalam Full HD 1080p
python hand_tracking_filter.py --mirror       # Aktifkan mode cermin sejak awal
python hand_tracking_filter.py --camera 1     # Pilih index webcam tertentu
python hand_tracking_filter.py --self-test    # Jalankan uji mandiri & benchmark FPS
```

**Di Windows:** Anda juga dapat langsung klik dua kali file `run.bat`.

---

## Kontrol Keyboard

| Tombol | Fungsi |
| :--- | :--- |
| **`[M]`** | Toggle Mirror `ON` / `OFF` |
| **`[R]`** | Switch Resolusi Kamera (**`720p HD`** ↔ **`1080p Full HD`**) |
| **`[H]`** | Toggle **HD Clarity** `ON` / `OFF` |
| **`[F]`** | Toggle **Fullscreen** |
| **`[C]`** | Ganti Kamera (*Cycle Camera Index*) |
| **`[1]` – `[6]`** | Uji manual filter (`Rain`, `Love`, `Disco`, `Fireworks`, `Sparkles`, `Blur`) |
| **`[0]`** | Kembali ke mode deteksi **Auto Gestur Tangan** |
| **`[Q]`** / **`ESC`** | Keluar aplikasi |

---

## Pengujian (Unit Tests)

```bash
python test_hand_tracking_filter.py -v
```

---

## Lisensi

Proyek ini dirilis di bawah lisensi [MIT](LICENSE).
