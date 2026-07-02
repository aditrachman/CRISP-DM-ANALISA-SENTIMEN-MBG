# LAPORAN ANALISIS SENTIMEN  
# Program Makan Bergizi Gratis (MBG)

### Framework CRISP-DM — Data Mining SMT 4
**Dataset:** Twitter/X — 3.459 tweet (3.319 setelah preprocessing)  
**Metode:** NLP + Machine Learning (4 algoritma)  
**Periode:** 8 Jan – 11 Feb 2025 (35 hari pertama program MBG)

---

## Daftar Isi

1. [Business Understanding](#1-business-understanding)
2. [Data Understanding](#2-data-understanding)
3. [Data Preparation](#3-data-preparation)
4. [Modeling](#4-modeling)
5. [Evaluation](#5-evaluation)
6. [Deployment & Output](#6-deployment--output)
7. [Kesimpulan & Rekomendasi Kebijakan](#7-kesimpulan--rekomendasi-kebijakan)

---

## 1. Business Understanding

### 1.1 Latar Belakang

Program Makan Bergizi Gratis (MBG) adalah program unggulan pemerintahan Presiden Prabowo Subianto yang resmi diluncurkan pada 6 Januari 2025. Program ini menargetkan 83 juta penerima manfaat (anak sekolah dan ibu hamil) di seluruh Indonesia. Dataset yang dianalisis mencakup **35 hari pertama** program (8 Jan – 11 Feb 2025), yaitu periode awal peluncuran di mana publik masih dalam fase **sosialisasi dan pembentukan opini**. Sentimen yang terekam lebih mencerminkan **ekspektasi dan kekhawatiran awal** dibandingkan evaluasi implementasi jangka panjang. Sejak peluncurannya, MBG memicu diskusi publik masif di media sosial — terutama Twitter/X.

Analisis manual terhadap jutaan komentar tidak feasible, sehingga diperlukan pendekatan otomatis berbasis machine learning untuk mengukur persepsi publik secara terstruktur.

### 1.2 Tujuan Proyek

1. Mengklasifikasikan sentimen publik terhadap MBG (positif, negatif, netral) secara otomatis
2. Mengidentifikasi aspek MBG yang paling banyak diperbincangkan dan dikritik
3. Membandingkan performa 4 algoritma machine learning untuk klasifikasi teks Bahasa Indonesia
4. Menghasilkan insight berbasis data untuk evaluasi kebijakan

### 1.3 Pertanyaan Penelitian

1. Bagaimana distribusi sentimen publik terhadap program MBG di Twitter/X?
2. Aspek apa yang paling sering disorot dalam perbincangan terkait MBG?
3. Algoritma mana yang menghasilkan akurasi tertinggi?
4. Apakah hasil analisis sentimen dapat digunakan sebagai indikator evaluasi program?

---

## 2. Data Understanding

### 2.1 Sumber Dataset

Dataset bersumber dari Kaggle (publik), berisi tweet berbahasa Indonesia terkait program MBG yang dikumpulkan dari platform Twitter/X.

### 2.2 Statistik Dataset

| Metrik | Nilai |
|---|---|
| Total tweet (raw) | 3.459 |
| Rentang tanggal | **8 Jan – 11 Feb 2025** (35 hari) |
| Tweet bahasa Indonesia | 3.443 (99.5%) |
| Tweet duplikat | 124 |
| Tweet dengan lokasi | 1.652 (47.8%) |
| Rata-rata panjang tweet | 186 karakter |
| Jumlah kolom | 15 |

### 2.3 Struktur Kolom

| Kolom | Tipe | Keterangan |
|---|---|---|
| `full_text` | string | Konten teks tweet — fitur utama |
| `created_at` | datetime | Waktu tweet (UTC) |
| `favorite_count` | integer | Jumlah like |
| `retweet_count` | integer | Jumlah retweet |
| `reply_count` | integer | Jumlah balasan |
| `lang` | string | Bahasa tweet |
| `location` | string | Lokasi pengguna |
| `username` | string | Username akun |
| Lainnya | — | Metadata Twitter |

### 2.4 Observasi Awal

- Kolom `full_text` adalah fitur utama untuk analisis
- Label sentimen **belum tersedia** — perlu dibuat melalui proses auto-labeling
- Kolom `location` banyak kosong — tidak digunakan sebagai fitur utama
- Terdapat retweet, URL, mention, dan hashtag yang perlu dibersihkan

---

## 3. Data Preparation

### 3.1 Pipeline Preprocessing

| # | Langkah | Detail | Output |
|---|---|---|---|
| 1 | Filter bahasa | `lang == 'in'` | 3.443 tweet |
| 2 | Hapus duplikat | Berdasarkan `full_text` | 3.319 tweet |
| 3 | Hapus retweet | Hilangkan `RT @` | 3.319 tweet |
| 4 | Hapus URL | Regex `https?://\S+` | — |
| 5 | Hapus mention | Regex `@\w+` | — |
| 6 | Hapus hashtag | Regex `#\w+` | — |
| 7 | Hapus non-alfanumerik | Regex `[^a-zA-Z\s]` | — |
| 8 | Lowercase | `str.lower()` | — |
| 9 | Normalisasi slang | Kamus 30+ slang | Contoh: `gak`→`tidak`, `yg`→`yang` |
| 10 | Stopwords | Sastrawi (ID) | — |
| 11 | Stemming | Sastrawi (Nazief-Adriani) | — |

**Total data siap pakai: 3.319 tweet**

### 3.2 Strategi Labeling — InSet Lexicon

Pendekatan lexicon-based menggunakan kamus sentimen Bahasa Indonesia (InSet):

- Setiap kata dalam tweet diberi skor: **+1** jika positif, **-1** jika negatif
- Skor total tweet dijumlahkan
- Threshold: `> 0` → positif, `< 0` → negatif, `= 0` → netral

**Kamus yang digunakan:**
- **Kata positif:** 120+ kata (baik, bagus, hebat, sukses, bergizi, sehat, dll)
- **Kata negatif:** 120+ kata (buruk, korupsi, gagal, macet, masalah, dll)

### 3.3 Hasil Labeling

| Sentimen | Jumlah | Persentase |
|---|---|---|
| **Positif** | **2.392** | **72.1%** |
| Netral | 690 | 20.8% |
| Negatif | 237 | 7.1% |
| **Total** | **3.319** | **100%** |

**Visualisasi distribusi sentimen:**

![Distribusi Sentimen](distribusi_sentimen.png)

**Insight:** Publik dominan bersikap positif terhadap program MBG (72.1%). Sentimen negatif hanya 7.1% — relatif kecil. **Catatan penting:** data ini diambil pada bulan pertama program. Sentimen positif tinggi wajar karena publik masih dalam fase ekspektasi dan dukungan awal. Sentimen negatif 7.1% lebih mencerminkan **kekhawatiran antisipatif** (takut korupsi, khawatir distribusi macet) bukan evaluasi terhadap program yang sudah berjalan lama.

### 3.4 Fitur untuk Modeling

- **TF-IDF Vectorizer:** max_features=3.000, ngram_range=(1,2), min_df=2
- Matrix: **3.319 × 3.000** (sparse)

---

## 4. Modeling

### 4.1 Algoritma yang Dibandingkan

| Algoritma | Library | Parameter |
|---|---|---|
| **Naive Bayes** | `sklearn.naive_bayes.MultinomialNB` | Default |
| **SVM (Linear)** | `sklearn.svm.SVC` | kernel=linear, probability=True |
| **Logistic Regression** | `sklearn.linear_model.LogisticRegression` | max_iter=1000 |
| **Random Forest** | `sklearn.ensemble.RandomForestClassifier` | n_estimators=100 |

### 4.2 Split Data

- **Training:** 80% (2.655 tweet)
- **Testing:** 20% (664 tweet)
- **Metode:** Stratified split (menjaga proporsi label)
- **Random state:** 42 (reproduksibilitas)

---

## 5. Evaluation

### 5.1 Hasil Perbandingan Model

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **Naive Bayes** | 78.92% | 0.4669 | 0.5022 | **0.4839** | 0.8887 |
| **SVM (Linear)** | **83.28%** | **0.8013** | **0.5981** | **0.6130** | **0.9226** |
| Logistic Regression | 83.58% | 0.8016 | 0.5764 | 0.5944 | 0.9219 |
| Random Forest | 83.28% | 0.7503 | 0.5524 | 0.5582 | 0.9030 |

**Confusion Matrix — 4 Model:**

![Confusion Matrix](confusion_matrix_all.png)

### 5.2 Analisis Performa Model

**SVM (Linear) — Model Terbaik**
- **Accuracy: 83.28%** — mampu mengklasifikasikan 83 dari 100 tweet dengan benar
- **F1-Score (macro): 0.613** — tertinggi di antara semua model
- **ROC-AUC: 0.923** — sangat baik dalam membedakan kelas sentimen

**Logistic Regression** — hampir setara SVM (Accuracy 83.58%), tapi F1 lebih rendah (0.594 vs 0.613). SVM lebih unggul dalam menyeimbangkan precision-recall di semua kelas.

**Naive Bayes** — terendah (78.92%). Wajar karena asumsi independensi fitur sering tidak terpenuhi pada data teks.

**Random Forest** — akurasi 83.28% setara SVM, tapi F1 lebih rendah. Kurang optimal untuk data teks sparse berdimensi tinggi.

### 5.3 Interpretasi Confusion Matrix (SVM)

Dari 664 tweet uji:

| Aktual ↓ | Pred: Positif | Pred: Netral | Pred: Negatif |
|---|---|---|---|
| **Positif (478)** | **445** ✅ | 24 ❌ | 9 ❌ |
| **Netral (138)** | 49 ❌ | **75** ✅ | 14 ❌ |
| **Negatif (48)** | 11 ❌ | 4 ❌ | **33** ✅ |

- **Positif:** 93.1% terdeteksi benar — model sangat baik mengenali sentimen positif
- **Netral:** 54.3% — cukup banyak tertukar dengan positif (35.5%) → wajar karena batas tipis antara netral dan positif ringan
- **Negatif:** 68.8% — cukup baik, 22.9% salah diklasifikasikan sebagai positif

**Wordcloud per Sentimen:**

![Wordcloud per Sentimen](wordcloud_per_sentimen.png)

### 5.4 Analisis Wordcloud — Insight Kualitatif

**Sentimen Positif:**
Kata dominan: *program, gratis, makan, anak, sekolah, bergizi, sehat, presiden, baik, bagus*
→ Masyarakat mengapresiasi program karena memberikan **makanan bergizi gratis untuk anak sekolah**.

**Sentimen Negatif:**
Kata dominan: *program, anggaran, korupsi, dana, rakyat, masalah, gagal, pemerintah, susah, macet*
→ Kekhawatiran publik terpusat pada **potensi korupsi anggaran** dan **masalah distribusi**. Perlu digarisbawahi: karena data diambil di bulan pertama, kritik ini bersifat **antisipatif** — bukan bukti korupsi atau kegagalan sudah terjadi, melainkan **skeptisisme publik** terhadap program pemerintah yang merupakan pola umum pada kebijakan baru.

**Sentimen Netral:**
Kata dominan: *program, makan, gratis, anak, pemerintah, hari, lihat, orang, berita, data*
→ Tweet informatif/berita yang tidak mengandung opini.

---

## 6. Deployment & Output

### 6.1 Deliverables

| # | File | Keterangan |
|---|---|---|
| D-01 | `analisis_sentimen_mbg.ipynb` | Notebook pipeline lengkap (9 cells) |
| D-02 | `DatasetMBG_labeled.csv` | 3.319 tweet + kolom sentimen |
| D-03 | Laporan ini | Laporan CRISP-DM lengkap |
| D-04 | `distribusi_sentimen.png` | Bar chart + pie chart distribusi |
| D-05 | `confusion_matrix_all.png` | Confusion matrix 4 model |
| D-06 | `wordcloud_per_sentimen.png` | Wordcloud positif/netral/negatif |
| D-07 | `perbandingan_model.csv` | Tabel metrik 4 model |

### 6.2 Link ke File Output

| Visual | File |
|---|---|
| ![Distribusi](distribusi_sentimen.png) | `distribusi_sentimen.png` |
| ![Confusion Matrix](confusion_matrix_all.png) | `confusion_matrix_all.png` |
| ![Wordcloud](wordcloud_per_sentimen.png) | `wordcloud_per_sentimen.png` |
| Dataset berlabel | `DatasetMBG_labeled.csv` |

---

## 7. Kesimpulan & Rekomendasi Kebijakan

### 7.1 Jawaban Pertanyaan Penelitian

| Pertanyaan | Jawaban | Bukti |
|---|---|---|
| **1. Distribusi sentimen?** | Positif 72.1%, Netral 20.8%, Negatif 7.1% | `distribusi_sentimen.png`, `DatasetMBG_labeled.csv` |
| **2. Aspek paling disorot?** | Positif: gizi anak sekolah. Negatif: anggaran, korupsi, distribusi | `wordcloud_per_sentimen.png` |
| **3. Algoritma terbaik?** | SVM Linear — Accuracy 83.28%, F1 0.613, ROC-AUC 0.923 | `confusion_matrix_all.png`, `perbandingan_model.csv` |
| **4. Bisa jadi indikator evaluasi?** | Ya — model mampu mengklasifikasikan opini publik secara otomatis dengan akurasi tinggi | Seluruh pipeline |

### 7.2 Rekomendasi untuk Evaluasi Program MBG

**Temuan** → **Rekomendasi**

1. **72.1% sentimen positif (fase awal)** → Program mendapat sambutan positif di bulan pertama. **Catatan:** optimisme awal belum tentu bertahan. Pemerintah perlu **monitoring berkala** (bulanan/kuartalan) untuk melihat apakah dukungan ini stabil, meningkat, atau menurun seiring implementasi.

2. **7.1% sentimen negatif (kekhawatiran antisipatif)** — Pada fase awal, kritik lebih bersifat **skeptisisme preventif** daripada evaluasi kegagalan. Namun, isu yang muncul perlu diantisipasi:
   - **Korupsi anggaran** → Transparansi anggaran dan pengawasan ketat sejak awal
   - **Distribusi tidak merata** → Perencanaan logistik terutama daerah terpencil
   - **Kualitas makanan** → Standarisasi gizi sebelum program meluas

3. **Keterbatasan temporal** → Data hanya mencakup 35 hari pertama. Untuk evaluasi kebijakan yang komprehensif, diperlukan data pada **tahap implementasi lanjutan** (3-6 bulan setelah peluncuran) ketika publik sudah merasakan dampak nyata program.

4. **Model SVM (83.28%) viable untuk monitoring** → Pemerintah dapat menggunakan sistem serupa untuk *real-time sentiment monitoring* berkelanjutan guna melacak perubahan opini publik dari waktu ke waktu.

### 7.3 Keterbatasan Penelitian

1. **Sumber data terbatas** — hanya Twitter/X, tidak mewakili seluruh populasi Indonesia
2. **Auto-labeling (InSet Lexicon)** — tidak menangkap konteks, sarkasme, atau makna implisit
3. **Periode data sangat terbatas** — hanya 35 hari pertama program (8 Jan – 11 Feb 2025). Hasil analisis **tidak dapat** diekstrapolasi sebagai evaluasi final program, melainkan sebagai **snapshot opini publik fase awal**
4. **Validasi terbatas** — perlu ground truth manual untuk validasi akurasi labeling

### 7.4 Saran Penelitian Lanjutan

| Saran | Tujuan |
|---|---|
| **Analisis temporal (bulanan/kuartalan)** | Melacak perubahan opini publik dari fase awal → implementasi → evaluasi |
| Tambah data dari multi-platform (Instagram, TikTok, YouTube) | Cakupan representasi lebih luas |
| Gunakan deep learning (IndoBERT, LSTM) | Peningkatan akurasi (potensi >90%) |
| Labeling manual sampel 500-1000 tweet | Ground truth yang lebih akurat |
| Analisis aspek (aspect-based sentiment) | Identifikasi topik spesifik dalam setiap tweet |

---

## Referensi

1. Azhari, M., & Parjito, P. (2024). Analisis sentimen opini publik program makan siang gratis dengan random forest. *BITS*, 6(3), 1932–1942.
2. JITET. (2025). Analisis Sentimen Cuitan di Media Sosial X Tentang Program MBG dengan NLP. [SVM: 92%]
3. JPNM. (2025). Analisis Sentimen Publik Program MBG Menggunakan SVM. [SVM: 78%, LR: 82%]
4. RIGGS. (2025). Analisis Sentimen Publik terhadap MBG dengan Naive Bayes. [NB: 84%]

---

*Laporan ini dibuat secara otomatis menggunakan pipeline Python — CRISP-DM Framework*  
*Dataset: Kaggle (publik) | Tools: Python 3.13, scikit-learn, Sastrawi, NLTK*  
*Periode analisis: Juni 2026*  
*Dataset: 8 Jan – 11 Feb 2025 (35 hari pertama program MBG)*
