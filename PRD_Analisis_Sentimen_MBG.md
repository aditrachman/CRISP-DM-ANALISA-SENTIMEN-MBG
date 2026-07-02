# PRODUCT REQUIREMENTS DOCUMENT
# Analisis Sentimen Program Makan Bergizi Gratis (MBG)
### *Menggunakan Framework CRISP-DM dan Python*

---

| Field | Detail |
|---|---|
| **Mata Kuliah** | Data Mining |
| **Topik** | Analisis Sentimen Kebijakan Publik |
| **Dataset** | Twitter/X MBG — CSV Publik (Kaggle) |
| **Metode** | CRISP-DM + NLP + Machine Learning |
| **Bahasa** | Python 3.x |
| **Output** | Laporan Ilmiah + Presentasi + Notebook Python |
| **Versi Dokumen** | 1.0 — Juni 2025 |

---

## 1. Business Understanding

---

### 1.1 Latar Belakang

Program Makan Bergizi Gratis (MBG) adalah program unggulan pemerintahan Presiden Prabowo Subianto yang resmi diluncurkan pada 6 Januari 2025. Program ini bertujuan meningkatkan asupan gizi anak sekolah dan ibu hamil, dengan target menjangkau 83 juta penerima manfaat di seluruh Indonesia.

Sejak peluncurannya, MBG memicu diskusi publik yang masif di media sosial — terutama Twitter/X — baik yang bersifat positif (dukungan, apresiasi) maupun negatif (kritik terhadap implementasi, anggaran, kualitas makanan). Analisis manual terhadap jutaan komentar tidak feasible, sehingga diperlukan pendekatan otomatis berbasis machine learning.

### 1.2 Tujuan Proyek

- Mengklasifikasikan sentimen publik terhadap MBG (positif, negatif, netral) secara otomatis
- Mengidentifikasi aspek-aspek MBG yang paling banyak diperbincangkan dan dikritik
- Membandingkan performa beberapa algoritma machine learning untuk tugas klasifikasi teks Bahasa Indonesia
- Menghasilkan insight berbasis data yang dapat digunakan sebagai bahan evaluasi kebijakan

### 1.3 Pertanyaan Penelitian

1. Bagaimana distribusi sentimen publik (positif/negatif/netral) terhadap program MBG di Twitter/X?
2. Aspek apa yang paling sering disorot dalam perbincangan terkait MBG?
3. Algoritma mana yang menghasilkan akurasi tertinggi untuk klasifikasi sentimen teks informal Bahasa Indonesia?
4. Apakah hasil analisis sentimen dapat digunakan sebagai indikator awal evaluasi program?

### 1.4 Manfaat Output

Output proyek ini dapat dimanfaatkan oleh:

- **Pemerintah / Badan Gizi Nasional (BGN)** — sebagai data pendukung evaluasi persepsi publik dan strategi komunikasi
- **Akademisi** — sebagai referensi metodologi NLP untuk analisis kebijakan publik berbahasa Indonesia
- **Masyarakat umum** — untuk memahami gambaran besar opini kolektif terhadap program MBG

---

## 2. Data Understanding

---

### 2.1 Sumber Dataset

Dataset yang digunakan berasal dari Kaggle (publik), berisi tweet berbahasa Indonesia terkait program MBG yang dikumpulkan dari platform Twitter/X.

### 2.2 Struktur Dataset

| Kolom | Tipe Data | Keterangan |
|---|---|---|
| `conversation_id_str` | string/float | ID unik percakapan Twitter |
| `created_at` | datetime string | Waktu tweet dibuat (format UTC) |
| `full_text` | string | Konten teks tweet — **FITUR UTAMA** |
| `favorite_count` | integer | Jumlah like |
| `retweet_count` | integer | Jumlah retweet |
| `reply_count` | integer | Jumlah balasan |
| `lang` | string | Bahasa tweet (target: 'in' = Indonesia) |
| `location` | string | Lokasi pengguna (opsional, banyak kosong) |
| `username` | string | Username akun Twitter |
| `tweet_url` | string | URL langsung ke tweet |
| `user_id_str` | string/float | ID unik pengguna |
| `image_url` | string | URL gambar jika ada (sering kosong) |
| `in_reply_to_screen_name` | string | Target balasan jika reply |
| `quote_count` | integer | Jumlah quote tweet |

### 2.3 Observasi Awal

- Kolom utama untuk analisis: `full_text`
- Kolom label sentimen **BELUM ADA** — perlu ditambahkan melalui proses labeling (lihat fase Data Preparation)
- Banyak tweet berbentuk retweet (dimulai dengan `RT @...`) — perlu difilter atau dideduplicasi
- Kolom `location` banyak kosong — tidak digunakan sebagai fitur utama
- Terdapat tweet dalam bahasa lain (Inggris, Jawa, dll) — filter berdasarkan kolom `lang == 'in'`
- Kemungkinan noise: URL, mention (@user), hashtag (#), emoji — perlu dibersihkan

---

## 3. Data Preparation

---

### 3.1 Pipeline Preprocessing Teks

Urutan preprocessing yang direkomendasikan untuk teks Twitter berbahasa Indonesia:

1. Hapus duplikat berdasarkan `full_text`
2. Filter hanya tweet berbahasa Indonesia (`lang == 'in'`)
3. Hapus retweet (`full_text.startswith('RT @')`)
4. Hapus URL (pola `https?://\S+`)
5. Hapus mention (`@username`)
6. Hapus hashtag (`#topik`) — atau bisa dipertahankan sebagai fitur
7. Hapus karakter non-alfanumerik dan angka
8. Ubah ke huruf kecil (lowercase)
9. Normalisasi kata tidak baku (menggunakan kamus slang Indonesia)
10. Hapus stopwords Bahasa Indonesia (library: PySastrawi atau NLTK ID)
11. Stemming menggunakan PySastrawi (Algoritma Nazief-Adriani)

### 3.2 Strategi Labeling Sentimen

Karena dataset **BELUM** memiliki label, tersedia tiga opsi pendekatan:

#### Opsi A — Lexicon-Based *(Direkomendasikan untuk Tugas)*

- Menggunakan kamus sentimen InSet Lexicon (Bahasa Indonesia)
- Setiap kata diberi skor positif/negatif, kemudian dijumlahkan per tweet
- Threshold: skor > 0 = positif, skor < 0 = negatif, skor = 0 = netral
- Kelebihan: tidak butuh data berlabel, cepat, transparan
- Kekurangan: tidak memahami konteks, sarkasme, atau kata baru

#### Opsi B — Manual Labeling Sample

- Ambil sampel representatif (~500–1000 tweet)
- Label secara manual (bisa dilakukan berkelompok)
- Gunakan sebagai ground truth untuk training dan evaluasi

#### Opsi C — Zero-Shot dengan Pre-trained Model

- Gunakan IndoBERT atau IndoNLU untuk prediksi langsung tanpa training
- Cocok jika tidak ada waktu untuk labeling manual

### 3.3 Fitur yang Digunakan untuk Modeling

- **TF-IDF Vectorizer** — representasi bobot kata berdasarkan frekuensi dokumen
- **Bag of Words (CountVectorizer)** — representasi frekuensi kata sederhana
- Opsional: panjang tweet, jumlah hashtag, jumlah mention sebagai fitur tambahan

---

## 4. Modeling

---

### 4.1 Algoritma yang Akan Dibandingkan

| Algoritma | Library Python | Keunggulan | Target Akurasi |
|---|---|---|---|
| Naive Bayes | `sklearn.naive_bayes` | Cepat, baseline yang kuat | 80–85% |
| SVM (Linear) | `sklearn.svm.SVC` | Terbukti efektif untuk teks | 85–92% |
| Logistic Regression | `sklearn.linear_model` | Interpretable, stabil | 80–85% |
| Random Forest | `sklearn.ensemble` | Robust terhadap noise | 78–84% |

### 4.2 Split Data

- Rasio Training : Testing = **80:20**
- Stratified split untuk menjaga proporsi label di setiap split
- Random state = 42 untuk reproduksibilitas

### 4.3 Library Python yang Dibutuhkan

| Library / Package | Fungsi |
|---|---|
| `pandas` | Manipulasi dan pembersihan dataset CSV |
| `numpy` | Operasi numerik |
| `scikit-learn` | Vectorizer, model ML, evaluasi (accuracy, f1, confusion matrix) |
| `PySastrawi` | Stemming dan stopword removal Bahasa Indonesia |
| `nltk` | Tokenisasi, stopwords tambahan |
| `matplotlib / seaborn` | Visualisasi distribusi sentimen, confusion matrix, wordcloud |
| `wordcloud` | Visualisasi kata yang sering muncul per kelas sentimen |
| `re` | Regex untuk preprocessing teks (built-in Python) |
| `inset-lexicon / csv` | Kamus sentimen Bahasa Indonesia untuk auto-labeling |

---

## 5. Evaluation

---

### 5.1 Metrik Evaluasi

- **Accuracy** — persentase prediksi yang benar dari total data uji
- **Precision** — dari semua yang diprediksi positif, berapa yang benar positif
- **Recall** — dari semua yang seharusnya positif, berapa yang berhasil dideteksi
- **F1-Score** — harmonik rata-rata precision dan recall (utama untuk data tidak seimbang)
- **Confusion Matrix** — visualisasi distribusi prediksi vs label aktual
- **ROC-AUC** — untuk evaluasi multi-class (One-vs-Rest)

### 5.2 Kriteria Keberhasilan

| Kriteria | Target Minimum | Target Optimal |
|---|---|---|
| Accuracy | >= 75% | >= 85% |
| F1-Score (macro) | >= 70% | >= 80% |
| Model terbaik teridentifikasi | Ya | Ya + penjelasan mengapa |
| Visualisasi hasil | Confusion matrix | + Wordcloud + Bar chart sentimen |

---

## 6. Deployment / Output Proyek

---

### 6.1 Deliverables

| # | Deliverable | Keterangan |
|---|---|---|
| D-01 | Notebook Python (.ipynb) | Pipeline lengkap: preprocessing → labeling → training → evaluasi. Dapat dijalankan di Google Colab |
| D-02 | Dataset berlabel (.csv) | Dataset asli + kolom label hasil labeling (positif/negatif/netral) |
| D-03 | Laporan Ilmiah | Mengikuti format CRISP-DM, mencakup metodologi, hasil, dan diskusi kebijakan |
| D-04 | Slide Presentasi | Ringkasan visual proyek untuk presentasi kelas |
| D-05 | Visualisasi Hasil | Grafik distribusi sentimen, confusion matrix, wordcloud per kelas |

### 6.2 Struktur File Notebook

Notebook Python diorganisasi dalam sel-sel berikut:

1. Install & Import Library
2. Load Dataset dari CSV
3. Eksplorasi Data Awal (EDA) — distribusi bahasa, panjang tweet, dll
4. Preprocessing & Cleaning Teks
5. Auto-Labeling dengan InSet Lexicon
6. Visualisasi Distribusi Label
7. Feature Extraction (TF-IDF)
8. Training Model (Naive Bayes, SVM, Logistic Regression, Random Forest)
9. Evaluasi & Perbandingan Model
10. Visualisasi Hasil (Confusion Matrix, Wordcloud)
11. Kesimpulan & Rekomendasi

---

## 7. Timeline Pengerjaan

---

| Minggu | Fase CRISP-DM | Aktivitas |
|---|---|---|
| Minggu 1 | Business & Data Understanding | Studi literatur, eksplorasi dataset, definisi label sentimen |
| Minggu 2 | Data Preparation | Preprocessing teks, auto-labeling dengan lexicon, validasi label |
| Minggu 3 | Modeling | Training semua algoritma, tuning parameter, perbandingan awal |
| Minggu 4 | Evaluation & Deployment | Evaluasi final, visualisasi, penulisan laporan, persiapan presentasi |

---

## 8. Referensi Jurnal Pendukung

---

Berikut adalah jurnal-jurnal yang relevan sebagai referensi metodologi dan pembanding hasil:

- Azhari, M., & Parjito, P. (2024). Analisis sentimen opini publik program makan siang gratis dengan random forest pada media. *Building of Informatics, Technology and Science (BITS)*, 6(3), 1932–1942.
- Mukarom, D. A. T., et al. (2025). Analisis Sentimen Berbasis Aspek Terhadap Program MBG di Twitter/X dengan Pendekatan Efektivitas Duncan. *Jurnal Pendidikan Sosial dan Humaniora*, 5(1), 1890–1907.
- JPNM. (2025). Analisis Sentimen Publik Program Makan Bergizi Gratis Menggunakan Support Vector Machine. *Jurnal Pustaka Nusantara Multidisiplin*. [SVM Accuracy: 78%, Logistic Regression: 82%]
- JITET. (2025). Analisis Sentimen Cuitan di Media Sosial X Tentang Program Makan Bergizi Gratis dengan Metode NLP. *Jurnal Informatika dan Teknik Elektro Terapan*. [SVM Accuracy: 92%]
- RIGGS. (2025). Analisis Sentimen Publik terhadap Program Makan Bergizi Gratis dengan Algoritma Naive Bayes. *Journal of AI and Digital Business*. [Naive Bayes Accuracy: 84%]
- Ibrahim, M. H. B., et al. (2025). Klasifikasi Opini Tidak Informatif Pada Program MBG Menggunakan Random Forest. *Indonesian Journal Computer Science*.

---

*PRD v1.0 — Analisis Sentimen MBG | Mata Kuliah Data Mining*
