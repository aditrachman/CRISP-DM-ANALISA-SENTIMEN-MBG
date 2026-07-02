"""
CRISP-DM Pipeline: Analisis Sentimen MBG
Mata Kuliah Data Mining — SMT 4
"""
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')
import os

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

print("=== PIPELINE ANALISIS SENTIMEN MBG ===")
print("=" * 50)

# =====================
# 2. LOAD DATASET
# =====================
print("\n[2] Loading dataset...")
df = pd.read_csv("DatasetMBG.csv", dtype=str)
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Bahasa Indonesia: {(df['lang'] == 'in').sum()} tweets")

# =====================
# 3. EDA
# =====================
print("\n[3] EDA...")
print(f"  Duplicates: {df['full_text'].duplicated().sum()}")
print(f"  Retweets: {df['full_text'].str.startswith('RT @').sum()}")
df['tweet_length'] = df['full_text'].str.len()
print(f"  Avg tweet length: {df['tweet_length'].mean():.1f} chars")
print(f"  Have location: {df['location'].notna().sum()}")

# =====================
# 4. PREPROCESSING
# =====================
print("\n[4] Preprocessing...")

# Slang normalization dictionary
slang_dict = {
    'gak': 'tidak', 'ga': 'tidak', 'g': 'tidak', 'nggak': 'tidak', 'tdk': 'tidak',
    'gk': 'tidak', 'ngga': 'tidak', 'kagak': 'tidak', 'tak': 'tidak',
    'udah': 'sudah', 'udh': 'sudah', 'sdh': 'sudah', 'dah': 'sudah',
    'kalo': 'kalau', 'kl': 'kalau', 'klo': 'kalau', 'kalw': 'kalau',
    'aja': 'saja', 'doang': 'saja', 'dr': 'dari', 'dari': 'dari',
    'bgt': 'banget', 'banget': 'sangat', 'sgt': 'sangat', 'sangat': 'sangat',
    'sma': 'sama', 'dgn': 'dengan', 'dg': 'dengan', 'yo': 'iya',
    'krn': 'karena', 'karna': 'karena', 'soalnya': 'karena',
    'tp': 'tapi', 'tpi': 'tapi', 'tapinya': 'tapi', 'tapi': 'tapi',
    'msh': 'masih', 'masi': 'masih',
    'jd': 'jadi', 'jdi': 'jadi',
    'dpt': 'dapat', 'dapet': 'dapat', 'dapat': 'dapat',
    'yg': 'yang', 'yng': 'yang', 'y': 'yang',
    'pd': 'pada', 'pda': 'pada',
    'bs': 'bisa', 'bisa': 'bisa',
    'gw': 'saya', 'gue': 'saya', 'aku': 'saya', 'sy': 'saya',
    'lu': 'kamu', 'lo': 'kamu', 'km': 'kamu',
    'org': 'orang', 'orng': 'orang',
    'dlu': 'dulu', 'dl': 'dulu',
    'skrg': 'sekarang', 'skg': 'sekarang',
    'mkn': 'makan', 'makan': 'makan',
    'minum': 'minum', 'mnum': 'minum',
    'anak': 'anak', 'anak2': 'anak',
    'program': 'program', 'prgrm': 'program',
    'presiden': 'presiden', 'prsiden': 'presiden',
    'pemerintah': 'pemerintah', 'pmrntah': 'pemerintah',
    'sosial': 'sosial', 'sosmed': 'sosial',
    'positif': 'positif', 'positip': 'positif',
    'negatif': 'negatif', 'negatip': 'negatif',
    'free': 'gratis', 'gratis': 'gratis', 'grts': 'gratis',
    'makasih': 'terima kasih', 'mksh': 'terima kasih', 'trima kasih': 'terima kasih',
    'mending': 'lebih baik', 'mendingan': 'lebih baik',
    'msk': 'masuk', 'msuk': 'masuk',
    'hasil': 'hasil', 'hsl': 'hasil',
    'info': 'informasi', 'infonya': 'informasi',
    'sekolah': 'sekolah', 'sklh': 'sekolah',
    'berita': 'berita', 'brta': 'berita',
    'tolong': 'tolong', 'tlng': 'tolong',
    'bantu': 'bantu', 'bntu': 'bantu',
    'keren': 'keren', 'krn': 'karena', # keren vs karena conflict, handle separately
}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = str(text)
    text = re.sub(r'RT @\w+', '', text)  # hapus retweet marker
    text = re.sub(r'https?://\S+', '', text)  # hapus URL
    text = re.sub(r'@\w+', '', text)  # hapus mention
    text = re.sub(r'#\w+', '', text)  # hapus hashtag
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # hapus non-alfanumerik
    text = text.lower().strip()
    # slang normalization
    words = text.split()
    words = [slang_dict.get(w, w) for w in words]
    return ' '.join(words)


# Init Sastrawi
stemmer = StemmerFactory().create_stemmer()
stopword_remover = StopWordRemoverFactory().create_stop_word_remover()

df_clean = df[df['lang'] == 'in'].copy()
df_clean = df_clean.drop_duplicates(subset='full_text')
df_clean = df_clean[~df_clean['full_text'].str.startswith('RT @', na=False)]
print(f"  After filter (lang=in, dedup, no RT): {len(df_clean)}")

print("  Cleaning text...")
df_clean['text_clean'] = df_clean['full_text'].apply(clean_text)

print("  Removing stopwords...")
df_clean['text_clean'] = df_clean['text_clean'].apply(lambda x: stopword_remover.remove(x))

print("  Stemming...")
df_clean['text_clean'] = df_clean['text_clean'].apply(lambda x: stemmer.stem(x))

# Remove empty
df_clean = df_clean[df_clean['text_clean'].str.strip() != '']
print(f"  After preprocessing: {len(df_clean)} tweets")

# =====================
# 5. AUTO-LABELING — InSet Lexicon
# =====================
print("\n[5] Auto-labeling with InSet Lexicon...")

# InSet Lexicon — comprehensive Indonesian sentiment words
inset_pos = {
    'baik', 'bagus', 'hebat', 'mantap', 'keren', 'sukses', 'berhasil', 'unggul', 'maju',
    'pintar', 'cerdas', 'indah', 'cantik', 'elok', 'mulia', 'luhur', 'agung', 'bersih',
    'sehat', 'kuat', 'tegar', 'berani', 'rajin', 'giat', 'tekun', 'ulet', 'produktif',
    'inovatif', 'kreatif', 'efektif', 'efisien', 'optimal', 'sempurna', 'lengkap',
    'akurat', 'tepat', 'benar', 'sah', 'valid', 'relevan', 'aktual', 'terkini',
    'menarik', 'seru', 'asyik', 'ramai', 'meriah', 'semangat', 'antusias', 'gembira',
    'senang', 'bahagia', 'suka', 'cinta', 'sayang', 'peduli', 'perhatian', 'kasih',
    'tulus', 'ikhlas', 'sabar', 'syukur', 'terima', 'bersyukur', 'bangga', 'puas',
    'nyaman', 'tenang', 'damai', 'rukun', 'harmonis', 'sejahtera', 'makmur', 'subur',
    'berkah', 'rahmat', 'nikmat', 'lezat', 'enak', 'segar', 'ringan', 'mudah', 'lancar',
    'cepat', 'tanggap', 'sigap', 'cekatan', 'cakap', 'kompeten', 'ahli', 'profesional',
    'berkualitas', 'bermutu', 'terbaik', 'prima', 'unggulan', 'andalan', 'terpercaya',
    'handal', 'andal', 'beken', 'masyhur', 'tenar', 'populer', 'favorit', 'idola',
    'pahlawan', 'teladan', 'contoh', 'inspirasi', 'motivasi', 'dorongan', 'dukungan',
    'bantuan', 'santunan', 'sumbangan', 'donasi', 'manfaat', 'guna', 'faedah',
    'penting', 'krusial', 'vital', 'esensial', 'mendasar', 'fundamental', 'pokok',
    'utama', 'prioritas', 'strategis', 'progres', 'kemajuan', 'perbaikan', 'peningkatan',
    'pembangunan', 'pertumbuhan', 'perkembangan', 'perubahan', 'reformasi', 'inovasi',
    'terobosan', 'solusi', 'jawaban', 'resep', 'kunci', 'sukses', 'keberhasilan',
    'prestasi', 'pencapaian', 'raihan', 'hasil', 'buah', 'output', 'produk',
    'layak', 'pantas', 'wajar', 'adil', 'merata', 'setara', 'sama', 'ekuiti',
    'obat', 'pengobatan', 'vaksin', 'imunisasi', 'gizi', 'nutrisi', 'makanan',
    'bergizi', 'seimbang', 'vital', 'esensial', 'sembuh', 'pulih', 'sehat',
    'cerah', 'cemerlang', 'gilang', 'gemilang', 'sinar', 'cahaya', 'terang',
    'legawa', 'lapang', 'lapangdada', 'murah', 'dermawan', 'pemurah',
    'pujian', 'apresiasi', 'penghargaan', 'respek', 'hormat', 'takzim',
    'taat', 'patuh', 'tunduk', 'santun', 'sopan', 'krama', 'adab', 'etika',
    'jujur', 'lurus', 'tulus', 'terbuka', 'transparan', 'akuntabel',
    'bijak', 'arief', 'filosofis', 'sastra', 'budaya', 'seni', 'estetika',
    'anggun', 'gagah', 'perkasa', 'sakti', 'kuat', 'perwira',
    'bersahabat', 'sahabat', 'teman', 'kawan', 'rekan', 'mitra',
    'kemakmuran', 'kesejahteraan', 'kemajuan', 'kebahagiaan',
    'pemerataan', 'keadilan', 'kebenaran', 'kedamaian', 'ketertiban',
    'kepatuhan', 'kelancaran', 'keberhasilan', 'keunggulan',
    'terima kasih', 'makasih', 'matur', 'nuhun', 'trimakasih',
    'merdeka', 'sosialisasi', 'sosialisasikan', 'sosialisasi',
    'santri', 'pesantren', 'ngaji', 'mengaji', 'quran', 'islami',
    'berkah', 'barokah', 'rahmat', 'karunia', 'anugerah', 'nikmat',
    'subur', 'makmur', 'sejahtera', 'tentram', 'ayem', 'sentosa',
    'rejeki', 'rezeki', 'rizki', 'beruntung', 'bernasib',
    'wartawan', 'jurnalis', 'liputan', 'sorot', 'ulas', 'resensi',
    'pocket', 'dompet', 'ekonomi', 'keuangan', 'anggaran', 'dana',
    'sejahtera', 'makmur', 'adil', 'layak', 'pantas', 'cocok',
    'pandai', 'pintar', 'cerdas', 'brilian', 'jenius',
    'selamat', 'sukses', 'sukes', 'berjaya', 'jaya',
    'lindung', 'lindungan', 'perlindungan', 'amankan', 'pengamanan',
    'ciptakan', 'karya', 'kreasi', 'daya', 'potensi', 'peluang',
    'bela', 'pembelaan', 'kukuh', 'kokoh', 'solid', 'kompak',
    'siap', 'persiapan', 'kesiapan', 'siaga',
    'bantu', 'bantuan', 'uluran', 'uluran tangan', 'gerakan',
    'gotong royong', 'gotongroyong', 'kerjasama', 'kolaborasi',
    'tuntas', 'beres', 'kelar', 'rampung', 'selesai',
    'lulus', 'tembus', 'tembus', 'terobos', 'tembus',
    'bangkit', 'pulih', 'recovery', 'rehabilitasi', 'rekonstruksi',
    'dedikasi', 'pengabdian', 'bhakti', 'khidmat', 'layanan',
    'sentuh', 'jangkau', 'gapai', 'capai', 'raih', 'meraih',
    'memperbaiki', 'membenahi', 'membetulkan', 'mengoreksi',
    'meningkatkan', 'memajukan', 'mengembangkan', 'memperkuat',
    'mencerdaskan', 'menyejahterakan', 'memberdayakan',
    'melayani', 'mengabdi', 'berkorban', 'berjuang', 'berjasa',
    'ide', 'gagasan', 'konsep', 'wacana', 'rencana', 'program',
    'harapan', 'cita', 'cita-cita', 'impian', 'angan', 'aspek',
    'mimpi', 'target', 'tujuan', 'sasaran', 'visi', 'misi',
    'potensial', 'prospektif', 'cerah', 'baik', 'indah',
    'kebijakan', 'keputusan', 'ketetapan', 'kesepakatan', 'konsensus',
}

inset_neg = {
    'buruk', 'jelek', 'payah', 'bodoh', 'tolol', 'bego', 'dungu', 'bebal',
    'goblok', 'idiot', 'sinting', 'edan', 'gila', 'waras', 'tidak waras',
    'korupsi', 'koruptor', 'curang', 'licik', 'busuk', 'bejat', 'cabul',
    'jahat', 'kejam', 'bengis', 'sadis', 'biadab', 'barbar', 'brutal',
    'kotor', 'najis', 'hina', 'rendah', 'martabat', 'hancur', 'rusak',
    'bobrok', 'morat-marit', 'kacau', 'semrawut', 'amburadul', 'tidak karuan',
    'susah', 'sulit', 'sukar', 'payah', 'berat', 'beban', 'menderita',
    'sedih', 'duka', 'nestapa', 'prihatin', 'kecewa', 'frustrasi', 'putus asa',
    'takut', 'cemas', 'gelisah', 'resah', 'was-was', 'khawatir', 'risau',
    'marah', 'geram', 'berang', 'murka', 'naik pitam', 'emosi', 'naik darah',
    'benci', 'dendam', 'kesal', 'sebel', 'jengkel', 'gregetan', 'gemas',
    'sial', 'celaka', 'malang', 'tragis', 'misfortune', 'bernapas',
    'gagal', 'cacat', 'cela', 'aib', 'nodah', 'dosa', 'berdosa',
    'salah', 'khilaf', 'keliru', 'nyasar', 'sesat', 'menyimpang', 'melenceng',
    'rugi', 'bangkrut', 'pailit', 'morat', 'gulung tikar', 'merugi',
    'ancam', 'ancaman', 'bahaya', 'ngeri', 'seram', 'mengerikan', 'menakutkan',
    'bencana', 'petaka', 'malapetaka', 'musibah', 'tragedi', 'bala', 'fitnah',
    'krisis', 'darurat', 'genting', 'kritis', 'rawan', 'darurat',
    'konflik', 'pertikaian', 'perselisihan', 'perpecahan', 'permusuhan',
    'perang', 'perkelahian', 'tawuran', 'bentrokan', 'kerusuhan', 'demonstrasi',
    'mogok', 'boikot', 'protes', 'menggugat', 'menentang', 'menolak',
    'demo', 'demonstran', 'anarkis', 'kekerasan', 'rudapaksa', 'perkosa',
    'bunuh', 'membunuh', 'pembunuhan', 'tewas', 'terbunuh', 'korbang',
    'penjajah', 'penindas', 'tirani', 'diktator', 'otoriter', 'represif',
    'sewenang-wenang', 'semena-mena', 'zalim', 'aniaya', 'lalim', 'kejam',
    'bohong', 'dusta', 'tipu', 'muslihat', 'akal bulus', 'licik', 'curang',
    'manipulasi', 'mark-up', 'markdown', 'penggelapan', 'penyelewengan',
    'nyimpang', 'melenceng', 'nyasar', 'meleset', 'salah sasaran',
    'cemooh', 'ejek', 'hina', 'hinaan', 'cacian', 'makian', 'umpatan',
    'kata-kata kotor', 'kasar', 'kasar', 'brutal', 'biadab',
    'tumpul', 'lemah', 'lunglai', 'lesu', 'loyo', 'mepet', 'dekat',
    'mati', 'maut', 'kematian', 'jenazah', 'mayat', 'kubur', 'pusara',
    'sakit', 'penyakit', 'wabah', 'epidemi', 'pandemi', 'virus', 'bakteri',
    'demam', 'panas', 'dingin', 'batuk', 'pilek', 'flu', 'covid',
    'luka', 'cedera', 'trauma', 'sakti', 'nyeri', 'perih', 'pedih',
    'lapar', 'haus', 'kekurangan', 'kemiskinan', 'kefakiran', 'kepapaan',
    'pengangguran', 'pemutusan', 'PHK', 'dipecat', 'diberhentikan',
    'tindas', 'penindasan', 'perbudakan', 'eksploitasi', 'perampasan',
    'rampas', 'rampok', 'perampok', 'begal', 'begal', 'copet', 'maling',
    'curi', 'pencuri', 'pencurian', 'klitih', 'preman', 'premanisme',
    'narkoba', 'narkotika', 'psikotropika', 'obat terlarang', 'miras',
    'minuman keras', 'judi', 'togel', 'slot', 'online gambling',
    'korup', 'korupsi', 'gratifikasi', 'suap', 'nyogok', 'sogok',
    'nepotisme', 'kolusi', 'KKN', 'markus', 'mafia',
    'polusi', 'cemar', 'pencemaran', 'limbah', 'sampah', 'kotoran',
    'banjir', 'longsor', 'gempa', 'tsunami', 'angin topan', 'puting beliung',
    'kekeringan', 'paceklik', 'gagal panen', 'kelaparan',
    'sengketa', 'gugat', 'tuntutan', 'kasus', 'hukum', 'pidana', 'kriminal',
    'penjara', 'kurungan', 'sel', 'narapidana', 'napi', 'hukuman',
    'denda', 'tilang', 'pelanggaran', 'melanggar', 'melawan hukum',
    'serobot', 'serbu', 'invasi', 'agresi', 'intimidasi', 'teror',
    'terorisme', 'radikalisme', 'ekstremisme', 'separatisme',
    'makelar', 'calo', 'perantara', 'tukang', 'spekulan',
    'dampak', 'efek', 'akibat', 'resiko', 'risk', 'konsekuensi',
    'masalah', 'problem', 'kendala', 'hambatan', 'rintangan', 'kesusahan',
    'kesulitan', 'kesukaran', 'kerumitan', 'keruwetan', 'kekacauan',
    'ketidakadilan', 'ketidakmerataan', 'kesenjangan', 'jurang', 'gap',
    'hutang', 'utang', 'kredit', 'cicilan', 'angsuran', 'tunggakan',
    'macet', 'kemandetan', 'tersumbat', 'buntu', 'deadlock',
    'turun', 'penurunan', 'merosot', 'anjlok', 'ambles', 'terjun',
    'melemah', 'melambat', 'stagnan', 'mandek', 'berhenti',
    'keterbatasan', 'kekurangan', 'kelemahan', 'cacat', 'defisiensi',
    'kurang', 'minim', 'sedikit', 'terbatas', 'pas-pasan',
    'boros', 'pemborosan', 'mubazir', 'sia-sia', 'percuma', 'cuma-cuma',
    'tidak', 'bukan', 'tak', 'tiada', 'jangan', 'larang',
    'tolak', 'menolak', 'penolakan', 'keberatan', 'tidak setuju',
    'anti', 'menentang', 'lawan', 'berlawanan', 'bertentangan',
    'protes', 'kecam', 'mengutuk', 'mengutuk', 'menyayangkan',
    'kritik', 'kritik pedas', 'mengritik', 'mengkritisi',
    'sesal', 'menyesal', 'penyesalan', 'nyesel',
    'keluhan', 'komplain', 'mengeluh', 'gerutu', 'gerutui',
    'sendu', 'lara', 'sengsara', 'sengsarakan', 'sengsaranya',
    'lelah', 'capek', 'letih', 'penat', 'lesu', 'loyo', 'lemas',
    'jenuh', 'bosan', 'bete', 'ngambek', 'cemberut', 'masam',
    'galau', 'bimbang', 'ragu', 'mamang', 'bingung', 'pusing',
    'stress', 'stres', 'depresi', 'gelisah', 'cemas', 'panik',
    'skandal', 'kasus', 'isu', 'gosip', 'fitnah', 'hoax', 'bohong',
    'provokasi', 'provokatif', 'adu domba', 'pecah belah',
    'retak', 'pecah', 'patah', 'sobek', 'robek', 'bocor',
    'ambruk', 'runtuh', 'rubuh', 'roboh', 'tumbang', 'tumbang',
    'perih', 'nyeri', 'lara', 'pedih', 'perit', 'senggama',
    'jerit', 'pekik', 'teriak', 'raung', 'tangis', 'nangis',
    'cemburu', 'dengki', 'iri', 'hasud', 'khianat', 'khianati',
    'munafik', 'pura-pura', 'sandiwara', 'akting', 'bohong',
    'manja', 'cengeng', 'rewel', 'cerewet', 'bawel', 'nyebelin',
    'ganggu', 'pengganggu', 'usil', 'jahil', 'nakal',
    'kumuh', 'jorok', 'kotor', 'dekil', 'lusuh', 'buruk',
    'basi', 'tengik', 'apek', 'lemau', 'busuk', 'bangkai',
    'retas', 'bobol', 'bajak', 'hacking', 'carding', 'phishing',
    'sampah', 'sampah masyarakat', 'preman', 'begal', 'copet',
    'setan', 'iblis', 'iblis', 'neraka', 'siksaan', 'azab',
}

def label_sentiment(text):
    words = text.lower().split()
    score = 0
    for w in words:
        if w in inset_pos:
            score += 1
        if w in inset_neg:
            score -= 1
    if score > 0:
        return 'positif'
    elif score < 0:
        return 'negatif'
    else:
        return 'netral'

df_clean['sentimen'] = df_clean['text_clean'].apply(label_sentiment)
print(f"  Label distribution:\n{df_clean['sentimen'].value_counts().to_string()}")

# =====================
# 6. VISUALISASI DISTRIBUSI LABEL
# =====================
print("\n[6] Visualizing label distribution...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = {'positif': '#2ecc71', 'negatif': '#e74c3c', 'netral': '#95a5a6'}
label_counts = df_clean['sentimen'].value_counts()
bars = axes[0].bar(label_counts.index, label_counts.values,
                   color=[colors.get(l, '#3498db') for l in label_counts.index])
axes[0].set_title('Distribusi Sentimen Tweet MBG', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Sentimen')
axes[0].set_ylabel('Jumlah Tweet')
for bar, val in zip(bars, label_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(val), ha='center', fontweight='bold')

# Pie chart
axes[1].pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%',
           colors=[colors.get(l, '#3498db') for l in label_counts.index],
           startangle=90, textprops={'fontsize': 12})
axes[1].set_title('Proporsi Sentimen', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('distribusi_sentimen.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: distribusi_sentimen.png")

# =====================
# 7. FEATURE EXTRACTION (TF-IDF)
# =====================
print("\n[7] TF-IDF Vectorization...")
tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
X = tfidf.fit_transform(df_clean['text_clean'])
y = df_clean['sentimen'].map({'positif': 0, 'netral': 1, 'negatif': 2})
print(f"  Feature matrix: {X.shape}")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# =====================
# 8. TRAINING + 9. EVALUATION
# =====================
print("\n[8-9] Training & Evaluation...")

models = {
    'Naive Bayes': MultinomialNB(),
    'SVM (Linear)': SVC(kernel='linear', probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes_flat = axes.flatten()

for idx, (name, model) in enumerate(models.items()):
    print(f"\n  --- {name} ---")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)

    # Try ROC-AUC if probability available
    try:
        y_proba = model.predict_proba(X_test)
        roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
    except:
        roc_auc = 0

    results.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'Precision (macro)': round(prec, 4),
        'Recall (macro)': round(rec, 4),
        'F1-Score (macro)': round(f1, 4),
        'ROC-AUC': round(roc_auc, 4)
    })

    print(f"    Accuracy: {acc:.4f}")
    print(f"    F1-Score: {f1:.4f}")
    print(f"    ROC-AUC:  {roc_auc:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Positif', 'Netral', 'Negatif'],
                yticklabels=['Positif', 'Netral', 'Negatif'],
                ax=axes_flat[idx])
    axes_flat[idx].set_title(f'{name}\nAccuracy: {acc:.2%}', fontweight='bold')
    axes_flat[idx].set_xlabel('Predicted')
    axes_flat[idx].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('confusion_matrix_all.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved: confusion_matrix_all.png")

# Results comparison table
df_results = pd.DataFrame(results)
print("\n  === PERBANDINGAN MODEL ===")
print(df_results.to_string(index=False))
df_results.to_csv('perbandingan_model.csv', index=False)
print("  Saved: perbandingan_model.csv")

# =====================
# 10. WORDCLOUD per kelas
# =====================
print("\n[10] Wordcloud per sentimen...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
sentimen_labels = ['positif', 'netral', 'negatif']
colors_wc = ['Greens', 'Greys', 'Reds']

for i, (sent, cmap) in enumerate(zip(sentimen_labels, colors_wc)):
    text = ' '.join(df_clean[df_clean['sentimen'] == sent]['text_clean'])
    if text.strip():
        wc = WordCloud(width=800, height=400, background_color='white',
                      colormap=cmap, max_words=100).generate(text)
        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(f'Sentimen {sent.capitalize()}', fontsize=14, fontweight='bold')
        axes[i].axis('off')
    else:
        axes[i].text(0.5, 0.5, 'No data', ha='center', va='center')
        axes[i].axis('off')

plt.tight_layout()
plt.savefig('wordcloud_per_sentimen.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: wordcloud_per_sentimen.png")

# =====================
# SAVE LABELED DATASET
# =====================
print("\n[Save] Saving labeled dataset...")
output_cols = ['full_text', 'text_clean', 'sentimen', 'created_at',
               'favorite_count', 'retweet_count', 'reply_count', 'lang', 'location']
df_out = df_clean[[c for c in output_cols if c in df_clean.columns]]
df_out.to_csv('DatasetMBG_labeled.csv', index=False)
print(f"  Saved: DatasetMBG_labeled.csv ({len(df_out)} rows)")

# =====================
# SUMMARY
# =====================
print("\n" + "=" * 50)
print("PIPELINE COMPLETE!")
print("=" * 50)
print(f"\nOutput files in {BASE}:")
for f in ['DatasetMBG_labeled.csv', 'distribusi_sentimen.png',
          'confusion_matrix_all.png', 'wordcloud_per_sentimen.png', 'perbandingan_model.csv']:
    fp = os.path.join(BASE, f)
    if os.path.exists(fp):
        print(f"  ✅ {f}")
    else:
        print(f"  ❌ {f}")

print("\nBest model based on F1-Score:")
best = max(results, key=lambda x: x['F1-Score (macro)'])
print(f"  🏆 {best['Model']}: F1={best['F1-Score (macro)']:.4f}, Acc={best['Accuracy']:.4f}")
