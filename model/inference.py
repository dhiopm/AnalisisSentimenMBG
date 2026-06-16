# Modul inference - hanya untuk prediksi menggunakan model yang sudah di-training

import re
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, util
from keybert import KeyBERT

#Konfigurasi Model
MODEL_NAME          = "indobenchmark/indobert-large-p2"
SENTENCE_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
MODEL_DIR           = "./model/saved_model"

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

#List Isu
ISSUES = {
    "Kualitas": [
        "bagus", "buruk", "enak", "kualitas", "tidak enak", "kurang enak",
        "hambar", "basi", "fresh", "lezat",
        "rasanya enak", "rasanya hambar", "tidak layak makan",
        "overcooked", "kurang matang", "terlalu matang",
        "rasanya aneh", "standar aja", "b aja", "lumayan enak"
    ],
    "Harga": [
        "mahal", "harga", "biaya", "murah", "terjangkau",
        "pemborosan", "efisien", "kemahalan", "nggak worth it", "tidak sebanding",
        "hemat biaya", "buang-buang uang", "overbudget", "harga naik", "harga stabil"
    ],
    "Pelayanan": [
        "lama", "lambat", "antri", "pelayanan", "cepat",
        "tidak responsif", "ramah", "tidak ramah",
        "pelayanannya buruk", "pelayanannya bagus",
        "respon lama", "tidak dilayani", "cuek", "gercep", "sat set", "nunggu lama"
    ],
    "Manfaat": [
        "membantu", "berguna", "manfaat", "tidak berguna",
        "berdampak", "efektif", "tidak efektif",
        "sangat membantu", "kurang membantu",
        "tidak ada dampak", "bermanfaat banget", "sia-sia", "percuma", "nggak ngaruh"
    ],
    "Distribusi": [
        "tidak merata", "merata", "telat", "terlambat",
        "pengiriman", "distribusi", "sampai", "tidak sampai",
        "sering telat", "jarang dapat", "belum kebagian",
        "tidak kebagian", "penyaluran", "drop barang",
        "logistik", "supply", "stok habis"
    ],
    "Kebersihan": [
        "bersih", "kotor", "higienis", "tidak higienis",
        "bau", "layak", "tidak layak", "jorok", "bau tidak sedap", "amis",
        "tidak bersih", "kurang higienis", "terlihat kotor", "cukup bersih"
    ],
    "Menu": [
        "variasi", "menu", "bosan", "monoton", "pilihan", "beragam", "gizi", "nutrisi",
        "menunya itu-itu saja", "kurang variasi", "pilihan sedikit", "menu menarik",
        "menu sehat", "kurang bergizi", "tidak variatif"
    ],
    "Sasaran": [
        "tepat sasaran", "tidak tepat sasaran", "salah sasaran",
        "penerima manfaat", "data penerima", "kriteria penerima",
        "tidak layak menerima", "verifikasi penerima",
        "orang mampu menerima bantuan", "orang kaya dapat bantuan",
        "seharusnya tidak menerima bantuan", "tidak sesuai kriteria penerima",
        "salah data penerima", "orang miskin tidak dapat bantuan",
        "penerima tidak tepat", "bukan penerima yang berhak",
        "data penerima salah", "penerima fiktif"
    ],
    "Transparansi": [
        "transparan", "tidak transparan", "korupsi",
        "penyalahgunaan", "anggaran", "laporan", "tidak jelas", "kurang jelas",
        "tidak terbuka", "tertutup", "ada penyelewengan", "dana tidak jelas",
        "laporan tidak ada", "minim informasi"
    ]
}

ISSUE_PENALTY   = {"Sasaran": 0.05, "Transparansi": 0.02}
ISSUE_THRESHOLD = 0.30

# Konfigurasi Sentimen Netral
NEGATION_WORDS = [
    "tidak", "nggak", "ngga", "ga", "gak", "tak",
    "kurang", "belum", "bukan", "jangan", "tanpa"
]

# Kata tunggal ambigu → netral hanya jika TIDAK didahului kata yang mengandung negasi
NEUTRAL_STANDALONE = [
    "biasa", "standar", "ok", "oke",
    "so so", "gitu aja", "gitu doang", "gitu deh",
    "b aja", "b aj",
]

NEUTRAL_PHRASES = [
    #Variasi "biasa"
    "biasa saja", "biasa aja", "biasa-biasa saja", "biasa-biasa aja",
    "ya biasa", "biasa lah", "biasa doang", "biasa banget",

    #Variasi "tidak ada masalah / keluhan / istimewa"
    "tidak ada masalah", "gak ada masalah", "nggak ada masalah",
    "tidak ada keluhan", "gak ada keluhan", "nggak ada keluhan",
    "tidak ada yang istimewa", "gak ada yang istimewa", "nggak ada yang istimewa",
    "tidak ada istimewanya",

    #Variasi "lumayan"
    "lumayan lah", "lumayan sih", "lumayan aja", "lumayan doang",
    "lumayan bagus", "lumayan baik", "lumayan enak", "lumayan oke",
    "ya lumayan",

    #Variasi "standar"
    "standar lah", "standar sih", "standar aja", "standar doang", "ya standar",

    #Variasi "cukup"
    "cukup baik", "cukup bagus", "cukup oke", "cukup enak",
    "cukup membantu", "cukup memuaskan", "cukup lah",

    #Variasi "gitu"
    "ya gitu", "ya gitu aja", "ya gitu deh", "ya gitu lah",
    "yaa gitu", "yaah gitu", "yah gitu",
    "gitu aja", "gitu doang", "gitu deh", "gitu lah",

    #Variasi "so so" / "oke lah"
    "so so", "so-so", "soso", "so so lah", "so-so lah",
    "oke lah", "oke sih", "ok lah", "ok sih",

    #Pola double-negation (negasi + kata negatif = makna netral)
    "tidak buruk", "nggak buruk", "gak buruk",
    "tidak jelek", "nggak jelek", "gak jelek",
    "tidak parah", "nggak parah", "gak parah",
    "tidak terlalu buruk", "tidak terlalu jelek", "tidak terlalu parah",
    "tidak terlalu mengecewakan", "tidak begitu buruk", "tidak begitu jelek",
    "tidak mengecewakan", "nggak mengecewakan", "gak mengecewakan",
    "tidak terlalu enak tapi tidak terlalu buruk",
    "tidak terlalu enak tapi tidak terlalu buruk juga",
    "tidak enak tapi tidak buruk juga",
    "tidak bagus tapi tidak jelek juga",
    "tidak terlalu bagus tapi tidak terlalu buruk",
    "tidak terlalu baik tapi tidak terlalu jelek",
    "tidak terlalu memuaskan tapi tidak mengecewakan",

    #Frasa dua sisi berlawanan (positif + negatif = netral)
    "ada plus minusnya", "ada kelebihan dan kekurangan",
    "ada bagusnya ada jeleknya", "ada enaknya ada nggak enaknya",
    "kadang bagus kadang tidak", "kadang enak kadang tidak",
    "tidak terlalu bagus tidak terlalu buruk",

    #Lainnya
    "middle", "netral", "sedang-sedang saja", "sedang saja",
    "tidak memuaskan tidak juga mengecewakan",
    "tidak jelek tidak juga bagus",
    "enak kok",
    "lumayan kok",
    "cukup lah ya",
    "ya oke lah",
    "masih mending",
    "not bad",
    "biasa aja sih",
]

#Konfigurasi Untuk Classify Sentiment
SEMI_NEUTRAL = ["standar", "biasa"]
POSITIVE_STRONG = ["banget", "sekali", "sangat", "mantap", "puas", "luar biasa", "terbaik"]
CONFIDENCE_THRESHOLD = 0.55
NEUTRAL_MIN_PROB = 0.25
NEUTRAL_MARGIN   = 0.20

#List Rekomendasi
RECOMMENDATIONS = {
    "negative": {
        "Kualitas":     "Disarankan untuk meningkatkan kualitas makanan, termasuk rasa, kesegaran, dan standar penyajian agar lebih layak dikonsumsi.",
        "Harga":        "Perlu dilakukan evaluasi anggaran dan efisiensi biaya agar program tetap berkelanjutan dan tidak membebani keuangan negara.",
        "Pelayanan":    "Perlu dilakukan peningkatan kualitas pelayanan, termasuk kecepatan distribusi dan sikap petugas di lapangan.",
        "Manfaat":      "Perlu dilakukan evaluasi dampak program serta peningkatan efektivitas agar manfaat dapat dirasakan secara nyata oleh penerima.",
        "Distribusi":   "Perlu dilakukan perbaikan sistem distribusi agar makanan dapat tersalurkan tepat waktu dan merata ke seluruh penerima.",
        "Kebersihan":   "Perlu dilakukan pengawasan ketat terhadap kebersihan dan higienitas makanan untuk menjamin keamanan konsumsi.",
        "Menu":         "Perlu dilakukan perbaikan variasi dan kandungan gizi menu agar tidak monoton dan tetap memenuhi kebutuhan nutrisi.",
        "Sasaran":      "Perlu dilakukan validasi ulang data penerima agar program tepat sasaran dan tidak terjadi kesalahan distribusi.",
        "Transparansi": "Perlu dilakukan peningkatan transparansi dalam pengelolaan anggaran dan pelaporan program untuk mencegah penyalahgunaan.",
        "Umum":         "Perlu dilakukan evaluasi menyeluruh terhadap pelaksanaan program MBG.",
        "_default":     "Perlu dilakukan evaluasi menyeluruh terhadap pelaksanaan program MBG.",
    },
    "neutral": {
        "Kualitas":     "Perlu dilakukan peningkatan bertahap pada kualitas makanan agar lebih konsisten.",
        "Harga":        "Perlu dilakukan monitoring efisiensi biaya untuk memastikan penggunaan anggaran tetap optimal.",
        "Pelayanan":    "Perlu dilakukan peningkatan standar pelayanan agar lebih konsisten di setiap lokasi.",
        "Manfaat":      "Perlu dilakukan sosialisasi lebih lanjut agar masyarakat memahami manfaat program secara maksimal.",
        "Distribusi":   "Perlu dilakukan optimalisasi sistem distribusi untuk meningkatkan ketepatan waktu dan pemerataan.",
        "Kebersihan":   "Perlu dilakukan peningkatan standar kebersihan agar kualitas tetap terjaga.",
        "Menu":         "Perlu dilakukan pengembangan variasi menu agar lebih menarik dan tidak membosankan.",
        "Sasaran":      "Perlu dilakukan evaluasi berkala untuk memastikan program tetap tepat sasaran.",
        "Transparansi": "Perlu dilakukan peningkatan akses informasi terkait pelaksanaan program.",
        "Umum":         "Perlu dilakukan peningkatan sosialisasi dan evaluasi berkala terhadap program MBG.",
        "_default":     "Perlu dilakukan peningkatan sosialisasi dan evaluasi berkala terhadap program MBG.",
    },
    "positive": {
        "Kualitas":     "Kualitas makanan sudah baik dan perlu dipertahankan serta terus ditingkatkan.",
        "Harga":        "Pengelolaan anggaran sudah baik dan perlu dipertahankan untuk menjaga keberlanjutan program.",
        "Pelayanan":    "Pelayanan sudah berjalan dengan baik dan perlu dipertahankan konsistensinya.",
        "Manfaat":      "Program memberikan manfaat yang baik dan perlu terus dikembangkan agar dampaknya lebih luas.",
        "Distribusi":   "Distribusi sudah berjalan dengan baik dan perlu dipertahankan serta dioptimalkan.",
        "Kebersihan":   "Standar kebersihan sudah baik dan perlu dipertahankan.",
        "Menu":         "Variasi dan kualitas menu sudah baik dan dapat terus dikembangkan.",
        "Sasaran":      "Program sudah tepat sasaran dan perlu dipertahankan akurasinya.",
        "Transparansi": "Transparansi program sudah baik dan perlu dipertahankan untuk menjaga kepercayaan publik.",
        "Umum":         "Program sudah berjalan dengan baik dan perlu dipertahankan serta ditingkatkan kualitasnya.",
        "_default":     "Program sudah berjalan dengan baik dan perlu dipertahankan serta ditingkatkan kualitasnya.",
    }
}

#Load Model
def normalize_text(text: str) -> str:
   #Normalisasi untuk rule matching
    text = text.lower()
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)       # huruf berulang → maks 2
    text = re.sub(r'[^a-z0-9\s\-]', '', text)         # hapus simbol KECUALI tanda hubung
    text = re.sub(r'\s+', ' ', text).strip()           # normalisasi spasi
    return text


def load_classifier(model_dir: str = MODEL_DIR):
    """Load IndoBERT tokenizer & model dari direktori hasil fine-tune."""
    import os
    source = model_dir if os.path.isdir(model_dir) else MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=3)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

#Load KeyBERT
def load_keybert():
    return KeyBERT()

#Load Sentence Transformer
def load_sentence_transformer():
    return SentenceTransformer(SENTENCE_MODEL_NAME)

#mengecek apakah ada kata negasi
def _has_negation_before(tokens: list[str], word: str) -> bool:
    for i, token in enumerate(tokens):
        if token == word:
            window = tokens[max(0, i - 2):i]
            if any(neg in window for neg in NEGATION_WORDS):
                return True
    return False


def _rule_base_adjusment(text: str) -> tuple[bool, str]:
    """
    Urutan prioritas :
      P1 — Exact phrase match dari NEUTRAL_PHRASES       
      P2 — Semi-neutral modifier tanpa POSITIVE_STRONG
      P3 — Standalone neutral word tanpa kata yang mengandung negasi di depannya
    """
    normalized = normalize_text(text)
    tokens = normalized.split()

    #P1: Exact phrase match
    for phrase in sorted(NEUTRAL_PHRASES, key=len, reverse=True):
        if phrase in normalized:
            return True, f"phrase_match: '{phrase}'"

    #P2: Semi-neutral modifier + tidak ada amplifier kuat
    # "lumayan enak" → "lumayan"  SEMI_NEUTRAL, "enak"  POSITIVE_STRONG → NETRAL ✓
    # "lumayan enak banget" → "banget"  POSITIVE_STRONG → POSITIF ✓
    matched_semi = next((w for w in SEMI_NEUTRAL if w in tokens), None)
    if matched_semi:
        has_amplifier = any(amp in tokens for amp in POSITIVE_STRONG)
        if not has_amplifier:
            return True, f"semi_neutral: '{matched_semi}' tanpa amplifier"

    #P3: Standalone neutral word tanpa negasi
    for word in NEUTRAL_STANDALONE:
        word_tokens = word.split()
        if len(word_tokens) > 1:
            if word in normalized and not _has_negation_before(tokens, word_tokens[0]):
                return True, f"standalone_phrase: '{word}'"
        else:
            if word in tokens and not _has_negation_before(tokens, word):
                return True, f"standalone_word: '{word}'"

    return False, ""

#Fungsi Classify Sentiment
def classify_sentiment(text: str, tokenizer, model, device) -> tuple[str, dict]:
    """
    Klasifikasi sentimen 3 lapis:
    Lapis 1 — Rule-based (PERTAMA, sebelum model):
              Frasa/kata netral eksplisit → langsung neutral,
              tidak peduli seberapa confident model ke kelas lain.
    Lapis 2 — Confidence threshold:
              Prob tertinggi < CONFIDENCE_THRESHOLD → model tidak yakin → neutral.
    Lapis 3 — Soft neutral rescue:
              prob_neutral >= NEUTRAL_MIN_PROB DAN selisih < NEUTRAL_MARGIN → neutral.
    """
    #Lapis 1: Rule-based hard override
    is_neutral, rule_reason = _rule_base_adjusment(text)

    if is_neutral:
        # Jalankan model untuk mendapat distribusi confidence
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           padding=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1).squeeze().cpu().numpy()

        prob_neg = float(probs[0])
        prob_neu = float(probs[1])
        prob_pos = float(probs[2])

        # Saat rule override aktif, paksa prob_neutral menjadi yang tertinggi.
        # Geser selisih dari pemenang model ke neutral — total tetap ~1.0.
        top_model_prob = max(prob_neg, prob_pos)
        if top_model_prob > prob_neu:
            gap = top_model_prob - prob_neu + 0.01  # +0.01 agar neutral pasti tertinggi
            if prob_pos >= prob_neg:
                prob_pos = max(0.0, prob_pos - gap)
            else:
                prob_neg = max(0.0, prob_neg - gap)
            prob_neu = min(1.0, prob_neu + gap)

        confidence = {
            "negative": round(prob_neg, 4),
            "neutral":  round(prob_neu, 4),
            "positive": round(prob_pos, 4),
        }
        return "neutral", confidence

    #Jalankan model untuk kasus non-rule
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       padding=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)

    probs        = torch.softmax(outputs.logits, dim=-1).squeeze().cpu().numpy()
    prob_neg     = float(probs[0])
    prob_neu     = float(probs[1])
    prob_pos     = float(probs[2])
    predicted_id = int(np.argmax(probs))

    #Lapis 2: Confidence rendah → neutral
    if probs[predicted_id] < CONFIDENCE_THRESHOLD:
        label = "neutral"

    #Lapis 3: Prob neutral hampir menyamai max(confidence) → neutral
    elif prob_neu >= NEUTRAL_MIN_PROB and (probs[predicted_id] - prob_neu) < NEUTRAL_MARGIN:
        label = "neutral"

    else:
        label = LABEL_MAP[predicted_id]

    confidence = {
        "negative": prob_neg,
        "neutral":  prob_neu,
        "positive": prob_pos,
    }
    return label, confidence

#Fungsi Ekstrak Keyword
def extract_keywords(text: str, kw_model: KeyBERT, top_n: int = 5) -> list[str]:
    keywords = kw_model.extract_keywords(
        text,
        keyphrase_ngram_range=(1, 2),
        stop_words=None,
        top_n=top_n,
    )
    return [kw[0] for kw in keywords]


def _keyword_boost(text: str) -> dict[str, float]:
    """Bonus skor berdasarkan exact-match keyword di teks (max +0.30 per isu)."""
    text_lower = normalize_text(text)
    boost = {issue: 0.0 for issue in ISSUES}
    for issue, keywords in ISSUES.items():
        for kw in keywords:
            if kw.lower() in text_lower:
                boost[issue] = min(boost[issue] + 0.15, 0.30)
    return boost

#Fungsi detect isu
def detect_issue(text: str, embed_model: SentenceTransformer) -> tuple[str, float, list]:
    """Deteksi isu dengan semantic similarity + exact-match boost + penalty."""
    text_emb     = embed_model.encode(text, convert_to_tensor=True)
    boost        = _keyword_boost(text)
    issue_scores = {}

    for issue, keywords in ISSUES.items():
        kw_embs   = embed_model.encode(keywords, convert_to_tensor=True)
        scores    = util.cos_sim(text_emb, kw_embs).squeeze(0)
        raw_score = float(scores.max().item())
        penalty   = ISSUE_PENALTY.get(issue, 0.0)
        issue_scores[issue] = raw_score - penalty + boost[issue]

    sorted_issues = sorted(issue_scores.items(), key=lambda x: x[1], reverse=True)

    top_issues = [
        {"issue": isu, "score": round(skor, 4)}
        for isu, skor in sorted_issues[:3]
    ]

    if sorted_issues and sorted_issues[0][1] >= ISSUE_THRESHOLD:
        best_issue = sorted_issues[0][0]
        best_score = round(sorted_issues[0][1], 4)
    else:
        best_issue = "Umum"
        best_score = round(sorted_issues[0][1], 4) if sorted_issues else 0.0

    return best_issue, best_score, top_issues

#Fungsi Rekomendasi
def get_recommendation(sentiment: str, issue: str) -> str:
    pool = RECOMMENDATIONS.get(sentiment, {})
    return pool.get(issue, pool.get("_default", "Tidak ada rekomendasi tersedia."))


def analyze(
    text: str,
    tokenizer,
    model,
    device,
    kw_model: KeyBERT,
    embed_model: SentenceTransformer,
) -> dict:
    sentiment, confidence = classify_sentiment(text, tokenizer, model, device)
    keywords                            = extract_keywords(text, kw_model)
    issue, issue_score, top_issues      = detect_issue(text, embed_model)
    recommendation                      = get_recommendation(sentiment, issue)

    return {
        "input":          text,
        "sentiment":      sentiment,
        "confidence":     confidence,
        "keywords":       keywords,
        "issue":          issue,
        "issue_score":    issue_score,
        "top_issues":     top_issues,
        "recommendation": recommendation,
    }