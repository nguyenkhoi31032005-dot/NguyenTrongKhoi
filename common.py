"""Hàm dùng chung – phát hiện văn bản do AI tạo ra trên bộ dữ liệu Kaggle DAIGT V2 (tiếng Anh)."""
import os, re, json, unicodedata, random
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

import sys, glob
try:                                   # để in được tiếng Việt trên cửa sổ dòng lệnh Windows
    sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, 'results') + os.sep      # nơi lưu kết quả (.json, .pkl)
FIGS_DIR = os.path.join(HERE, 'figs') + os.sep            # nơi lưu hình (.png)
os.makedirs(RESULTS_DIR, exist_ok=True); os.makedirs(FIGS_DIR, exist_ok=True)
QUICK = os.environ.get('NHANH') == '1'                    # chế độ chạy thử nhanh


def find_csv():
    """Tìm tệp train_v2_drcat_02.csv trong thư mục data/ (kể cả thư mục con sau khi giải nén)."""
    if os.environ.get('DAIGT_CSV'):
        return os.environ['DAIGT_CSV']
    hits = glob.glob(os.path.join(HERE, 'data', '**', 'train_v2_drcat_02.csv'), recursive=True)
    if not hits:
        print('LỖI: Không tìm thấy data/train_v2_drcat_02.csv.\n'
              'Hãy tải bộ dữ liệu DAIGT V2 từ Kaggle, giải nén và đặt tệp train_v2_drcat_02.csv '
              'vào thư mục data/ (xem HUONG_DAN.txt, Bước 4).')
        sys.exit(1)
    return hits[0]


DATA_CSV = find_csv()
SEED = 42
MAX_WORDS = 200

# Gom các nguồn (cột "source") thành họ mô hình sinh
FAMILY = {
    'persuade_corpus': 'Người viết', 'train_essays': 'Người viết',
    'chat_gpt_moth': 'ChatGPT', 'radekgpt4': 'GPT-4',
    'llama2_chat': 'Llama-2', 'NousResearch/Llama-2-7b-chat-hf': 'Llama-2', 'llama_70b_v1': 'Llama-2',
    'mistral7binstruct_v1': 'Mistral', 'mistral7binstruct_v2': 'Mistral', 'mistralai/Mistral-7B-Instruct-v0.1': 'Mistral',
    'kingki19_palm': 'PaLM', 'palm-text-bison1': 'PaLM',
    'falcon_180b_v1': 'Falcon-180B', 'darragh_claude_v6': 'Claude', 'darragh_claude_v7': 'Claude',
    'cohere-command': 'Cohere', 'radek_500': 'Không rõ',
}

# ---------- Làm sạch dữ liệu (xóa các "dấu vết" không liên quan tới văn phong) ----------
ANON = re.compile(r'\b(?:Generic_\w+|[A-Z]+_NAME|PROPER_NAME|STUDENT_NAME|TEACHER_NAME|LOCATION_NAME|RELATIVE_NAME)\b')
BRACKET = re.compile(r'\[[^\]\n]{1,40}\]')          # ô trống kiểu [Your Name], [Principal's Name]
QUOTES = {'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', '…': '...'}


def clean(text):
    text = unicodedata.normalize('NFKC', text)
    for a, b in QUOTES.items():
        text = text.replace(a, b)
    text = text.encode('ascii', 'ignore').decode()      # bỏ ký tự lỗi mã hóa (Â, \xa0 ...)
    text = ANON.sub(' ', text)
    text = BRACKET.sub(' ', text)
    text = re.sub(r'^\s*Title:.*\n', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def truncate(text, n=MAX_WORDS):
    return ' '.join(text.split()[:n])


def load_daigt(min_words=MAX_WORDS):
    df = pd.read_csv(DATA_CSV)
    df['family'] = df['source'].map(FAMILY)
    df['clean'] = df['text'].map(clean)
    df['n_words'] = df['clean'].str.split().str.len()
    df = df[(df['n_words'] >= min_words) & (df['family'] != 'Không rõ')].copy()
    df = df[~((df['family'] == 'Người viết') & (df['label'] == 1))]      # 3 bài AI lẫn trong train_essays
    df['text200'] = df['clean'].map(truncate)
    return df.reset_index(drop=True)


# ---------- Tiền xử lý cho bộ phát hiện ----------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\d+', '0', text)
    return re.sub(r'\s+', ' ', text).strip()


def make_vectorizer(kind='char'):
    if kind == 'char':
        return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=50000,
                               sublinear_tf=True, min_df=2, preprocessor=preprocess)
    return TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=50000,
                           sublinear_tf=True, min_df=2, preprocessor=preprocess,
                           token_pattern=r"(?u)\b\w[\w']*\b")


def make_models(only=None):
    m = {
        'Naive Bayes': MultinomialNB(alpha=0.1),
        'Logistic Regression': LogisticRegression(C=10, max_iter=3000),
        'SVM (tuyến tính)': LinearSVC(C=1.0),
        'Random Forest': RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        'MLP (mạng nơ-ron)': MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True,
                                           max_iter=30, random_state=SEED),
    }
    return {k: v for k, v in m.items() if only is None or k in only}


def scores(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X)


def tpr_at_fpr(y, s, target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def evaluate(y, pred, s):
    y = np.asarray(y)
    r = dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
             recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
             cm=confusion_matrix(y, pred, labels=[0, 1]).tolist())
    if len(set(y)) == 2:
        r.update(auc=roc_auc_score(y, s), tpr_at_1fpr=tpr_at_fpr(y, s))
    return r


# ---------- Tấn công làm giả kiểu RAID (chỉ áp dụng cho văn bản AI) ----------
HOMOGLYPH = {'a': 'а', 'e': 'е', 'o': 'о', 'c': 'с', 'p': 'р', 'x': 'х', 'i': 'і'}   # Latin -> Kirin (Cyrillic)
ZWSP = '​'


def atk_homoglyph(t, rng, p=0.5):
    return ''.join(HOMOGLYPH[c] if c in HOMOGLYPH and rng.random() < p else c for c in t)


def atk_zero_width(t, rng, p=0.3):
    out = []
    for w in t.split(' '):
        if len(w) > 3 and rng.random() < p:
            i = rng.randrange(1, len(w)); w = w[:i] + ZWSP + w[i:]
        out.append(w)
    return ' '.join(out)


def atk_misspell(t, rng, p=0.1):
    out = []
    for w in t.split(' '):
        if len(w) > 3 and rng.random() < p:
            i = rng.randrange(0, len(w) - 1)
            if rng.random() < 0.5: w = w[:i] + w[i + 1] + w[i] + w[i + 2:]   # đảo 2 ký tự
            else:                  w = w[:i] + w[i + 1:]                      # xóa 1 ký tự
        out.append(w)
    return ' '.join(out)


def atk_word_delete(t, rng, p=0.2):
    kept = [w for w in t.split(' ') if rng.random() >= p]
    return ' '.join(kept) if kept else t


def atk_sentence_shuffle(t, rng):
    s = [x for x in re.split(r'(?<=[.!?])\s+', t) if x]
    rng.shuffle(s)
    return ' '.join(s)


def atk_lowercase_nopunct(t, rng):
    """Viết thường, bỏ dấu câu – kiểu 'gõ vội' của học sinh."""
    return re.sub(r'\s+', ' ', re.sub(r"[^\w\s']", ' ', t.lower())).strip()


def atk_combo(t, rng):
    return atk_sentence_shuffle(atk_word_delete(atk_misspell(t, rng), rng), rng)


ATTACKS = {
    'Đổi ký tự đồng hình (homoglyph)': atk_homoglyph,
    'Chèn ký tự độ rộng 0 (zero-width)': atk_zero_width,
    'Lỗi chính tả nhân tạo (10% số từ)': atk_misspell,
    'Xóa ngẫu nhiên 20% số từ': atk_word_delete,
    'Xáo trộn thứ tự câu': atk_sentence_shuffle,
    'Viết thường, bỏ dấu câu': atk_lowercase_nopunct,
    'Kết hợp (lỗi chính tả + xóa từ + xáo câu)': atk_combo,
}

INV_HOMO = {v: k for k, v in HOMOGLYPH.items()}


def defend_normalize(t):
    t = re.sub('[​‌‍⁠﻿]', '', t)
    return ''.join(INV_HOMO.get(c, c) for c in t)
