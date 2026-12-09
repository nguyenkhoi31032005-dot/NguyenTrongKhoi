"""Dùng bộ phát hiện (Logistic Regression + TF-IDF mức ký tự) để kiểm tra một văn bản tiếng Anh bất kỳ.

Cần chạy prepare.py (hoặc run_all.py) trước một lần để có results/split1.pkl.
Cách dùng:
    python du_doan.py "Đoạn văn tiếng Anh cần kiểm tra ..."
    python du_doan.py duong_dan_toi_tep.txt
"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

S = pickle.load(open(RESULTS_DIR + 'split1.pkl', 'rb'))
vec = make_vectorizer('char')
detector = LogisticRegression(C=10, max_iter=3000).fit(vec.fit_transform(S['tr'].text200), S['tr'].label.values)


def check_text(text):
    text = truncate(clean(text))                       # làm sạch và cắt 200 từ như lúc huấn luyện
    p = detector.predict_proba(vec.transform([text]))[0, 1]
    label = 'AI' if p >= 0.5 else 'Người viết'
    return f'Xác suất do AI tạo ra: {p:.2%} -> {label}   (độ dài: {len(text.split())} từ)'


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(0)
    arg = sys.argv[1]
    text = open(arg, encoding='utf8').read() if os.path.isfile(arg) else ' '.join(sys.argv[1:])
    print(check_text(text))
