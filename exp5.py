"""Thực nghiệm phụ: ảnh hưởng của độ dài văn bản kiểm thử."""
import sys, json, pickle
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # để import được common.py
import numpy as np
from common import *

OUT = RESULTS_DIR
S = pickle.load(open(OUT + 'split1.pkl', 'rb'))
vec = make_vectorizer('char'); A = vec.fit_transform(S['tr'].text200)
yte = S['te'].label.values
models = {n: m.fit(A, S['tr'].label.values) for n, m in make_models(['Naive Bayes', 'Logistic Regression', 'SVM (tuyến tính)']).items()}
res = {}
for L in [25, 50, 100, 150, 200]:
    B = vec.transform([truncate(t, L) for t in S['te'].text200])
    for n, m in models.items():
        r = evaluate(yte, m.predict(B), scores(m, B)); res.setdefault(n, {})[L] = r
        print(L, n, round(r['accuracy'], 4), 'R', round(r['recall'], 4), 'FPR', round(r['cm'][0][1] / sum(r['cm'][0]), 4), 'AUC', round(r['auc'], 4), flush=True)
json.dump(res, open(OUT + 'exp5.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
