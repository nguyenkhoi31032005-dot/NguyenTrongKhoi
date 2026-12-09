"""Thực nghiệm 3 (bổ sung): so sánh độ bền của TF-IDF mức từ và mức ký tự (Logistic Regression),
và tấn công đồng hình ở các mức 25%, 50%, 100%."""
import sys, json, pickle, random
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # để import được common.py
import numpy as np
from common import *

OUT = RESULTS_DIR
S = pickle.load(open(OUT + 'split1.pkl', 'rb'))
tr, te = S['tr'], S['te']; y = te.label.values
res = {}
for kind in ['word', 'char']:
    v = make_vectorizer(kind); A = v.fit_transform(tr.text200)
    m = LogisticRegression(C=10, max_iter=3000).fit(A, tr.label.values)
    r = {'Không tấn công': float(m.predict(v.transform(te.text200))[y == 1].mean())}
    rn = dict(r)
    for i, (an, fn) in enumerate(ATTACKS.items()):
        rng = random.Random(100 + i); T = [fn(t, rng) if l == 1 else t for t, l in zip(te.text200, y)]
        r[an] = float(m.predict(v.transform(T))[y == 1].mean())
        rn[an] = float(m.predict(v.transform([defend_normalize(t) for t in T]))[y == 1].mean())
    hg = {}
    for p in [0.25, 0.5, 1.0]:
        rng = random.Random(1); T = [atk_homoglyph(t, rng, p) if l == 1 else t for t, l in zip(te.text200, y)]
        B = v.transform(T)
        hg[str(p)] = dict(detect=float(m.predict(B)[y == 1].mean()), nnz=float(B[y == 1].getnnz(axis=1).mean()))
    hg['clean_nnz'] = float(v.transform(te.text200[y == 1]).getnnz(axis=1).mean())
    res[kind] = dict(base=r, normalized=rn, homoglyph_levels=hg)
    print(kind, {k: round(x, 3) for k, x in r.items()}, hg, flush=True)
json.dump(res, open(OUT + 'exp3b.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done')
