"""Thực nghiệm 2: tổng quát hóa – (a) đề bài chưa thấy, (b) mô hình sinh chưa thấy."""
import sys, json, pickle
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # để import được common.py
import numpy as np, pandas as pd
from common import *

OUT = RESULTS_DIR
S = pickle.load(open(OUT + 'split2.pkl', 'rb'))
res = {}

# ---- 2a. Huấn luyện trên 8 đề, kiểm thử trên 7 đề khác (7 đề của tập kiểm thử cuộc thi Kaggle) ----
tr, te = S['tr2a'], S['te2a']
vec = make_vectorizer('char'); A = vec.fit_transform(tr.text200); B = vec.transform(te.text200)
res['2a'] = {}
for n, m in make_models().items():
    m.fit(A, tr.label.values); r = evaluate(te.label.values, m.predict(B), scores(m, B)); res['2a'][n] = r
    print('2a', f'{n:22s} acc={r["accuracy"]:.4f} R={r["recall"]:.4f} FPR={r["cm"][0][1] / sum(r["cm"][0]):.4f} AUC={r["auc"]:.4f}', flush=True)

# ---- 2b. Mô hình sinh chưa thấy: huấn luyện A (chỉ ChatGPT) vs B (8 họ mô hình) ----
th = S['test_h']
res['2b'] = {}
for setting, ai in [('A: chỉ ChatGPT', S['trA_ai']), ('B: 8 họ mô hình sinh', S['trB_ai'])]:
    trn = pd.concat([S['trA_h'], ai])
    vec = make_vectorizer('char'); A = vec.fit_transform(trn.text200)
    Bh = vec.transform(th.text200)
    for n, m in make_models().items():
        m.fit(A, trn.label.values)
        ph = m.predict(Bh); sh = scores(m, Bh)
        out = {'FPR (người viết)': float(ph.mean())}
        for f, g in S['test_ai'].items():
            Ba = vec.transform(g.text200); pa = m.predict(Ba); sa = scores(m, Ba)
            y = np.r_[np.zeros(len(th)), np.ones(len(g))]
            out[f] = dict(detect=float(pa.mean()), auc=float(roc_auc_score(y, np.r_[sh, sa])), n=len(g))
        res['2b'].setdefault(setting, {})[n] = out
        print('2b', setting, f'{n:20s}', 'FPR', round(out['FPR (người viết)'], 3),
              {f: round(v['detect'], 3) for f, v in out.items() if isinstance(v, dict)}, flush=True)
json.dump(res, open(OUT + 'exp2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done', flush=True)
