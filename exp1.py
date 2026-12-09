"""Thực nghiệm 1: 5 mô hình học máy phát hiện bài luận do AI viết (Kaggle DAIGT V2)."""
import sys, json, time, pickle
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # để import được common.py
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from common import *

OUT = RESULTS_DIR
S = pickle.load(open(OUT + 'split1.pkl', 'rb'))
tr, te = S['tr'], S['te']
Xtr, ytr, Xte, yte = tr.text200.tolist(), tr.label.values, te.text200.tolist(), te.label.values
res = {'split': dict(train=len(ytr), test=len(yte))}

# 1a. TF-IDF mức từ và mức ký tự (Logistic Regression)
for kind in ['word', 'char']:
    v = make_vectorizer(kind); A = v.fit_transform(Xtr); B = v.transform(Xte)
    m = LogisticRegression(C=10, max_iter=3000).fit(A, ytr)
    r = evaluate(yte, m.predict(B), scores(m, B)); r['n_features'] = A.shape[1]; res[f'feat_{kind}'] = r
    print(kind, A.shape, round(r['accuracy'], 4), round(r['auc'], 4), round(r['tpr_at_1fpr'], 4), flush=True)
    fn = np.array(v.get_feature_names_out()); co = m.coef_[0]
    res[f'top_ai_{kind}'] = [(fn[i], float(co[i])) for i in np.argsort(co)[-25:][::-1]]
    res[f'top_h_{kind}'] = [(fn[i], float(co[i])) for i in np.argsort(co)[:25]]

# 1b. Năm mô hình trên TF-IDF mức ký tự
vec = make_vectorizer('char'); A = vec.fit_transform(Xtr); B = vec.transform(Xte)
res['models'] = {}; roc = {}
for name, m in make_models().items():
    t0 = time.time(); m.fit(A, ytr); t1 = time.time()
    pred = m.predict(B); s = scores(m, B)
    r = evaluate(yte, pred, s); r['train_sec'] = round(t1 - t0, 1)
    # tỷ lệ phát hiện theo từng họ mô hình sinh (trên tập kiểm thử)
    r['by_family'] = {f: float(pred[(te.family == f).values].mean()) for f in sorted(te.family.unique()) if f != 'Người viết'}
    res['models'][name] = r
    fpr, tpr, _ = roc_curve(yte, s); roc[name] = (fpr.tolist(), tpr.tolist())
    print(f"{name:22s} acc={r['accuracy']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} "
          f"AUC={r['auc']:.4f} TPR@1%={r['tpr_at_1fpr']:.4f} cm={r['cm']} t={r['train_sec']}s", flush=True)

# 1c. Độ ổn định: 5 cách chia ngẫu nhiên khác
d1 = pd.concat([tr, te]).reset_index(drop=True)
strat = d1.label.astype(str) + '_' + d1.source
stab = {n: [] for n in make_models()}
for seed in ([1] if QUICK else [1, 2, 3, 4, 5]):
    a, b = train_test_split(d1, test_size=0.2, random_state=seed, stratify=strat)
    v = make_vectorizer('char'); Aa = v.fit_transform(a.text200); Bb = v.transform(b.text200)
    for n, m in make_models().items():
        m.fit(Aa, a.label.values); stab[n].append(accuracy_score(b.label.values, m.predict(Bb)))
    print('seed', seed, {n: round(v[-1], 4) for n, v in stab.items()}, flush=True)
res['stability'] = {n: dict(mean=float(np.mean(v)), std=float(np.std(v)), runs=v) for n, v in stab.items()}
for n, v in res['stability'].items(): print('stab', n, round(v['mean'], 4), '+-', round(v['std'], 4), flush=True)

json.dump(res, open(OUT + 'exp1.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
json.dump(roc, open(OUT + 'exp1_roc.json', 'w', encoding='utf-8'))
print('done', flush=True)
