"""Thực nghiệm 3: tấn công làm giả kiểu RAID lên bài luận AI và hai biện pháp phòng thủ."""
import sys, json, pickle, random
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # để import được common.py
import numpy as np
from common import *

OUT = RESULTS_DIR
S = pickle.load(open(OUT + 'split1.pkl', 'rb'))
Xtr, ytr = S['tr'].text200.tolist(), S['tr'].label.values
Xte, yte = S['te'].text200.tolist(), S['te'].label.values

SETTINGS = {'Cơ bản': dict(norm=False, aug=False), 'Phòng thủ 1: chuẩn hóa Unicode': dict(norm=True, aug=False),
            'Phòng thủ 2: tăng cường dữ liệu': dict(norm=False, aug=True), 'Phòng thủ 1 + 2': dict(norm=True, aug=True)}
MODELS = ['Naive Bayes', 'Logistic Regression', 'SVM (tuyến tính)']


def attack_set(texts, labels, fn, seed):
    rng = random.Random(seed)
    return [fn(t, rng) if y == 1 else t for t, y in zip(texts, labels)]     # chỉ sửa văn bản AI


res = {}
for sname, cfg in SETTINGS.items():
    Xt, yt = list(Xtr), list(ytr)
    if cfg['aug']:   # thêm bản sao bị nhiễu của MỌI văn bản (cả hai lớp)
        rng = random.Random(7)
        Xt += [atk_misspell(t, rng) if rng.random() < 0.5 else atk_word_delete(t, rng) for t in Xtr]; yt += list(ytr)
    nz = (lambda T: [defend_normalize(t) for t in T]) if cfg['norm'] else (lambda T: T)
    vec = make_vectorizer('char'); A = vec.fit_transform(nz(Xt))
    models = make_models(MODELS)
    for m in models.values(): m.fit(A, np.array(yt))
    tests = {'Không tấn công': Xte}
    for i, (an, fn) in enumerate(ATTACKS.items()):
        tests[an] = attack_set(Xte, yte, fn, 100 + i)
    for tn, T in tests.items():
        B = vec.transform(nz(T))
        for n, m in models.items():
            pred = m.predict(B); r = evaluate(yte, pred, scores(m, B))
            r['detect_rate'] = float(pred[yte == 1].mean()); r['fpr'] = float(pred[yte == 0].mean())
            res.setdefault(sname, {}).setdefault(n, {})[tn] = r
            print(f'{sname[:22]:22s} {n:20s} {tn[:36]:36s} detect={r["detect_rate"]:.3f} FPR={r["fpr"]:.3f} AUC={r["auc"]:.3f}', flush=True)

ex = ' '.join(Xte[int(np.where(yte == 1)[0][0])].split()[:30])
demo = {'Gốc': ex}
demo.update({an: fn(ex, random.Random(3)) for an, fn in ATTACKS.items()})
json.dump(dict(results=res, demo=demo), open(OUT + 'exp3.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done', flush=True)
