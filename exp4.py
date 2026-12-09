"""Thực nghiệm 4: (a) bài ChatGPT được một LLM khác (Claude) viết lại theo giọng tự nhiên; (b) bài mới do Claude viết.
Mô hình huấn luyện trên tập huấn luyện của Thực nghiệm 1 (bài cắt 200 từ, có cả văn bản Claude 'darragh_claude')."""
import sys, json, pickle
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # để import được common.py
import numpy as np
from common import *

OUT = RESULTS_DIR
S = pickle.load(open(OUT + 'split1.pkl', 'rb'))
C = json.load(open(HERE + '/claude_texts_en.json', encoding='utf8'))
te = S['te']
orig = [truncate(t, 150) for t in te[te.family == 'ChatGPT'].text200.head(10)]
human = [truncate(t, 150) for t in te[te.family == 'Người viết'].text200.head(10)]
names = te[te.family == 'ChatGPT'].prompt_name.head(10).tolist()

vec = make_vectorizer('char'); A = vec.fit_transform(S['tr'].text200)
models = {n: m.fit(A, S['tr'].label.values) for n, m in make_models(['Naive Bayes', 'Logistic Regression', 'SVM (tuyến tính)']).items()}
groups = {'ChatGPT gốc (150 từ)': orig, 'Sau khi Claude nhân hóa': C['humanized'],
          'Bài mới do Claude viết': C['new_ai'], 'Người viết (150 từ)': human}
res = {'_words': {g: float(np.mean([len(t.split()) for t in T])) for g, T in groups.items()}}
for n, m in models.items():
    res[n] = {}
    for g, T in groups.items():
        B = vec.transform(T); p = m.predict(B)
        res[n][g] = dict(n=len(T), detected=int(p.sum()), scores=[float(v) for v in scores(m, B)])
        print(f'{n:22s} {g:26s} bị gắn nhãn AI: {int(p.sum())}/{len(T)}', flush=True)
lr = models['Logistic Regression']
s0 = scores(lr, vec.transform(orig)); s1 = scores(lr, vec.transform(C['humanized']))
res['_lr_pairs'] = [dict(idx=i + 1, first=' '.join(o.split()[:6]) + '…', before=float(a), after=float(b))
                    for i, (o, a, b) in enumerate(zip(orig, s0, s1))]
for d in res['_lr_pairs']: print(d)
print('words', res['_words'])
json.dump(res, open(OUT + 'exp4.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done', flush=True)
