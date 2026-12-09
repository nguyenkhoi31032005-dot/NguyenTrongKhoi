"""Bước 0: đọc DAIGT V2 (Kaggle), làm sạch, thống kê, tạo các tập dữ liệu cho mọi thực nghiệm."""
import sys, json, pickle, re
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # để import được common.py
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from common import *

OUT = RESULTS_DIR
raw = pd.read_csv(DATA_CSV)
df = load_daigt()
st = {'raw_rows': len(raw), 'raw_label': raw.label.value_counts().to_dict(), 'kept_rows': len(df),
      'kept_label': df.label.value_counts().to_dict(),
      'family_counts': df.family.value_counts().to_dict(), 'n_prompts': int(df.prompt_name.nunique()),
      'prompts': df.prompt_name.value_counts().to_dict(),
      'raw_words': {int(k): float(v) for k, v in raw.text.str.split().str.len().groupby(raw.label).mean().items()}}

# Kiểm tra dấu vết trước và sau khi làm sạch
pats = {'Nhãn ẩn danh (STUDENT_NAME, Generic_Name…)': r'Generic_\w+|[A-Z]+_NAME',
        'Ô trống trong ngoặc vuông ([Your Name]…)': r'\[[^\]\n]{1,40}\]',
        'Ngoặc kép/nháy cong (“ ” ’)': '[‘’“”]',
        'Ký tự ngoài ASCII': r'[^\x00-\x7f]'}
art = {}
for k, p in pats.items():
    b = raw.text.str.contains(p, regex=True); a = df.clean.str.contains(p, regex=True)
    art[k] = dict(before_h=float(b[raw.label == 0].mean()), before_ai=float(b[raw.label == 1].mean()),
                  after_h=float(a[df.label == 0].mean()), after_ai=float(a[df.label == 1].mean()))
st['artifacts'] = art
for k, v in art.items(): print(f'{k:45s}', {a: round(b, 3) for a, b in v.items()})

rng = np.random.RandomState(SEED)
H = df[df.label == 0]; A = df[df.label == 1]

# ---- Tập cho Thực nghiệm 1, 3, 4, 5: 5.000 người + 5.000 AI (lấy mẫu phân tầng theo nguồn), chia 80/20 ----
h1 = H.sample(5000, random_state=SEED)
a1, _ = train_test_split(A, train_size=5000, random_state=SEED, stratify=A['source'])
d1 = pd.concat([h1, a1]).sample(frac=1, random_state=SEED)
d1['strat'] = d1['label'].astype(str) + '_' + d1['source']
tr, te = train_test_split(d1, test_size=0.2, random_state=SEED, stratify=d1['strat'])
pickle.dump(dict(tr=tr[['text200', 'label', 'source', 'family', 'prompt_name']].reset_index(drop=True),
                 te=te[['text200', 'label', 'source', 'family', 'prompt_name']].reset_index(drop=True)),
            open(OUT + 'split1.pkl', 'wb'))
st['exp1'] = dict(n=len(d1), train=len(tr), test=len(te), train_label=tr.label.value_counts().to_dict(),
                  test_label=te.label.value_counts().to_dict(), ai_family=a1.family.value_counts().to_dict())
print('exp1', st['exp1'])

# ---- Thực nghiệm 2a: đề bài chưa thấy (7 đề RDizzl3 của cuộc thi Kaggle làm tập kiểm thử) ----
seen = df[~df.RDizzl3_seven]; unseen = df[df.RDizzl3_seven]
def bal(d, n):
    return pd.concat([d[d.label == 0].sample(n, random_state=SEED), d[d.label == 1].sample(n, random_state=SEED)])
tr2a = bal(seen, 4000); te2a = bal(unseen, 1000)
st['exp2a'] = dict(train_prompts=sorted(seen.prompt_name.unique()), test_prompts=sorted(unseen.prompt_name.unique()),
                   train=len(tr2a), test=len(te2a))

# ---- Thực nghiệm 2b: mô hình sinh chưa thấy ----
fams = ['ChatGPT', 'GPT-4', 'Llama-2', 'Mistral', 'PaLM', 'Falcon-180B', 'Claude', 'Cohere']
test_ai = {}
for f in fams:
    g = A[A.family == f]; n = min(300, len(g) // 2)
    test_ai[f] = g.sample(n, random_state=SEED)
held_ai_idx = set().union(*[set(v.index) for v in test_ai.values()])
test_h = H.sample(600, random_state=SEED)
H_rest = H.drop(test_h.index); A_rest = A.drop(list(held_ai_idx))
N2 = 900
trA_h = H_rest.sample(N2, random_state=SEED)
trA_ai = A_rest[A_rest.family == 'ChatGPT'].sample(N2, random_state=SEED)                   # chỉ ChatGPT
per = N2 // len(fams) + 1                                                                    # đa dạng mô hình sinh
trB_ai = pd.concat([g.sample(min(len(g), per), random_state=SEED) for _, g in A_rest.groupby('family')])
trB_ai = pd.concat([trB_ai, A_rest.drop(trB_ai.index).sample(max(0, N2 - len(trB_ai)), random_state=SEED)]).sample(N2, random_state=SEED)
st['exp2b'] = dict(test_ai={f: len(v) for f, v in test_ai.items()}, test_h=len(test_h),
                   trainA=dict(h=len(trA_h), ai=len(trA_ai)), trainB=dict(h=len(trA_h), ai=len(trB_ai),
                   fam=trB_ai.family.value_counts().to_dict()))
print('exp2b', st['exp2b'])
pickle.dump(dict(tr2a=tr2a, te2a=te2a, test_ai=test_ai, test_h=test_h, trA_h=trA_h, trA_ai=trA_ai, trB_ai=trB_ai),
            open(OUT + 'split2.pkl', 'wb'))
st['lengths'] = dict(human=raw[raw.label == 0].text.str.split().str.len().tolist(),
                     ai=raw[raw.label == 1].text.str.split().str.len().tolist())
json.dump(st, open(OUT + 'data_stats.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=int)
print('done')
