"""Vẽ các hình cho mục Thực nghiệm (dữ liệu Kaggle DAIGT V2) từ kết quả JSON."""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results') + os.sep; F = os.path.join(HERE, 'figs') + os.sep
os.makedirs(F, exist_ok=True)
from matplotlib import font_manager as _fm
_have = {f.name for f in _fm.fontManager.ttflist}
FONTS = [f for f in ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'] if f in _have] or ['DejaVu Serif']
plt.rcParams.update({'font.family': FONTS, 'font.size': 13, 'axes.spines.top': False,
                     'axes.spines.right': False})
COL = ['#2E86C1', '#F39C12', '#27AE60', '#C0392B', '#8E44AD']
SHORT = {'Naive Bayes': 'Naïve Bayes', 'Logistic Regression': 'Logistic\nRegression', 'SVM (tuyến tính)': 'SVM',
         'Random Forest': 'Random\nForest', 'MLP (mạng nơ-ron)': 'MLP'}
import warnings; warnings.filterwarnings('ignore')
which = sys.argv[1:] or ['pipe', 'data', 'e1', 'e2', 'e3', 'e4', 'e5']


def save(name):
    plt.tight_layout(); plt.savefig(F + name, dpi=200); plt.close()


if 'pipe' in which:
    fig, ax = plt.subplots(figsize=(10, 2.4)); ax.set_xlim(0, 10); ax.set_ylim(0.1, 2.5); ax.axis('off')
    steps = [('Kaggle\nDAIGT V2\n44.868 bài', '#FDEBD0'), ('Làm sạch\ndấu vết,\nlọc ≥200 từ', '#FCF3CF'),
             ('Lấy mẫu\n5.000 + 5.000\nchia 80/20', '#D5F5E3'), ('TF-IDF\nn-gram ký tự\n(2–5)', '#D6EAF8'),
             ('5 mô hình\nNB · LR · SVM\nRF · MLP', '#FADBD8'), ('Đánh giá\nAcc, P, R, F1\nAUC\nTPR@1%FPR', '#E8DAEF')]
    w = 1.45
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * 1.65
        ax.add_patch(FancyBboxPatch((x, 0.9), w, 1.5, boxstyle='round,pad=0.02,rounding_size=0.1', fc=c, ec='#555'))
        ax.text(x + w / 2, 1.65, t, ha='center', va='center', fontsize=12)
        if i < len(steps) - 1:
            ax.annotate('', xy=(x + 1.65, 1.65), xytext=(x + w, 1.65), arrowprops=dict(arrowstyle='->', lw=1.5))
    ax.text(5, 0.35, 'Thực nghiệm 2: đề bài mới, mô hình sinh mới   ·   Thực nghiệm 3: 7 kiểu tấn công + 2 cách phòng thủ   ·   Thực nghiệm 4: LLM viết lại',
            ha='center', fontsize=11.5, style='italic', color='#444')
    save('p_pipeline.png')

if 'data' in which:
    S = json.load(open(R + 'data_stats.json', encoding='utf-8'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={'width_ratios': [1.25, 1]})
    bins = np.arange(0, 1100, 25)
    a1.hist(S['lengths']['human'], bins=bins, alpha=.6, label='Người viết', color=COL[0])
    a1.hist(S['lengths']['ai'], bins=bins, alpha=.6, label='AI tạo ra', color=COL[3])
    a1.axvline(200, ls='--', color='k'); a1.text(212, a1.get_ylim()[1] * .97, 'cắt ở 200 từ', fontsize=10, va='top', bbox=dict(fc='white', ec='none', pad=1))
    a1.set_xlabel('Số từ của bài luận (dữ liệu gốc)'); a1.set_ylabel('Số bài'); a1.legend(frameon=False)
    a1.set_title('(a) Phân bố độ dài', fontsize=12)
    fam = {k: v for k, v in S['family_counts'].items() if k != 'Người viết'}
    ks = sorted(fam, key=lambda k: -fam[k])
    b = a2.barh(ks, [fam[k] for k in ks], color=COL[3], alpha=.8); a2.invert_yaxis()
    for r_, k in zip(b, ks): a2.text(r_.get_width() + 60, r_.get_y() + r_.get_height() / 2, f'{fam[k]:,}'.replace(',', '.'), va='center', fontsize=10)
    a2.set_xlabel('Số bài AI (sau khi lọc)'); a2.set_title('(b) Bài AI theo họ mô hình sinh', fontsize=12); a2.set_xlim(0, max(fam.values()) * 1.25)
    save('p_data.png')

if 'e1' in which:
    E = json.load(open(R + 'exp1.json', encoding='utf-8')); M = E['models']; names = list(M)
    met = [('accuracy', 'Accuracy'), ('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1-score'), ('auc', 'AUC')]
    x = np.arange(len(names)); w = 0.16
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, (k, lab) in enumerate(met):
        ax.bar(x + (i - 2) * w, [M[n][k] * 100 for n in names], w, label=lab, color=COL[i])
    for j, n in enumerate(names):
        ax.text(j - 2 * w, M[n]['accuracy'] * 100 + 0.3, f"{M[n]['accuracy']*100:.2f}", ha='center', fontsize=8.5, rotation=90)
    ax.set_ylim(90, 101); ax.set_xticks(x); ax.set_xticklabels([SHORT[n] for n in names]); ax.set_ylabel('Giá trị (%)')
    ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(.5, 1.12), frameon=False); ax.grid(axis='y', alpha=.3)
    save('p_e1_bar.png')

    fig, axs = plt.subplots(2, 3, figsize=(9.5, 6.2)); axs = axs.ravel(); axs[5].axis('off')
    for ax, n in zip(axs, names):
        cm = np.array(M[n]['cm'])
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=1000)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=13, color='white' if cm[i, j] > 500 else 'black')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Người', 'AI']); ax.set_yticks([0, 1]); ax.set_yticklabels(['Người', 'AI'])
        ax.set_title(SHORT[n].replace('\n', ' '), fontsize=11); ax.set_xlabel('Dự đoán', fontsize=10)
        for sp in ax.spines.values(): sp.set_visible(False)
    axs[0].set_ylabel('Thực tế', fontsize=10); axs[3].set_ylabel('Thực tế', fontsize=10)
    save('p_e1_cm.png')

    roc = json.load(open(R + 'exp1_roc.json', encoding='utf-8'))
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for i, n in enumerate(names):
        ax.plot(roc[n][0], roc[n][1], color=COL[i], lw=1.8, label=f"{SHORT[n].replace(chr(10),' ')} (AUC={M[n]['auc']:.4f})")
    ax.plot([0, 1], [0, 1], ls='--', color='gray', lw=1)
    ax.axvline(0.01, ls=':', color='k', lw=1); ax.text(0.012, 0.05, 'FPR = 1%', fontsize=9)
    ax.set_xscale('symlog', linthresh=0.01); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel('Tỷ lệ dương tính giả – FPR (thang log)'); ax.set_ylabel('Tỷ lệ phát hiện – TPR')
    ax.legend(fontsize=9.5, frameon=False, loc='lower right'); ax.grid(alpha=.3)
    save('p_e1_roc.png')

if 'e2' in which:
    E = json.load(open(R + 'exp2.json', encoding='utf-8'))['2b']; model = 'Logistic Regression'
    sets = list(E); fams = [k for k in E[sets[0]][model] if isinstance(E[sets[0]][model][k], dict)]
    fig, ax = plt.subplots(figsize=(10.5, 4.4)); x = np.arange(len(fams)); w = 0.38
    for i, s in enumerate(sets):
        v = [E[s][model][f]['detect'] * 100 for f in fams]
        bars = ax.bar(x + (i - .5) * w, v, w, label=s, color=[COL[3], COL[2]][i])
        for bb, val in zip(bars, v): ax.text(bb.get_x() + bb.get_width() / 2, val + 1, f'{val:.0f}', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(fams); ax.set_ylim(0, 110)
    ax.set_ylabel('Tỷ lệ bài AI bị phát hiện (%)')
    ax.legend(ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.13), frameon=False); ax.grid(axis='y', alpha=.3)
    ax.axvspan(-0.5, 0.5, color='#eeeeee', zorder=0)
    save('p_e2.png')

if 'e3' in which:
    E = json.load(open(R + 'exp3.json', encoding='utf-8'))['results']; model = 'Logistic Regression'
    settings = list(E); attacks = list(E[settings[0]][model])
    fig, ax = plt.subplots(figsize=(9.5, 6.4)); y = np.arange(len(attacks)); h = 0.2
    for i, s in enumerate(settings):
        v = [E[s][model][a]['detect_rate'] * 100 for a in attacks]
        ax.barh(y + (i - 1.5) * h, v, h, label=s, color=[COL[3], COL[0], COL[1], COL[2]][i])
        for j, val in enumerate(v): ax.text(val + 0.05, j + (i - 1.5) * h, f'{val:.1f}', va='center', fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(attacks, fontsize=10.5); ax.invert_yaxis()
    ax.set_xlabel('Tỷ lệ bài AI bị phát hiện (%) – Logistic Regression (trục bắt đầu từ 90%)'); ax.set_xlim(90, 99.6)
    ax.legend(fontsize=10, ncol=2, loc='upper center', bbox_to_anchor=(.4, 1.13), frameon=False); ax.grid(axis='x', alpha=.3)
    save('p_e3.png')

if 'e4' in which:
    E = json.load(open(R + 'exp4.json', encoding='utf-8'))
    models = [m for m in E if not m.startswith('_')]; groups = list(E[models[0]])
    fig, ax = plt.subplots(figsize=(10, 4.2)); x = np.arange(len(groups)); w = 0.25
    for i, n in enumerate(models):
        v = [E[n][g]['detected'] for g in groups]
        bars = ax.bar(x + (i - 1) * w, v, w, label=SHORT[n].replace('\n', ' '), color=COL[i])
        for bb, val in zip(bars, v): ax.text(bb.get_x() + bb.get_width() / 2, val + 0.15, str(val), ha='center', fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([g.replace(' (', '\n(') for g in groups])
    ax.set_ylabel('Số bài bị gắn nhãn “AI” (trên 10)'); ax.set_ylim(0, 11.5)
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.12), frameon=False); ax.grid(axis='y', alpha=.3)
    save('p_e4.png')

if 'e5' in which:
    E = json.load(open(R + 'exp5.json', encoding='utf-8')); Ls = ['25', '50', '100', '150', '200']
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for i, n in enumerate(E):
        ax.plot([int(l) for l in Ls], [E[n][l]['accuracy'] * 100 for l in Ls], marker='o', color=COL[i], label=SHORT[n].replace('\n', ' '))
        ax.plot([int(l) for l in Ls], [E[n][l]['recall'] * 100 for l in Ls], marker='s', ls='--', color=COL[i], alpha=.6)
    ax.plot([], [], 'k-o', label='Accuracy'); ax.plot([], [], 'k--s', alpha=.6, label='Tỷ lệ phát hiện AI (Recall)')
    ax.set_xlabel('Số từ của bài kiểm thử'); ax.set_ylabel('%'); ax.set_ylim(70, 100); ax.set_xticks([int(l) for l in Ls])
    ax.legend(fontsize=9.5, frameon=False, ncol=2, loc='lower right'); ax.grid(alpha=.3)
    save('p_e5.png')
print('ok', which)
