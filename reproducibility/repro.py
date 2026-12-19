"""Re-run the deterministic parts of notebook2 + notebook3 (no LLM).

Feature code is exec'd verbatim from notebook2 cells 6 and 8 so nothing is
re-typed. Track A/B construction, classifiers and the 150-sample draw follow
notebook2 cells 13/18/21 and notebook3 cells 13/29.

Usage:
    python reproducibility/repro.py \
        notebooks/notebook2_cross_severity_v5_FIXED.ipynb <data_dir> <out.pkl>

<data_dir> must hold 97.mat, 105.mat, 118.mat, 130.mat, 209.mat, 222.mat,
234.mat (all 0 HP). See reproducibility/AUDIT.md for where to get them.
Needs numpy, scipy, pandas, scikit-learn, matplotlib (imported by the
notebook cell that is exec'd).
"""
import json, sys, pickle
from pathlib import Path
import numpy as np, pandas as pd

NB2 = sys.argv[1]
DATA = Path(sys.argv[2])
OUT = Path(sys.argv[3])

nb = json.load(open(NB2))
g = {}
exec(''.join(nb['cells'][3]['source']).replace('if __name__ == "__main__":', 'if False:'), g)
exec(''.join(nb['cells'][6]['source']), g)
exec(''.join(nb['cells'][8]['source']), g)
build_dataframe, FEATURE_COLS, LABEL_MAP = g['build_dataframe'], g['FEATURE_COLS'], g['LABEL_MAP']

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# ---- Track A (nb2 cell 13) ----
A = build_dataframe([('97.mat', 'Normal', 0), ('105.mat', 'Inner Race', 1),
                     ('118.mat', 'Ball', 3), ('130.mat', 'Outer Race', 2)], DATA)
tr, te = [], []
for lid in [0, 1, 2, 3]:
    p = A[A['label'] == lid].reset_index(drop=True); c = int(len(p) * 0.7)
    tr.append(p.iloc[:c]); te.append(p.iloc[c:])
dtrA = pd.concat(tr).reset_index(drop=True); dteA = pd.concat(te).reset_index(drop=True)
XtrA, ytrA = dtrA[FEATURE_COLS].values, dtrA['label'].values

# ---- Track B (nb2 cell 18) ----
B = build_dataframe([('209.mat', 'Inner Race', 1), ('222.mat', 'Ball', 3),
                     ('234.mat', 'Outer Race', 2)], DATA)
dB = pd.concat([B[B['label'] == l].reset_index(drop=True) for l in [1, 2, 3]]).reset_index(drop=True)
XB, yB = dB[FEATURE_COLS].values, dB['label'].values

# ---- classifiers (nb2 cell 21) ----
clfs = {
    'SVM': Pipeline([('s', StandardScaler()), ('c', SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42))]),
    'Random Forest': Pipeline([('s', StandardScaler()), ('c', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))]),
    'KNN': Pipeline([('s', StandardScaler()), ('c', KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance'))]),
}
print('\n=== Track B, all 712 (paper: SVM 60.25 / RF 67.13 / KNN 65.45) ===')
preds = {}
for n, p in clfs.items():
    p.fit(XtrA, ytrA); yp = p.predict(XB); preds[n] = yp
    cm = confusion_matrix(yB, yp, labels=[1, 2, 3])
    print(f'{n:14s} acc={accuracy_score(yB, yp)*100:.2f}%  IR recall={cm[0,0]/cm[0].sum()*100:.0f}%  '
          f'IR->OR={cm[0,1]}')
dB['best_pred_name'] = [LABEL_MAP[p] for p in preds['Random Forest']]
dB['svm_pred_name'] = [LABEL_MAP[p] for p in preds['SVM']]

# ---- ratio features + 150 subsample (nb3 cells 13, 29) ----
dB['bpfi_bpfo_ratio'] = dB['BPFI_band'] / (dB['BPFO_band'] + 1e-15)
rng = np.random.RandomState(42); keep = []
for cls in ['Inner Race', 'Outer Race', 'Ball']:
    pool = dB[dB['label_name'] == cls].index.tolist()
    keep.extend(rng.choice(pool, size=50, replace=False).tolist())
d150 = dB.loc[keep].reset_index(drop=True)

def recall(df, col):
    return {c: round((df.loc[df.label_name == c, col] == c).mean() * 100, 1) for c in ['Inner Race', 'Outer Race', 'Ball']}

print('\n=== 150-sample subset (paper: RF 67.3%, IR 14 / OR 98 / Ball 90) ===')
print(f"RF  acc={(d150.best_pred_name == d150.label_name).mean()*100:.1f}%  {recall(d150, 'best_pred_name')}")
print(f"SVM acc={(d150.svm_pred_name == d150.label_name).mean()*100:.1f}%  {recall(d150, 'svm_pred_name')}")

# ---- the 4-rule system from the v6.1 prompt, executed in Python ----
def rules(r):
    if r['rms'] < 0.25: return 'Ball'
    if r['kurtosis'] < 9: return 'Inner Race'
    if r['kurtosis'] > 10: return 'Outer Race'
    return 'Inner Race' if r['bpfi_bpfo_ratio'] > 1.0 else 'Outer Race'

for name, df in [('150 subset', d150), ('all 712', dB)]:
    df['rule_pred'] = df.apply(rules, axis=1)
    print(f"\n=== Prompt rules executed in Python, {name} (TTC N=5 paper: 84.7%, IR 84 / OR 70 / Ball 100) ===")
    print(f"acc={(df.rule_pred == df.label_name).mean()*100:.1f}%  {recall(df, 'rule_pred')}")

# Same rules applied to the 0.007-inch TRAINING distribution: are they 'severity-invariant'?
dA = dtrA[dtrA.label != 0].copy()
dA['bpfi_bpfo_ratio'] = dA['BPFI_band'] / (dA['BPFO_band'] + 1e-15)
dA['rule_pred'] = dA.apply(rules, axis=1)
print(f"\n=== Same rules on 0.007-inch training faults ===")
print(f"acc={(dA.rule_pred == dA.label_name).mean()*100:.1f}%  {recall(dA, 'rule_pred')}")
print('\nPer-class medians, 0.007 train vs 0.021 test:')
for c in ['Inner Race', 'Outer Race', 'Ball']:
    a, b = dA[dA.label_name == c], dB[dB.label_name == c]
    print(f"  {c:11s} RMS {a["rms"].median():.3f} -> {b["rms"].median():.3f}   kurtosis {a["kurtosis"].median():.2f} -> {b["kurtosis"].median():.2f}")

pickle.dump({'d150': d150, 'dB': dB}, open(OUT, 'wb'))
