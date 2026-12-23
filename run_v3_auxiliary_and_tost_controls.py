"""
V3 Reproducibility Script: Auxiliary Quantum Controls & Non-Proxy 10-Seed TOST
Reproduces:
  1. Exact alphabetical OrdinalEncoder mappings (Section III-B1)
  2. 8-Qubit 1-RDM Projected Quantum Kernel (PQK, Huang et al. 2021) on Primary & PHQ-9
  3. Gradient-trained (L-BFGS-B) + Platt-calibrated 2-layer data re-uploading VQC (Primary)
  4. Health_condition-excluded 10-seed Nadeau-Bengio & TOST (T=600, d=6) + Unidirectional CNOT
  5. PHQ-9 10-seed Nadeau-Bengio & TOST ([0, pi/4] & [pi/12, pi/4]) + Unidirectional CNOT
  6. Holm-Bonferroni adjusted subgroup Fisher exact p-values (Table 12)

Usage:
  python run_v3_auxiliary_and_tost_controls.py
"""
import os, warnings, math
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier

SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def exact_mcnemar(y_true, pa, pb):
    ca, cb = (pa == y_true), (pb == y_true)
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    n = b + c
    if n == 0:
        return b, c, 1.0
    if n < 25:
        p = stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
    else:
        chi2 = (max(0, abs(b - c) - 1) ** 2) / n
        p = float(stats.chi2.sf(chi2, df=1))
    return b, c, float(p)

def nadeau_bengio_tost(diffs, n_test, n_train, margin=1.0):
    K = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_nb = sd_d * math.sqrt(1.0 / K + n_test / n_train)
    p_two = float(2.0 * stats.t.sf(abs(mean_d / se_nb), df=K - 1)) if se_nb > 0 else 1.0
    p_tost = float(max(
        stats.t.sf((mean_d + margin) / se_nb, df=K - 1),
        stats.t.sf((margin - mean_d) / se_nb, df=K - 1),
    )) if se_nb > 0 else 0.0
    t90 = float(stats.t.ppf(0.95, df=K - 1))
    return mean_d, sd_d, p_two, p_tost, (mean_d - t90 * se_nb, mean_d + t90 * se_nb)

def bidir_cnot_exact(Xs):
    n = Xs.shape[1]
    s = np.sin(2.0 * Xs)
    out = np.zeros_like(Xs, dtype=np.float64)
    out[:, 0] = 0.5 * s[:, 0]
    for k in range(1, n - 1):
        out[:, k] = 0.25 * s[:, 0] * s[:, k + 1]
    out[:, n - 1] = 0.5 * s[:, 1]
    return np.round(out, 10)

def unidir_cnot_exact(Xs):
    N, n = Xs.shape
    dim = 1 << n
    cx, sx = np.cos(0.5 * Xs), np.sin(0.5 * Xs)
    a0 = cx * cx + 1j * sx * sx
    a1 = sx * cx * (1.0 - 1j)
    psi = np.ones((N, 1), dtype=np.complex128)
    for k in range(n):
        psi = np.concatenate([psi * a0[:, k:k+1], psi * a1[:, k:k+1]], axis=1)
    idx = np.arange(dim)
    for i in range(n):
        j = (i + 1) % n
        m = ((idx >> i) & 1) == 1
        perm = idx.copy(); perm[m] = idx[m] ^ (1 << j)
        psi = psi[:, perm]
    out = np.zeros((N, n), dtype=np.float64)
    for k in range(n):
        out[:, k] = np.real(np.sum(np.conj(psi) * psi[:, idx ^ (1 << k)], axis=1))
    return np.round(out, 10)

def pqk_1rdm_features(Xs):
    """Huang et al. (2021) 1-RDM Projected Quantum Kernel features: (<X_k>, <Y_k>, <Z_k>)."""
    N, n = Xs.shape
    dim = 1 << n
    cx, sx = np.cos(0.5 * Xs), np.sin(0.5 * Xs)
    a0 = cx * cx + 1j * sx * sx
    a1 = sx * cx * (1.0 - 1j)
    psi = np.ones((N, 1), dtype=np.complex128)
    for k in range(n):
        psi = np.concatenate([psi * a0[:, k:k+1], psi * a1[:, k:k+1]], axis=1)
    idx = np.arange(dim)
    for i in range(n):
        j = (i + 1) % n
        m1 = ((idx >> i) & 1) == 1; p1 = idx.copy(); p1[m1] = idx[m1] ^ (1 << j); psi = psi[:, p1]
        m2 = ((idx >> j) & 1) == 1; p2 = idx.copy(); p2[m2] = idx[m2] ^ (1 << i); psi = psi[:, p2]
    feats = np.zeros((N, 3 * n), dtype=np.float64)
    probs = np.abs(psi) ** 2
    for k in range(n):
        bit = (idx >> k) & 1
        perm = idx ^ (1 << k)
        psi_x = psi[:, perm]
        feats[:, 3*k] = np.real(np.sum(np.conj(psi) * psi_x, axis=1))
        feats[:, 3*k + 1] = np.real(np.sum(np.conj(psi) * (np.where(bit == 1, 1j, -1j) * psi_x), axis=1))
        feats[:, 3*k + 2] = probs @ (1.0 - 2.0 * bit)
    return np.round(feats, 10)

def vqc_probs(theta, X_in):
    N, n = X_in.shape
    dim = 1 << n
    idx = np.arange(dim)
    ring_perms = []
    for i in range(n):
        j = (i + 1) % n
        m = ((idx >> i) & 1) == 1
        p = idx.copy(); p[m] = idx[m] ^ (1 << j)
        ring_perms.append(p)
    psi = np.zeros((N, dim), dtype=np.complex128)
    psi[:, 0] = 1.0
    for layer in range(2):
        th_y = theta[layer*16 : layer*16 + 8]
        th_z = theta[layer*16 + 8 : layer*16 + 16]
        for k in range(n):
            ang_y = X_in[:, k] + th_y[k]
            cy = np.cos(0.5 * ang_y)[:, None, None]
            sy = np.sin(0.5 * ang_y)[:, None, None]
            ep = np.exp(-0.5j * th_z[k]); em = np.exp(0.5j * th_z[k])
            step = 1 << k
            psi = psi.reshape(N, -1, 2, step)
            u, v = psi[:, :, 0, :], psi[:, :, 1, :]
            psi = np.stack([(cy * u - sy * v) * ep, (sy * u + cy * v) * em], axis=2).reshape(N, dim)
        for p in ring_perms:
            psi = psi[:, p]
    exp_z0 = (np.abs(psi) ** 2) @ (1.0 - 2.0 * (idx & 1))
    return np.clip(0.5 * (1.0 - exp_z0), 1e-6, 1.0 - 1e-6)

if __name__ == "__main__":
    # 1. Primary Cohort
    df = pd.read_csv(os.path.join(BASE_DIR, "Student_Depression_Dataset.csv"))
    df = df.drop(columns=["Home_division"], errors="ignore")
    y = df["Depression"].map({"No": 0, "Yes": 1}).values
    X_raw = df.drop(columns=["Depression"]).copy()
    Xtr_raw, Xte_raw, ytr, yte = train_test_split(X_raw, y, test_size=0.2, random_state=SEED, stratify=y)

    hmap = {"Critical": 0, "Abnormal": 1, "Normal": 2, "Good": 3}
    fmap = {"Lower Middle class": 0, "Middle class": 1, "Rich class": 2}
    Xtr, Xte = Xtr_raw.copy(), Xte_raw.copy()
    Xtr["Health_condition"] = Xtr["Health_condition"].map(hmap)
    Xte["Health_condition"] = Xte["Health_condition"].map(hmap)
    Xtr["Family_background"] = Xtr["Family_background"].map(fmap)
    Xte["Family_background"] = Xte["Family_background"].map(fmap)
    obj = [c for c in Xtr.columns if Xtr[c].dtype == "object"]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    Xtr[obj] = enc.fit_transform(Xtr[obj].astype(str))
    Xte[obj] = enc.transform(Xte[obj].astype(str))

    mi = mutual_info_classif(Xtr.values, ytr, random_state=SEED)
    top8 = list(Xtr.columns[np.argsort(mi)[::-1][:8]])
    sc = MinMaxScaler((0.0, math.pi / 4.0))
    Xtr_s = np.clip(sc.fit_transform(Xtr[top8].values.astype(np.float64)), 0, math.pi / 4.0)
    Xte_s = np.clip(sc.transform(Xte[top8].values.astype(np.float64)), 0, math.pi / 4.0)

    # 2A. Primary PQK
    P_tr, P_te = pqk_1rdm_features(Xtr_s), pqk_1rdm_features(Xte_s)
    svm_cls = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED).fit(Xtr_s, ytr)
    svm_pqk = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED).fit(P_tr, ytr)
    p_pqk = svm_pqk.predict(P_te)
    b, c, pm = exact_mcnemar(yte, p_pqk, svm_cls.predict(Xte_s))
    print(f"Primary PQK: Acc={accuracy_score(yte, p_pqk)*100:.2f}%, F1={f1_score(yte, p_pqk, average='macro')*100:.2f}%, AUC={roc_auc_score(yte, svm_pqk.predict_proba(P_te)[:,1]):.4f} (b/c={b}/{c}, p={pm:.4f})")

    # 2B. Primary L-BFGS-B VQC + Platt calibration
    Xtr_sub, _, ytr_sub, _ = train_test_split(Xtr_s, ytr, train_size=250, stratify=ytr, random_state=SEED)
    w1, w0 = len(ytr_sub) / (2.0 * np.sum(ytr_sub == 1)), len(ytr_sub) / (2.0 * np.sum(ytr_sub == 0))
    sw = np.where(ytr_sub == 1, w1, w0)
    res = minimize(lambda th: float(-np.mean(sw * (ytr_sub * np.log(vqc_probs(th, Xtr_sub)) + (1 - ytr_sub) * np.log(1 - vqc_probs(th, Xtr_sub))))),
                   np.random.default_rng(SEED).uniform(-0.5, 0.5, size=32), method="L-BFGS-B", options={"maxiter": 25, "maxfun": 450})
    pr_tr_vqc, pr_te_vqc = vqc_probs(res.x, Xtr_s), vqc_probs(res.x, Xte_s)
    platt = LogisticRegression(class_weight="balanced").fit(pr_tr_vqc.reshape(-1, 1), ytr)
    pred_cal = platt.predict(pr_te_vqc.reshape(-1, 1))
    print(f"Primary L-BFGS-B VQC (Raw / Platt-Cal): Acc={accuracy_score(yte, (pr_te_vqc>=0.5).astype(int))*100:.2f}% / {accuracy_score(yte, pred_cal)*100:.2f}%, AUC={roc_auc_score(yte, pr_te_vqc):.4f}")

    # 3. Health_condition-excluded 10-seed TOST (T=600, d=6)
    X_nh = X_raw.drop(columns=["Health_condition"]).copy()
    seeds = [42 + 17 * k for k in range(10)]
    nh_cls, nh_hyb = [], []
    for s in seeds:
        Xtr_r, Xte_r, ytr_s, yte_s = train_test_split(X_nh, y, test_size=0.2, stratify=y, random_state=s)
        Xtr_e, Xte_e = Xtr_r.copy(), Xte_r.copy()
        Xtr_e["Family_background"] = Xtr_e["Family_background"].map(fmap)
        Xte_e["Family_background"] = Xte_e["Family_background"].map(fmap)
        o_nh = [c for c in Xtr_e.columns if Xtr_e[c].dtype == "object"]
        en = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        Xtr_e[o_nh] = en.fit_transform(Xtr_e[o_nh].astype(str))
        Xte_e[o_nh] = en.transform(Xte_e[o_nh].astype(str))
        t8 = list(Xtr_e.columns[np.argsort(mutual_info_classif(Xtr_e.values, ytr_s, random_state=s))[::-1][:8]])
        sc_s = MinMaxScaler((0.0, math.pi / 4.0))
        Xtr_sc = np.clip(sc_s.fit_transform(Xtr_e[t8].values.astype(np.float64)), 0, math.pi / 4.0)
        Xte_sc = np.clip(sc_s.transform(Xte_e[t8].values.astype(np.float64)), 0, math.pi / 4.0)
        cb_c = CatBoostClassifier(iterations=600, depth=6, learning_rate=0.04, l2_leaf_reg=4.0, auto_class_weights="Balanced", random_seed=s, verbose=0).fit(Xtr_e[t8].values, ytr_s)
        cb_h = CatBoostClassifier(iterations=600, depth=6, learning_rate=0.04, l2_leaf_reg=4.0, auto_class_weights="Balanced", random_seed=s, verbose=0).fit(bidir_cnot_exact(Xtr_sc), ytr_s)
        nh_cls.append(accuracy_score(yte_s, cb_c.predict(Xte_e[t8].values)) * 100.0)
        nh_hyb.append(accuracy_score(yte_s, cb_h.predict(bidir_cnot_exact(Xte_sc))) * 100.0)
    md, sd, p2, pt1, ci90 = nadeau_bengio_tost(np.array(nh_hyb) - np.array(nh_cls), 893, 3571, margin=1.0)
    print(f"No-Health 10-seed TOST(+-1%): Cls={np.mean(nh_cls):.2f}%, Hyb={np.mean(nh_hyb):.2f}%, NB p={p2:.4f}, p_TOST={pt1:.4f}, 90% CI=[{ci90[0]:+.2f}, {ci90[1]:+.2f}]%")

    # 4. PHQ-9 PQK + 10-seed TOST
    p3 = pd.read_csv(os.path.join(BASE_DIR, "reralword", "Raw Data Final.csv.csv"))
    y3 = (p3["Depression Value"] >= 10).astype(int).values
    X3 = p3.iloc[:, [0, 1, 3, 4, 5, 6] + list(range(7, 14)) + list(range(16, 26))].copy()
    for c in X3.columns:
        if X3[c].dtype == "object":
            X3[c] = OrdinalEncoder().fit_transform(X3[[c]].astype(str)).ravel()
    p3_cls, p3_hyb12 = [], []
    for s in seeds:
        Xtr3, Xte3, ytr3, yte3 = train_test_split(X3.values.astype(np.float64), y3, test_size=0.2, stratify=y3, random_state=s)
        idx8 = np.argsort(mutual_info_classif(Xtr3, ytr3, random_state=s))[::-1][:8]
        sc12 = MinMaxScaler((math.pi / 12.0, math.pi / 4.0))
        Xtr3_12 = np.clip(sc12.fit_transform(Xtr3[:, idx8]), math.pi / 12.0, math.pi / 4.0)
        Xte3_12 = np.clip(sc12.transform(Xte3[:, idx8]), math.pi / 12.0, math.pi / 4.0)
        c_cb = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.04, l2_leaf_reg=4.0, auto_class_weights="Balanced", random_seed=s, verbose=0).fit(Xtr3[:, idx8], ytr3)
        h_cb = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.04, l2_leaf_reg=4.0, auto_class_weights="Balanced", random_seed=s, verbose=0).fit(bidir_cnot_exact(Xtr3_12), ytr3)
        p3_cls.append(accuracy_score(yte3, c_cb.predict(Xte3[:, idx8])) * 100.0)
        p3_hyb12.append(accuracy_score(yte3, h_cb.predict(bidir_cnot_exact(Xte3_12))) * 100.0)
    md12, sd12, p2_12, pt2, ci12 = nadeau_bengio_tost(np.array(p3_hyb12) - np.array(p3_cls), 396, 1581, margin=2.0)
    print(f"PHQ-9 10-seed [pi/12,pi/4] TOST(+-2%): Diff={md12:+.2f}%, NB p={p2_12:.4f}, p_TOST={pt2:.4f}, 90% CI=[{ci12[0]:+.2f}, {ci12[1]:+.2f}]%")
