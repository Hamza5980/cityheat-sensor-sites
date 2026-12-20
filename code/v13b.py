"""v13b.py - settings v13 addendum 8 (config/settings_v13_addendum8_2026-12-19.json): native POD-QR placement and the
native modal reconstruction, with rank and penalty chosen by leave-one-night-out cross-validation inside the campaign.
Nothing here reads test-period data except the reconstruction itself, which never uses a target's own test record."""
import numpy as np
import cityheat as ch

LAMBDAS = [0.0, 0.01, 0.04, 0.25]          # K^2


def modal_fit(Xc):
    """campaign matrix (hours x candidates): site means and scaled spatial modes Psi = V S / sqrt(n_hours)"""
    mu = np.nanmean(Xc, 0); mu = np.where(np.isnan(mu), np.nanmean(mu), mu)
    A = np.where(np.isnan(Xc), 0.0, Xc - mu[None, :])
    U, s, Vt = np.linalg.svd(A, full_matrices=False); q = int((s > 1e-9 * max(s.max(), 1e-12)).sum())
    Psi = (Vt[:q].T * (s[:q] / np.sqrt(max(A.shape[0], 1)))[None, :])
    return mu, Psi, Vt[:q]


def native_qr(Xc, k):
    """first k pivots of QR with column pivoting on the leading k modes of the temporal-mean-removed campaign matrix"""
    from scipy.linalg import qr
    mu, Psi, Vt = modal_fit(Xc); r = min(k, Vt.shape[0])
    _, _, piv = qr(Vt[:max(r, 1)], pivoting=True, mode='economic'); S = [int(p) for p in piv[:k]]
    if len(S) < k:
        var = np.nanvar(Xc, 0); S += [int(c) for c in np.argsort(-np.where(np.isnan(var), -1, var)) if c not in S][:k - len(S)]
    return S


def _solver(A, lam):
    """matrix G with z = G y for min ||y - A z||^2 + lam ||z||^2 (minimum-norm least squares when lam = 0)"""
    if A.shape[0] == 0: return None
    if lam == 0: return np.linalg.pinv(A)
    r = A.shape[1]; return np.linalg.solve(A.T @ A + lam * np.eye(r), A.T)


def modal_resid(X, S, mu, Psi, r, lam):
    """residual (prediction - observation) of the modal reconstruction at every candidate; a chosen site is predicted
    from the other chosen sites reporting in that hour; NaN where no chosen site reports"""
    S = [int(s) for s in S]; N = X.shape[1]; r = int(min(r, Psi.shape[1])); P = Psi[:, :r]
    pred = np.full(X.shape, np.nan); Y = X[:, S] - mu[S][None, :]; M = ~np.isnan(Y)
    others = np.array([j for j in range(N) if j not in set(S)], dtype=int)
    keys = np.packbits(M, axis=1) if len(S) else np.zeros((X.shape[0], 1), np.uint8)
    _, grp = np.unique(keys, axis=0, return_inverse=True); grp = np.asarray(grp).ravel()
    for g in np.unique(grp):
        rows = np.where(grp == g)[0]; m = M[rows[0]]; idx = [S[i] for i in range(len(S)) if m[i]]
        if not idx: continue
        Ym = Y[np.ix_(rows, np.where(m)[0])]
        G = _solver(P[idx], lam); Z = G @ Ym.T
        if len(others): pred[np.ix_(rows, others)] = mu[others][None, :] + (P[others] @ Z).T
        for i, j in enumerate(S):
            if not m[i]:
                pred[rows, j] = mu[j] + P[j] @ Z; continue
            keep = [t for t in range(len(idx)) if idx[t] != j]
            if not keep: continue
            Gj = _solver(P[[idx[t] for t in keep]], lam); pred[rows, j] = mu[j] + P[j] @ (Gj @ Ym[:, keep].T)
    return pred - X


def modal_cv(Xc, nid_c, S, k, lambdas=LAMBDAS, folds=None):
    """leave-one-night-out choice of (r, lambda) inside one campaign; folds may be precomputed (list of (mask_train, mask_test, mu, Psi))"""
    if folds is None: folds = make_folds(Xc, nid_c)
    best = None
    for lam in sorted(lambdas, reverse=True):
        for r in range(1, k + 1):
            errs = []
            for tr, te, mu, Psi in folds:
                if r > Psi.shape[1]: errs = None; break
                errs.append(ch.score(modal_resid(Xc[te], S, mu, Psi, r, lam)))
            if errs is None: continue
            e = float(np.nanmean(errs))
            if best is None or e < best[0] - 1e-12 or (abs(e - best[0]) <= 1e-12 and (r, -lam) < (best[1], -best[2])): best = (e, r, lam)
    return best


def make_folds(Xc, nid_c):
    nights = np.unique(np.asarray(nid_c)); out = []
    for n in nights:
        te = np.asarray(nid_c) == n; tr = ~te
        mu, Psi, _ = modal_fit(Xc[tr]); out.append((tr, te, mu, Psi))
    return out
