import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

## VIASH START
par = {
    "input_train": "resources_test/task_denoising/cxg_immune_cell_atlas/train.h5ad",
    "output": "output_sceb_mcv.h5ad",
    "p_inner": 0.8,
    "knn": 5,
    "seed": 0,
}
meta = {
    "name": "sceb_mcv",
}
## VIASH END

def build_adaptive_diffusion_operator(
    X_counts: sp.csr_matrix,
    knn: int = 5,
    decay: float = 1.0,
    n_pca: int = 100,
    max_hvg: int = 4000,
    seed: int = 0,
) -> sp.csr_matrix:
    """Build symmetric adaptive-Gaussian kNN Markov diffusion operator P (float32)."""
    X_csr = X_counts.tocsr()
    n_cells, n_genes = X_csr.shape
    lib = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    inv_lib = np.where(lib > 0.0, 1.0 / lib, 0.0)

    X_sqrt = sp.diags(inv_lib) @ X_csr
    X_sqrt.data = np.sqrt(np.maximum(X_sqrt.data, 0.0))

    if n_cells * n_genes > 30_000_000 and n_genes > max_hvg:
        m1 = np.asarray(X_sqrt.mean(axis=0)).ravel()
        m2 = np.asarray(X_sqrt.power(2).mean(axis=0)).ravel()
        var = m2 - m1 * m1
        top = np.argpartition(var, -max_hvg)[-max_hvg:]
        Xd = X_sqrt[:, top].toarray().astype(np.float32)
    else:
        Xd = X_sqrt.toarray().astype(np.float32)

    Xd -= Xd.mean(axis=0, keepdims=True)
    n_comp = min(n_pca, n_cells - 1, Xd.shape[1] - 1)
    Z = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(Xd)

    k_max = min(3 * knn + 1, n_cells)
    nn = NearestNeighbors(n_neighbors=k_max, metric="euclidean", n_jobs=-1).fit(Z)
    dists, idxs = nn.kneighbors(Z)

    sigma = np.maximum(dists[:, min(knn, k_max - 1)], 1e-12)
    aff = np.exp(-((dists / sigma[:, None]) ** decay)).astype(np.float64)

    rows = np.repeat(np.arange(n_cells), k_max)
    cols = idxs.ravel()
    K = sp.csr_matrix((aff.ravel(), (rows, cols)), shape=(n_cells, n_cells))
    W = 0.5 * (K + K.T)
    rs = np.asarray(W.sum(axis=1)).ravel()
    P = sp.diags(np.where(rs > 0.0, 1.0 / rs, 0.0)) @ W
    return P.tocsr().astype(np.float32)


def _binomial_thin(X: sp.csr_matrix, p: float, seed: int = 0):
    rng = np.random.RandomState(seed)
    c = X.tocsr().copy()
    c.data = np.rint(c.data).astype(np.int64)
    c.eliminate_zeros()
    d_in = rng.binomial(c.data, p)
    d_val = c.data - d_in
    X_in = sp.csr_matrix((d_in.astype(np.float32), c.indices.copy(), c.indptr.copy()), shape=c.shape)
    X_val = sp.csr_matrix((d_val.astype(np.float32), c.indices.copy(), c.indptr.copy()), shape=c.shape)
    X_in.eliminate_zeros()
    X_val.eliminate_zeros()
    return X_in, X_val


def _compute_chunk_bases(
    P: sp.csr_matrix,
    X_chunk: np.ndarray,
    L_scales: list,
    total_L: float,
    scales=(1, 2, 4, 8, 16),
) -> list:
    """Compute Rao-Blackwell multi-scale pooled rates B^(t) = (P^t X) / (P^t L) for one gene chunk."""
    cur_X = X_chunk
    t_prev = 0
    bases = []
    for idx, t in enumerate(scales):
        for _ in range(t - t_prev):
            cur_X = P @ cur_X
        t_prev = t
        bases.append(cur_X * L_scales[idx])
    g_rate = (X_chunk.sum(axis=0, keepdims=True) / max(total_L, 1.0)).astype(np.float32)
    bases.append(np.broadcast_to(g_rate, X_chunk.shape))
    return bases


def _precompute_inv_L_scales(P: sp.csr_matrix, L: np.ndarray, scales=(1, 2, 4, 8, 16)) -> list:
    cur_L = L.astype(np.float32)
    t_prev = 0
    inv_Ls = []
    for t in scales:
        for _ in range(t - t_prev):
            cur_L = P @ cur_L
        t_prev = t
        inv_Ls.append(np.where(cur_L > 0.0, 1.0 / cur_L, 0.0).astype(np.float32))
    return inv_Ls


def denoise_eb_mcv(
    X_train: sp.csr_matrix,
    scales=(1, 2, 4, 8, 16),
    p_inner: float = 0.8,
    prior_strength: float = 1.0,
    knn: int = 5,
    decay: float = 1.0,
    n_pca: int = 100,
    chunk_genes: int = 2048,
    seed: int = 0,
    return_diagnostics: bool = False,
):
    """
    Self-Calibrated Per-Gene & Per-Cell Empirical Bayes Multi-Scale Diffusion (scEB-MCV).

    Parameters
    ----------
    X_train : scipy.sparse matrix (n_cells, n_genes)
        Raw observed UMI count matrix.
    scales : tuple of int
        Diffusion step scales included alongside the global gene mean.
    p_inner : float
        Binomial thinning fraction for inner MCV calibration (default 0.8).
    prior_strength : float
        Hierarchical Empirical Bayes Dirichlet shrinkage weight toward w_glob (default 1.0).
    chunk_genes : int
        Gene block size for memory-bounded CPU execution (keeps peak RAM < 1.5 GB even at 10k cells).

    Returns
    -------
    X_denoised : np.ndarray (n_cells, n_genes), float32/float64 non-negative denoised UMI counts
        (plus optional diagnostics dict if return_diagnostics=True).
    """
    X_csr = X_train.tocsr()
    n_cells, n_genes = X_csr.shape
    K = len(scales) + 1  # scales + global mean

    # 1. Inner disjoint MCV split on X_train ONLY
    X_in_sp, X_val_sp = _binomial_thin(X_csr, p=p_inner, seed=seed)
    L_in = np.asarray(X_in_sp.sum(axis=1)).ravel()[:, None].astype(np.float32)
    L_val = np.asarray(X_val_sp.sum(axis=1)).ravel()[:, None].astype(np.float32)
    total_L_in = float(L_in.sum())

    # 2. Inner diffusion operator P_in built on X_in ONLY (zero inner leakage)
    P_in = build_adaptive_diffusion_operator(X_in_sp, knn=knn, decay=decay, n_pca=n_pca, seed=seed)
    inv_L_in = _precompute_inv_L_scales(P_in, L_in, scales=scales)

    # Convert X_in and X_val to CSC once for fast gene-chunk slicing
    X_in_csc = X_in_sp.tocsc()
    X_val_csc = X_val_sp.tocsc()

    # Pass 1 (lightweight): estimate global optimal simplex weights w_glob & global alpha
    # using a deterministic stratified subset of up to 4000 genes (or all genes if <=4000)
    # so Pass 2 can fit all genes in a single chunked pass!
    alpha_grid = np.array([0.05, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0, 250.0, 1e6], dtype=np.float64)
    n_alpha = len(alpha_grid)

    # Accumulate B_nz across chunks for global w_glob (fast: X_val has ~2% nnz)
    X_val_coo = X_val_sp.tocoo()
    gene_val_sum = np.asarray(X_val_sp.sum(axis=0)).ravel().astype(np.float64)

    # First pass over gene chunks: collect sparse basis values at X_val nonzeros + column denoms
    denoms_all = np.empty((K, n_genes), dtype=np.float64)
    # To keep memory bounded even for 10k cells, sample up to 3000 expressed genes for w_glob!
    expr_genes = np.where(gene_val_sum > 0)[0]
    if expr_genes.size > 3000:
        rng_sub = np.random.RandomState(seed)
        sub_genes = np.sort(rng_sub.choice(expr_genes, size=3000, replace=False))
    else:
        sub_genes = expr_genes

    X_in_sub = X_in_csc[:, sub_genes].toarray().astype(np.float32)
    X_val_sub_coo = X_val_csc[:, sub_genes].tocoo()
    sr, sc_idx, sd = X_val_sub_coo.row, X_val_sub_coo.col, X_val_sub_coo.data.astype(np.float64)
    bases_sub = _compute_chunk_bases(P_in, X_in_sub, inv_L_in, total_L_in, scales=scales)
    B_sub_nz = np.vstack([b[sr, sc_idx].astype(np.float64) for b in bases_sub])
    denoms_sub_glob = np.array([float((L_val.T @ b).sum()) for b in bases_sub], dtype=np.float64)
    del X_in_sub, bases_sub

    w_glob = np.full(K, 1.0 / K, dtype=np.float64)
    eps = 1e-12
    for _ in range(25):
        mu_nz = w_glob @ B_sub_nz
        ratio_nz = sd / (mu_nz + eps)
        w_new = w_glob * ((B_sub_nz @ ratio_nz) / np.maximum(denoms_sub_glob, 1e-12))
        s = w_new.sum()
        w_glob = w_new / s if s > 0.0 else np.full(K, 1.0 / K)
    del B_sub_nz

    # Pass 2: Chunked per-gene Hierarchical EB simplex weights W[:, g] + per-gene alpha_g!
    W = np.empty((K, n_genes), dtype=np.float64)
    losses_all = np.empty((n_alpha, n_genes), dtype=np.float64)

    L_val_f64 = L_val.astype(np.float64)
    for g0 in range(0, n_genes, chunk_genes):
        g1 = min(g0 + chunk_genes, n_genes)
        ng = g1 - g0
        X_in_ch = X_in_csc[:, g0:g1].toarray().astype(np.float32)
        X_val_ch_coo = X_val_csc[:, g0:g1].tocoo()
        vr, vc, vd = X_val_ch_coo.row, X_val_ch_coo.col, X_val_ch_coo.data.astype(np.float64)

        bases_ch = _compute_chunk_bases(P_in, X_in_ch, inv_L_in, total_L_in, scales=scales)
        denoms_ch = np.vstack([(L_val_f64.T @ b.astype(np.float64)).ravel() for b in bases_ch])
        denoms_all[:, g0:g1] = denoms_ch

        B_nz = np.vstack([b[vr, vc].astype(np.float64) for b in bases_ch])
        W_ch = np.repeat(w_glob[:, None], ng, axis=1)
        for _ in range(15):
            mu_nz = np.sum(W_ch[:, vc] * B_nz, axis=0)
            ratio_nz = vd / (mu_nz + eps)
            W_new = np.empty_like(W_ch)
            for k in range(K):
                num_k = np.bincount(vc, weights=ratio_nz * B_nz[k], minlength=ng)
                W_new[k] = (W_ch[k] * num_k + prior_strength * w_glob[k]) / (denoms_ch[k] + prior_strength)
            s = W_new.sum(axis=0, keepdims=True)
            W_ch = np.where(s > 0.0, W_new / np.where(s > 0.0, s, 1.0), w_glob[:, None])
        W[:, g0:g1] = W_ch

        # Compute inner prior mu_ch (float32)
        mu_ch = np.zeros((n_cells, ng), dtype=np.float32)
        for k in range(K):
            mu_ch += bases_ch[k] * W_ch[k].astype(np.float32)[None, :]
        np.maximum(mu_ch, 0.0, out=mu_ch)
        del bases_ch, B_nz

        # Sparse-accelerated per-gene alpha_g Poisson NLL grid search
        L_in_mu = L_in * mu_ch
        X_in_nz = X_in_ch[vr, vc].astype(np.float64)
        mu_nz = mu_ch[vr, vc].astype(np.float64)
        L_in_mu_nz = L_in_mu[vr, vc].astype(np.float64)
        L_val_nz = L_val_f64[vr, 0]

        for a_idx, a in enumerate(alpha_grid):
            a32 = np.float32(a)
            lam_ch = mu_ch * (X_in_ch + a32) / (L_in_mu + a32)
            t1 = (L_val_f64.T @ lam_ch).ravel()
            pred_nz = L_val_nz * mu_nz * (X_in_nz + a) / (L_in_mu_nz + a)
            t2 = np.bincount(vc, weights=vd * np.log(pred_nz + 1e-6), minlength=ng)
            losses_all[a_idx, g0:g1] = t1 - t2

    glob_best_idx = int(np.argmin(losses_all.sum(axis=1)))
    best_idx = np.argmin(losses_all, axis=0)
    # Genes with < 3 validation UMIs fall back to global optimal alpha (prevents variance)
    best_idx = np.where(gene_val_sum >= 3.0, best_idx, glob_best_idx)
    best_alpha = alpha_grid[best_idx].astype(np.float32)

    del X_in_sp, X_val_sp, X_in_csc, X_val_csc, P_in

    # 3. Final full-depth pass on X_train in gene chunks!
    L_full = np.asarray(X_csr.sum(axis=1)).ravel()[:, None].astype(np.float32)
    total_L_full = float(L_full.sum())
    P_full = build_adaptive_diffusion_operator(X_csr, knn=knn, decay=decay, n_pca=n_pca, seed=seed)
    inv_L_full = _precompute_inv_L_scales(P_full, L_full, scales=scales)
    X_full_csc = X_csr.tocsc()

    X_out = np.empty((n_cells, n_genes), dtype=np.float32)
    for g0 in range(0, n_genes, chunk_genes):
        g1 = min(g0 + chunk_genes, n_genes)
        X_ch = X_full_csc[:, g0:g1].toarray().astype(np.float32)
        bases_ch = _compute_chunk_bases(P_full, X_ch, inv_L_full, total_L_full, scales=scales)
        mu_ch = np.zeros_like(X_ch)
        for k in range(K):
            mu_ch += bases_ch[k] * W[k, g0:g1].astype(np.float32)[None, :]
        np.maximum(mu_ch, 0.0, out=mu_ch)
        a_row = best_alpha[g0:g1][None, :]
        lam_ch = mu_ch * (X_ch + a_row) / (L_full * mu_ch + a_row)
        X_out[:, g0:g1] = L_full * lam_ch

    # Preserve exact cell library sizes
    lib_out = X_out.sum(axis=1, keepdims=True, dtype=np.float64)
    scale_fac = (L_full.astype(np.float64) / np.where(lib_out > 0.0, lib_out, 1.0)).astype(np.float32)
    X_out *= scale_fac
    np.maximum(X_out, 0.0, out=X_out)

    if return_diagnostics:
        diag = {
            "w_glob": w_glob,
            "W": W,
            "best_alpha": best_alpha,
            "glob_alpha": float(alpha_grid[glob_best_idx]),
            "scales": list(scales) + ["inf"],
        }
        return X_out, diag
    return X_out


print("Load data", flush=True)
input_train = ad.read_h5ad(par["input_train"])
X = input_train.layers["counts"]
X_sp = X if sp.issparse(X) else sp.csr_matrix(X)

print("Run scEB-MCV", flush=True)
denoised = denoise_eb_mcv(
    X_sp,
    p_inner=par["p_inner"],
    knn=par["knn"],
    seed=par["seed"],
)

print("Write output AnnData", flush=True)
output = ad.AnnData(
    obs=input_train.obs[[]],
    var=input_train.var[[]],
    uns={
        "dataset_id": input_train.uns["dataset_id"],
        "method_id": meta["name"],
    },
)
output.layers["denoised"] = denoised
output.write_h5ad(par["output"], compression="gzip")
