"""Stage 4b: Layer-by-Layer Information Bottleneck Linear Probing & 256-D Cross-Embodiment Manifold."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn.functional as F

from eval_astra_bench.adapters import build_icl_inputs

from .data import TrajectoryRecord, parse_batch_token_spans
from .loader import MechInterpController


EPS = 1e-8


def _gpu_dual_ridge_loeo_progress(
    X: np.ndarray,
    y: np.ndarray,
    emb_ids: np.ndarray,
    device: str,
    alphas: Sequence[float] = (10.0, 100.0, 500.0, 2000.0, 8000.0),
) -> Dict[str, float]:
    """Zero-leakage Leave-One-Embodiment-Out (LOEO) Ridge regression using exact GPU dual Gram solves."""
    unique_embs = np.unique(emb_ids)
    N, D = X.shape
    preds_oof = np.zeros(N, dtype=np.float64)
    per_emb_r: List[float] = []

    X_t = torch.from_numpy(X).to(device=device, dtype=torch.float32)
    y_t = torch.from_numpy(y).to(device=device, dtype=torch.float32)

    for held_e in unique_embs:
        te_mask = (emb_ids == held_e)
        tr_mask = ~te_mask
        tr_idx = torch.from_numpy(np.where(tr_mask)[0]).to(device)
        te_idx = torch.from_numpy(np.where(te_mask)[0]).to(device)

        X_tr_raw = X_t[tr_idx]
        y_tr = y_t[tr_idx]
        X_te_raw = X_t[te_idx]

        # Train-only standardization
        mu = X_tr_raw.mean(dim=0, keepdim=True)
        sd = X_tr_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
        X_tr = (X_tr_raw - mu) / sd
        X_te = (X_te_raw - mu) / sd

        y_mean = y_tr.mean()
        yc_tr = y_tr - y_mean

        # Nested inner LOEO across training embodiments to pick regularization alpha cleanly
        tr_embs = emb_ids[tr_mask]
        uniq_inner = np.unique(tr_embs)
        K_tr = X_tr @ X_tr.T  # (N_tr, N_tr)

        best_alpha = float(alphas[len(alphas) // 2])
        if len(uniq_inner) >= 2:
            best_mse = float('inf')
            for alpha in alphas:
                # Scale alpha by feature dimension D so regularization strength is dimension-consistent
                eff_alpha = float(alpha) * (D / 256.0)
                mse_acc = 0.0
                cnt_acc = 0
                for in_e in uniq_inner:
                    va_m = torch.from_numpy(tr_embs == in_e).to(device)
                    it_m = ~va_m
                    K_sub = K_tr[it_m][:, it_m]
                    n_it = K_sub.shape[0]
                    reg_K = K_sub + eff_alpha * torch.eye(n_it, device=device, dtype=torch.float32)
                    dual_w = torch.linalg.solve(reg_K, yc_tr[it_m] + (y_mean - y_tr[it_m].mean()))
                    y_va_hat = y_tr[it_m].mean() + K_tr[va_m][:, it_m] @ dual_w
                    mse_acc += float(((y_va_hat - y_tr[va_m]) ** 2).sum().item())
                    cnt_acc += int(va_m.sum().item())
                mse_val = mse_acc / max(1, cnt_acc)
                if mse_val < best_mse:
                    best_mse = mse_val
                    best_alpha = float(alpha)

        eff_best = best_alpha * (D / 256.0)
        n_tr = K_tr.shape[0]
        dual_coef = torch.linalg.solve(
            K_tr + eff_best * torch.eye(n_tr, device=device, dtype=torch.float32),
            yc_tr,
        )
        y_te_hat = (y_mean + (X_te @ X_tr.T) @ dual_coef).clamp(-0.25, 1.25).cpu().numpy()
        preds_oof[te_mask] = y_te_hat

        y_te_np = y[te_mask]
        if len(y_te_np) >= 4 and np.std(y_te_np) > 1e-6 and np.std(y_te_hat) > 1e-6:
            pr = float(pearsonr(y_te_np, y_te_hat)[0])
            if not np.isnan(pr):
                per_emb_r.append(pr)

    oof_r2 = float(r2_score(y, preds_oof))
    oof_mae = 100.0 * float(np.mean(np.abs(y - np.clip(preds_oof, 0.0, 1.0))))
    oof_r = float(pearsonr(y, preds_oof)[0]) if (np.std(y) > 1e-6 and np.std(preds_oof) > 1e-6) else 0.0
    return {
        'loeo_r2': oof_r2,
        'loeo_pearson_r': 0.0 if np.isnan(oof_r) else oof_r,
        'loeo_per_emb_mean_r': float(np.mean(per_emb_r)) if per_emb_r else 0.0,
        'loeo_mae_pct': oof_mae,
    }


def _gpu_logreg_grouped_cv(
    X: np.ndarray,
    y_cls: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    device: str,
    l2_penalty: float = 1.0,
    pca_dim: int | None = None,
) -> Dict[str, float]:
    """Trajectory-grouped Multinomial Logistic Regression on GPU (zero frame leakage across videos)."""
    uniq_classes, y_enc = np.unique(y_cls, return_inverse=True)
    num_classes = len(uniq_classes)
    if num_classes < 2:
        return {'acc': 100.0, 'macro_f1': 100.0}

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    N, D = X.shape
    preds_oof = np.zeros(N, dtype=np.int64)

    X_all_t = torch.from_numpy(X).to(device=device, dtype=torch.float32)
    y_all_t = torch.from_numpy(y_enc).to(device=device, dtype=torch.long)

    for tr_np, te_np in sgkf.split(X, y_enc, groups):
        tr_idx = torch.from_numpy(tr_np).to(device)
        te_idx = torch.from_numpy(te_np).to(device)

        X_tr = X_all_t[tr_idx]
        y_tr = y_all_t[tr_idx]
        X_te = X_all_t[te_idx]

        # Train-only standardization + L2 unit normalization so scale differences across layers cannot skew L2 penalty
        mu = X_tr.mean(dim=0, keepdim=True)
        sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-6)
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd

        if pca_dim is not None and min(X_tr.shape[0] - 1, X_tr.shape[1]) > pca_dim:
            # Train-only exact SVD top-k subspace projection (equalizes dimensionality across 5120-D vs 256-D!)
            _, _, Vh = torch.linalg.svd(X_tr, full_matrices=False)
            basis = Vh[:pca_dim].T  # (D, pca_dim)
            X_tr = X_tr @ basis
            X_te = X_te @ basis

        X_tr = F.normalize(X_tr, p=2, dim=-1)
        X_te = F.normalize(X_te, p=2, dim=-1)

        if pca_dim is None and X_tr.shape[1] > X_tr.shape[0]:
            # Exact Representer Theorem orthonormal basis: W* lies strictly in rowspace(X_tr), preserving all inner products & L2 norm
            _, _, Vh = torch.linalg.svd(X_tr, full_matrices=False)
            X_tr = X_tr @ Vh.T
            X_te = X_te @ Vh.T

        X_tr_cpu = X_tr.cpu().numpy()
        X_te_cpu = X_te.cpu().numpy()
        y_tr_cpu = y_enc[tr_np]
        clf = LogisticRegression(C=1.0 / max(float(l2_penalty), 1e-6), solver='lbfgs', max_iter=250)
        clf.fit(X_tr_cpu, y_tr_cpu)
        preds_oof[te_np] = clf.predict(X_te_cpu)

    acc = 100.0 * float(np.mean(preds_oof == y_enc))
    mf1 = 100.0 * float(f1_score(y_enc, preds_oof, average='macro'))
    return {'acc': acc, 'macro_f1': mf1}


def _eta_squared(X_unit: np.ndarray, labels: np.ndarray) -> float:
    """Parameter-free fraction of total representation variance explained by group centroids."""
    grand_mean = X_unit.mean(axis=0, keepdims=True)
    ss_tot = float(((X_unit - grand_mean) ** 2).sum())
    if ss_tot < EPS:
        return 0.0
    ss_btw = 0.0
    for g in np.unique(labels):
        m = (labels == g)
        n_g = int(m.sum())
        if n_g > 0:
            diff = X_unit[m].mean(axis=0) - grand_mean[0]
            ss_btw += n_g * float((diff * diff).sum())
    return float(ss_btw / ss_tot)


def _cross_embodiment_progress_similarity_matrix(
    X: np.ndarray,
    y_prog: np.ndarray,
    emb_ids: np.ndarray,
    outcomes: np.ndarray,
    num_bins: int = 10,
) -> Dict:
    """Compute 10x10 cross-embodiment cosine similarity matrix ordered by ground-truth progress."""
    # Restrict to non-failed trajectories or use true progress value directly (use all frames with true progress y_prog)
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=-1, keepdims=True)
    X_norm = Xc / np.maximum(norms, EPS)

    bins = np.clip((y_prog * num_bins).astype(int), 0, num_bins - 1)
    uniq_embs = sorted(np.unique(emb_ids).tolist())

    # Mean normalized vector per (embodiment, progress_bin)
    centroids: Dict[Tuple[str, int], np.ndarray] = {}
    for e in uniq_embs:
        for b in range(num_bins):
            m = (emb_ids == e) & (bins == b)
            if m.any():
                v = X_norm[m].mean(axis=0)
                nv = np.linalg.norm(v)
                if nv > EPS:
                    centroids[(e, b)] = v / nv

    mat_sum = np.zeros((num_bins, num_bins), dtype=np.float64)
    mat_cnt = np.zeros((num_bins, num_bins), dtype=np.float64)
    for i, e1 in enumerate(uniq_embs):
        for j, e2 in enumerate(uniq_embs):
            if e1 == e2:
                continue
            for b1 in range(num_bins):
                v1 = centroids.get((e1, b1))
                if v1 is None:
                    continue
                for b2 in range(num_bins):
                    v2 = centroids.get((e2, b2))
                    if v2 is None:
                        continue
                    mat_sum[b1, b2] += float(np.dot(v1, v2))
                    mat_cnt[b1, b2] += 1.0

    sim_mat = np.divide(mat_sum, np.maximum(mat_cnt, 1.0))
    valid = mat_cnt > 0
    near_mask = valid & (np.abs(np.arange(num_bins)[:, None] - np.arange(num_bins)[None, :]) <= 1)
    far_mask = valid & (np.abs(np.arange(num_bins)[:, None] - np.arange(num_bins)[None, :]) >= 3)
    diag_mask = valid & np.eye(num_bins, dtype=bool)

    diag_mean = float(sim_mat[diag_mask].mean()) if diag_mask.any() else 0.0
    near_mean = float(sim_mat[near_mask].mean()) if near_mask.any() else 0.0
    far_mean = float(sim_mat[far_mask].mean()) if far_mask.any() else 0.0

    return {
        'num_bins': num_bins,
        'matrix': sim_mat.tolist(),
        'diag_cosine': diag_mean,
        'near_band_cosine': near_mean,
        'far_offdiag_cosine': far_mean,
        'diagonal_alignment_margin': float(near_mean - far_mean),
    }


def run_stage4b_layerwise_probing(
    model,
    processor,
    cfg,
    ctrl: MechInterpController,
    report: dict,
    probe_trajectories: Sequence[TrajectoryRecord],
    probe_meta: Dict[str, Dict[str, str]],
    batch_size: int = 16,
) -> Dict:
    """Extract residual stream & 256-D projection states across all layers and run Information Bottleneck probes."""
    device = str(next(model.parameters()).device)
    disable_lora = bool(report.get('default_disable_lora', False))

    ref_img_cache: Dict[str, List] = {}
    qpos_chunks: Dict[str, List[np.ndarray]] = {}
    qvis_chunks: Dict[str, List[np.ndarray]] = {}

    traj_ids: List[str] = []
    embodiments: List[str] = []
    viewpoints: List[str] = []
    cohorts: List[str] = []
    outcomes: List[str] = []
    gt_progs: List[float] = []
    pred_progs: List[float] = []

    for traj in probe_trajectories:
        gid = traj.group_id
        ref = traj.reference
        num_refs = len(ref.progress)
        if gid not in ref_img_cache:
            ref_img_cache[gid] = traj.load_reference_images()
        ref_imgs = ref_img_cache[gid]
        all_qrys = traj.load_query_images()

        # Exclude exact reference keyframes if traj itself is the reference trajectory (e.g. cucumber_1)
        skip_set = set(ref.frame_indices) if traj.is_reference_trajectory else set()
        valid_f_indices = [fi for fi in range(traj.num_frames) if fi not in skip_set]
        meta = probe_meta[traj.trajectory_id]

        for start in range(0, len(valid_f_indices), batch_size):
            f_slice = valid_f_indices[start:start + batch_size]
            bsz = len(f_slice)
            sub_qrys = [all_qrys[fi] for fi in f_slice]

            batch = build_icl_inputs(
                processor,
                traj.instruction,
                ref_imgs,
                sub_qrys,
                cfg.data.max_keyframes,
                cfg.data.max_pixels,
                reference_progress=ref.progress,
            )
            spans = parse_batch_token_spans(processor, batch['input_ids'], batch['attention_mask'], num_refs)
            gpu_batch = {k: v.to(device) for k, v in batch.items()}

            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                with ctrl.session(
                    spans=spans,
                    attention_mask_2d=gpu_batch['attention_mask'],
                    capture_layer_states=True,
                    use_custom_attn_backend=False,
                    disable_lora=disable_lora,
                ):
                    logits = model(**gpu_batch)['logits'].float()
                    probs = logits.softmax(dim=-1)[:, :num_refs]
                    scale = torch.tensor(ref.progress, dtype=torch.float32, device=device)
                    preds_b = (probs * scale).sum(dim=-1).cpu().tolist()

            for site, vec_t in ctrl.captured_layer_states.get('qpos', {}).items():
                qpos_chunks.setdefault(site, []).append(vec_t.numpy())
            for site, vec_t in ctrl.captured_layer_states.get('qvis_mean', {}).items():
                qvis_chunks.setdefault(site, []).append(vec_t.numpy())

            for k_i, fi in enumerate(f_slice):
                traj_ids.append(traj.trajectory_id)
                embodiments.append(meta['embodiment'])
                viewpoints.append(meta['viewpoint'])
                cohorts.append(meta['cohort'])
                outcomes.append(traj.terminal_outcome)
                gt_progs.append(float(traj.progress[fi]))
                pred_progs.append(float(preds_b[k_i]))

    traj_arr = np.asarray(traj_ids)
    emb_arr = np.asarray(embodiments)
    view_arr = np.asarray(viewpoints)
    cohort_arr = np.asarray(cohorts)
    outcome_arr = np.asarray(outcomes)
    y_prog = np.asarray(gt_progs, dtype=np.float64)
    y_pred = np.asarray(pred_progs, dtype=np.float64)
    prog_bins = np.clip((y_prog * 10).astype(int), 0, 9)

    # Precompute clean masks for subgroup probes
    cuc_mask = (cohort_arr == 'cucumber_3emb')
    ood5_mask = (cohort_arr == 'ood_5robot')

    # Multi-trajectory viewpoints (>= 2 distinct trajectories per viewpoint class)
    vp_traj_counts: Counter = Counter()
    for tid_u in np.unique(traj_arr):
        vp_u = view_arr[traj_arr == tid_u][0]
        vp_traj_counts[vp_u] += 1
    valid_vp_mask = np.isin(view_arr, [vp for vp, cnt in vp_traj_counts.items() if cnt >= 2])

    # Within-robot viewpoint masks (holding robot embodiment strictly fixed!)
    within_robot_masks = []
    for r_name in ('xarm', 'franka', 'trossen'):
        rm = (emb_arr == r_name) & valid_vp_mask
        if len(np.unique(view_arr[rm])) >= 3:
            within_robot_masks.append((r_name, rm))

    # Order sites canonically: input_embed -> layer_00..layer_{L-1} -> final_norm -> query_proj
    layer_sites = sorted([s for s in qpos_chunks.keys() if s.startswith('layer_')])
    num_layers = len(layer_sites)
    ordered_qpos_sites = ['input_embed', *layer_sites, 'final_norm', 'query_proj']

    def _norm_depth(site: str) -> float:
        if site == 'input_embed':
            return 0.0
        if site.startswith('layer_'):
            idx = int(site.split('_')[1])
            return float(idx + 1) / float(num_layers)
        if site == 'final_norm':
            return 1.02
        if site == 'query_proj':
            return 1.08
        return 1.0

    qpos_curve: List[Dict] = []
    for site in ordered_qpos_sites:
        if site not in qpos_chunks:
            continue
        X = np.concatenate(qpos_chunks[site], axis=0)  # (N, D)
        D = int(X.shape[1])

        # Centered L2-normalized representation for parameter-free variance share
        Xc = X - X.mean(axis=0, keepdims=True)
        X_unit = Xc / np.maximum(np.linalg.norm(Xc, axis=-1, keepdims=True), EPS)

        # 1. Cross-Embodiment Progress LOEO R^2 (8 embodiments + Cucumber 3 embodiments)
        prog_all = _gpu_dual_ridge_loeo_progress(X, y_prog, emb_arr, device=device)
        prog_cuc = _gpu_dual_ridge_loeo_progress(X[cuc_mask], y_prog[cuc_mask], emb_arr[cuc_mask], device=device)

        # 2. Embodiment Readability (Trajectory-grouped CV: full dim + PCA-128 bottleneck matched!)
        emb8_full = _gpu_logreg_grouped_cv(X, emb_arr, traj_arr, n_splits=2, device=device, l2_penalty=1.0, pca_dim=None)
        emb8_pca = _gpu_logreg_grouped_cv(X, emb_arr, traj_arr, n_splits=2, device=device, l2_penalty=2.0, pca_dim=128)
        emb5_ood = _gpu_logreg_grouped_cv(X[ood5_mask], emb_arr[ood5_mask], traj_arr[ood5_mask], n_splits=5, device=device, l2_penalty=1.0, pca_dim=128)
        emb3_cuc = _gpu_logreg_grouped_cv(X[cuc_mask], emb_arr[cuc_mask], traj_arr[cuc_mask], n_splits=2, device=device, l2_penalty=2.0, pca_dim=64)

        # 3. Viewpoint / Scene Readability (20-way + strictly within-robot!)
        vp20_full = _gpu_logreg_grouped_cv(X[valid_vp_mask], view_arr[valid_vp_mask], traj_arr[valid_vp_mask], n_splits=2, device=device, l2_penalty=1.0, pca_dim=None)
        vp20_pca = _gpu_logreg_grouped_cv(X[valid_vp_mask], view_arr[valid_vp_mask], traj_arr[valid_vp_mask], n_splits=2, device=device, l2_penalty=2.0, pca_dim=128)

        within_vp_accs = []
        within_vp_pca_accs = []
        for _, rm in within_robot_masks:
            w_f = _gpu_logreg_grouped_cv(X[rm], view_arr[rm], traj_arr[rm], n_splits=2, device=device, l2_penalty=1.0, pca_dim=None)
            w_p = _gpu_logreg_grouped_cv(X[rm], view_arr[rm], traj_arr[rm], n_splits=2, device=device, l2_penalty=2.0, pca_dim=64)
            within_vp_accs.append(w_f['acc'])
            within_vp_pca_accs.append(w_p['acc'])

        # 4. Intrinsic Variance Share (eta^2)
        eta_prog = _eta_squared(X_unit, prog_bins)
        eta_emb8 = _eta_squared(X_unit, emb_arr)
        eta_emb_cuc = _eta_squared(X_unit[cuc_mask], emb_arr[cuc_mask])
        eta_prog_cuc = _eta_squared(X_unit[cuc_mask], prog_bins[cuc_mask])
        eta_vp20 = _eta_squared(X_unit[valid_vp_mask], view_arr[valid_vp_mask])

        qpos_curve.append({
            'site': site,
            'norm_depth': _norm_depth(site),
            'dim': D,
            'is_full_attn_layer': (
                site.startswith('layer_') and int(site.split('_')[1]) in ctrl.full_attn_layer_indices
            ),
            'loeo_progress_r2_all8': prog_all['loeo_r2'],
            'loeo_progress_r_all8': prog_all['loeo_pearson_r'],
            'loeo_progress_per_emb_r_all8': prog_all['loeo_per_emb_mean_r'],
            'loeo_progress_mae_all8': prog_all['loeo_mae_pct'],
            'loeo_progress_r2_cucumber3': prog_cuc['loeo_r2'],
            'loeo_progress_r_cucumber3': prog_cuc['loeo_pearson_r'],
            'embodiment_8way_acc': emb8_full['acc'],
            'embodiment_8way_pca128_acc': emb8_pca['acc'],
            'embodiment_5robot_5fold_pca128_acc': emb5_ood['acc'],
            'cucumber_3emb_pca64_acc': emb3_cuc['acc'],
            'viewpoint_20way_acc': vp20_full['acc'],
            'viewpoint_20way_pca128_acc': vp20_pca['acc'],
            'within_robot_viewpoint_acc': float(np.mean(within_vp_accs)) if within_vp_accs else 0.0,
            'within_robot_viewpoint_pca64_acc': float(np.mean(within_vp_pca_accs)) if within_vp_pca_accs else 0.0,
            'eta2_progress_all8': eta_prog,
            'eta2_embodiment_all8': eta_emb8,
            'eta2_viewpoint_20way': eta_vp20,
            'eta2_progress_cucumber3': eta_prog_cuc,
            'eta2_embodiment_cucumber3': eta_emb_cuc,
            'snr_prog_over_emb_all8': float(eta_prog / max(eta_emb8, EPS)),
            'snr_prog_over_emb_cucumber3': float(eta_prog_cuc / max(eta_emb_cuc, EPS)),
        })

    # Also evaluate Vision Patch Stream (qvis_mean) on sampled layers + final_norm as baseline reference
    sampled_qvis_sites = ['input_embed']
    step = max(1, num_layers // 9)
    for idx in range(0, num_layers, step):
        sampled_qvis_sites.append(f'layer_{idx:02d}')
    if f'layer_{num_layers - 1:02d}' not in sampled_qvis_sites:
        sampled_qvis_sites.append(f'layer_{num_layers - 1:02d}')
    sampled_qvis_sites.append('final_norm')

    qvis_curve: List[Dict] = []
    for site in sampled_qvis_sites:
        if site not in qvis_chunks:
            continue
        Xv = np.concatenate(qvis_chunks[site], axis=0)
        Xc = Xv - Xv.mean(axis=0, keepdims=True)
        Xv_unit = Xc / np.maximum(np.linalg.norm(Xc, axis=-1, keepdims=True), EPS)

        prog_v = _gpu_dual_ridge_loeo_progress(Xv, y_prog, emb_arr, device=device)
        emb8_v = _gpu_logreg_grouped_cv(Xv, emb_arr, traj_arr, n_splits=2, device=device, l2_penalty=2.0, pca_dim=128)
        vp20_v = _gpu_logreg_grouped_cv(Xv[valid_vp_mask], view_arr[valid_vp_mask], traj_arr[valid_vp_mask], n_splits=2, device=device, l2_penalty=2.0, pca_dim=128)
        qvis_curve.append({
            'site': site,
            'norm_depth': _norm_depth(site),
            'loeo_progress_r2_all8': prog_v['loeo_r2'],
            'embodiment_8way_pca128_acc': emb8_v['acc'],
            'viewpoint_20way_pca128_acc': vp20_v['acc'],
            'eta2_progress_all8': _eta_squared(Xv_unit, prog_bins),
            'eta2_embodiment_all8': _eta_squared(Xv_unit, emb_arr),
        })

    # Compute Cross-Embodiment Progress Similarity Matrices at 4 canonical checkpoints:
    # (1) Vision input_embed (qvis_mean), (2) Mid backbone layer (qpos), (3) final_norm (qpos), (4) query_proj 256-D
    mid_site = f'layer_{num_layers // 2:02d}'
    X_vis0 = np.concatenate(qvis_chunks['input_embed'], axis=0)
    X_mid = np.concatenate(qpos_chunks[mid_site], axis=0)
    X_fnorm = np.concatenate(qpos_chunks['final_norm'], axis=0)
    X_qproj = np.concatenate(qpos_chunks['query_proj'], axis=0)

    similarity_matrices = {
        'all8_embodiments': {
            'vision_input_qvis': _cross_embodiment_progress_similarity_matrix(X_vis0, y_prog, emb_arr, outcome_arr),
            'mid_backbone_qpos': _cross_embodiment_progress_similarity_matrix(X_mid, y_prog, emb_arr, outcome_arr),
            'final_norm_qpos': _cross_embodiment_progress_similarity_matrix(X_fnorm, y_prog, emb_arr, outcome_arr),
            'query_proj_256d': _cross_embodiment_progress_similarity_matrix(X_qproj, y_prog, emb_arr, outcome_arr),
        },
        'cucumber_3emb_human_yam_wuji': {
            'vision_input_qvis': _cross_embodiment_progress_similarity_matrix(
                X_vis0[cuc_mask], y_prog[cuc_mask], emb_arr[cuc_mask], outcome_arr[cuc_mask]
            ),
            'mid_backbone_qpos': _cross_embodiment_progress_similarity_matrix(
                X_mid[cuc_mask], y_prog[cuc_mask], emb_arr[cuc_mask], outcome_arr[cuc_mask]
            ),
            'final_norm_qpos': _cross_embodiment_progress_similarity_matrix(
                X_fnorm[cuc_mask], y_prog[cuc_mask], emb_arr[cuc_mask], outcome_arr[cuc_mask]
            ),
            'query_proj_256d': _cross_embodiment_progress_similarity_matrix(
                X_qproj[cuc_mask], y_prog[cuc_mask], emb_arr[cuc_mask], outcome_arr[cuc_mask]
            ),
        },
    }

    # Summarize peak-to-bottleneck compression deltas (Peak shallow/mid qpos -> query_proj 256-D)
    backbone_entries = [e for e in qpos_curve if e['site'].startswith('layer_')]
    peak_emb8_pca = max(e['embodiment_8way_pca128_acc'] for e in backbone_entries)
    peak_vp20_pca = max(e['viewpoint_20way_pca128_acc'] for e in backbone_entries)
    peak_wvp_pca = max(e['within_robot_viewpoint_pca64_acc'] for e in backbone_entries)
    peak_cuc_emb = max(e['cucumber_3emb_pca64_acc'] for e in backbone_entries)
    peak_eta_emb = max(e['eta2_embodiment_all8'] for e in backbone_entries)

    qp_entry = qpos_curve[-1]  # query_proj
    vis0_entry = qvis_curve[0]  # vision encoder output

    bottleneck_summary = {
        'num_samples': int(len(y_prog)),
        'num_trajectories': int(len(np.unique(traj_arr))),
        'num_embodiments': int(len(np.unique(emb_arr))),
        'num_viewpoints_ge2': int(len(np.unique(view_arr[valid_vp_mask]))),
        'model_head_gt_mae_pct': 100.0 * float(np.mean(np.abs(y_pred - y_prog))),
        'vision_input_emb8_pca128_acc': vis0_entry['embodiment_8way_pca128_acc'],
        'vision_input_vp20_pca128_acc': vis0_entry['viewpoint_20way_pca128_acc'],
        'vision_input_loeo_r2': vis0_entry['loeo_progress_r2_all8'],
        'peak_backbone_emb8_pca128_acc': peak_emb8_pca,
        'query_proj_emb8_pca128_acc': qp_entry['embodiment_8way_pca128_acc'],
        'emb8_drop_from_peak_pct': float(peak_emb8_pca - qp_entry['embodiment_8way_pca128_acc']),
        'peak_backbone_vp20_pca128_acc': peak_vp20_pca,
        'query_proj_vp20_pca128_acc': qp_entry['viewpoint_20way_pca128_acc'],
        'vp20_drop_from_peak_pct': float(peak_vp20_pca - qp_entry['viewpoint_20way_pca128_acc']),
        'peak_backbone_within_robot_vp_acc': peak_wvp_pca,
        'query_proj_within_robot_vp_acc': qp_entry['within_robot_viewpoint_pca64_acc'],
        'within_robot_vp_drop_from_peak_pct': float(peak_wvp_pca - qp_entry['within_robot_viewpoint_pca64_acc']),
        'peak_backbone_cucumber_3emb_acc': peak_cuc_emb,
        'query_proj_cucumber_3emb_acc': qp_entry['cucumber_3emb_pca64_acc'],
        'cucumber_3emb_drop_from_peak_pct': float(peak_cuc_emb - qp_entry['cucumber_3emb_pca64_acc']),
        'query_proj_loeo_r2_all8': qp_entry['loeo_progress_r2_all8'],
        'query_proj_loeo_r_all8': qp_entry['loeo_progress_r_all8'],
        'query_proj_loeo_r2_cucumber3': qp_entry['loeo_progress_r2_cucumber3'],
        'query_proj_loeo_r_cucumber3': qp_entry['loeo_progress_r_cucumber3'],
        'peak_backbone_eta2_embodiment': peak_eta_emb,
        'query_proj_eta2_embodiment': qp_entry['eta2_embodiment_all8'],
        'query_proj_eta2_progress': qp_entry['eta2_progress_all8'],
        'query_proj_snr_prog_over_emb': qp_entry['snr_prog_over_emb_all8'],
        'query_proj_cucumber_diag_margin': similarity_matrices['cucumber_3emb_human_yam_wuji']['query_proj_256d']['diagonal_alignment_margin'],
        'query_proj_all8_diag_margin': similarity_matrices['all8_embodiments']['query_proj_256d']['diagonal_alignment_margin'],
    }

    return {
        'bottleneck_summary': bottleneck_summary,
        'qpos_curve': qpos_curve,
        'qvis_curve': qvis_curve,
        'similarity_matrices': similarity_matrices,
    }
