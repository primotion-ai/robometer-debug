"""Generate publication-quality visualizations (Figures 6-10) for Batch 2 Object-Centricity & Invariance."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
    'figure.dpi': 180,
})

COLORS = {
    'base': '#7f8c8d',
    'temporal': '#e67e22',
    'yuheng': '#1f77b4',
    'clean': '#2c3e50',
    'mask_emb': '#27ae60',
    'mask_bg_emb': '#95a5a6',
    'mask_obj': '#d35400',
    'mask_bg_obj': '#bdc3c7',
    'mask_tfg': '#c0392b',
}


def _save_fig(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f'{stem}.png', bbox_inches='tight', dpi=220)
    fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_all_batch2_figures(
    stage3_all: Dict[str, Dict],
    stage4a_all: Dict[str, Dict],
    stage4b_all: Dict[str, Dict],
    out_dir: Path,
) -> None:
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Figure 6: Stage 3 SAM2 Semantic Region Cross-Image Attention Enrichment
    # =========================================================================
    fig = plt.figure(figsize=(15.5, 8.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.34)

    reg_short = ['Object', 'Container', 'Embod.', 'Backgnd']
    hm_models = [
        ('base_27b', 'Base-27B (LoRA Off)'),
        ('temporal_27b', 'Temporal-ICL-27B'),
        ('yuheng_27b', 'Yuheng-27B (Semantic ICL)'),
        ('yuheng_4b', 'Yuheng-4B (Semantic ICL)'),
    ]

    # Compute common color scale across 4x4 Hop-1 circuit-head enrichment matrices on Cucumber
    mats = []
    for mk, _ in hm_models:
        if mk in stage3_all:
            m4 = np.asarray(stage3_all[mk]['cucumber']['overall']['circuit_top5pct_pw_heads']['hop1_enrichment_matrix_4x4'])
            mats.append(m4)
    vmax_hm = max(2.5, float(np.percentile(np.concatenate([m.ravel() for m in mats]), 98)) if mats else 3.0)

    for col, (mk, title) in enumerate(hm_models):
        ax = fig.add_subplot(gs[0, col])
        if mk not in stage3_all:
            continue
        mat = np.asarray(stage3_all[mk]['cucumber']['overall']['circuit_top5pct_pw_heads']['hop1_enrichment_matrix_4x4'])
        im = ax.imshow(mat, cmap='YlOrRd', vmin=0.0, vmax=vmax_hm, aspect='equal')
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(reg_short, rotation=25, ha='right')
        ax.set_yticklabels(reg_short if col == 0 else [])
        if col == 0:
            ax.set_ylabel('Query Patch Region')
        ax.set_xlabel('Reference Patch Region')
        ax.set_title(f'{title}\nHop-1 Enrichment (Cucumber)')
        for r in range(4):
            for c in range(4):
                v = mat[r, c]
                ax.text(c, r, f'{v:.2f}x', ha='center', va='center',
                        color='white' if v > 0.58 * vmax_hm else '#1a1a1a', fontsize=8.0, fontweight='bold' if r == c == 0 else 'normal')
        if col == 3:
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('Area-Normalized Enrichment')

    # Bottom-Left (span 2 cols): Hop-1 & Hop-2 Object vs Embodiment Enrichment on Cucumber Cross-Embodiment
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    # Bottom-Right (span 2 cols): Hop-1 & Hop-2 Object vs Embodiment Enrichment on USC xArm OOD (27 Trajs)
    ax_b2 = fig.add_subplot(gs[1, 2:4])

    model_order = [
        ('base_4b', 'Base-4B'),
        ('temporal_4b', 'Temp-4B'),
        ('yuheng_4b', 'Yuheng-4B'),
        ('base_27b', 'Base-27B'),
        ('temporal_27b', 'Temp-27B'),
        ('yuheng_27b', 'Yuheng-27B'),
    ]
    present = [(mk, lbl) for mk, lbl in model_order if mk in stage3_all]
    xs = np.arange(len(present))
    bw = 0.20

    for ax_b, cohort_key, cohort_lbl in [
        (ax_b1, 'cucumber', 'Cucumber Cross-Embodiment (Human -> YAM / Wuji)'),
        (ax_b2, 'xarm', 'USC xArm OOD (27 Trajectories)'),
    ]:
        h1_obj = [stage3_all[mk][cohort_key]['overall']['circuit_top5pct_pw_heads']['hop1_obj_to_obj_enrichment'] for mk, _ in present]
        h1_emb = [stage3_all[mk][cohort_key]['overall']['circuit_top5pct_pw_heads']['hop1_emb_to_emb_enrichment'] for mk, _ in present]
        h2_obj = [stage3_all[mk][cohort_key]['overall']['circuit_top5pct_pw_heads']['hop2_ref_obj_enrichment'] for mk, _ in present]
        h2_emb = [stage3_all[mk][cohort_key]['overall']['circuit_top5pct_pw_heads']['hop2_ref_emb_enrichment'] for mk, _ in present]

        ax_b.bar(xs - 1.5 * bw, h1_obj, width=bw, color='#2ecc71', edgecolor='black', linewidth=0.5, label='Hop-1 Obj -> Obj')
        ax_b.bar(xs - 0.5 * bw, h1_emb, width=bw, color='#e74c3c', edgecolor='black', linewidth=0.5, alpha=0.82, label='Hop-1 Emb -> Emb')
        ax_b.bar(xs + 0.5 * bw, h2_obj, width=bw, color='#1f77b4', edgecolor='black', linewidth=0.5, label='Hop-2 qpos -> Ref Obj')
        ax_b.bar(xs + 1.5 * bw, h2_emb, width=bw, color='#f39c12', edgecolor='black', linewidth=0.5, alpha=0.85, label='Hop-2 qpos -> Ref Emb')
        ax_b.axhline(1.0, color='gray', linestyle='--', linewidth=1.0, label='Area-Proportional Null (1.0x)')
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels([lbl for _, lbl in present])
        ax_b.set_ylabel('Spatial Attention Enrichment (x Area Null)')
        ax_b.set_ylim(0, max(max(h1_obj), max(h1_emb), max(h2_obj), max(h2_emb)) * 1.28)
        ax_b.set_title(f'{cohort_lbl}: Circuit-Head Selectivity')
        ax_b.grid(True, axis='y', alpha=0.25)
        ax_b.legend(ncol=2, loc='upper left', fontsize=7.6)

    _save_fig(fig, fig_dir, 'fig6_sam2_region_attention_enrichment')

    # =========================================================================
    # Figure 7: Stage 4a Counterfactual Semantic Occlusion (Quantitative)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.8))

    cond_specs = [
        ('clean', 'Clean', '#34495e'),
        ('mask_embodiment', 'Mask Embod.\n(Arm/Hand)', '#27ae60'),
        ('mask_bg_emb_matched', 'Area-Matched\nBG (Emb)', '#95a5a6'),
        ('mask_object', 'Mask Object', '#e67e22'),
        ('mask_task_fg', 'Mask Obj+Cont\n(Arm Only)', '#c0392b'),
    ]

    # Top-Left: USC xArm GT MAE (%) across models & conditions
    ax = axes[0, 0]
    m_groups = [('temporal_4b', 'Temp-4B'), ('yuheng_4b', 'Yuheng-4B'), ('temporal_27b', 'Temp-27B'), ('yuheng_27b', 'Yuheng-27B')]
    m_groups = [(m, l) for m, l in m_groups if m in stage4a_all]
    xg = np.arange(len(m_groups))
    w_c = 0.15
    for ci, (ck, clbl, ccol) in enumerate(cond_specs):
        vals = [stage4a_all[mk]['xarm']['conditions'][ck]['gt_mae_pct'] for mk, _ in m_groups]
        ax.bar(xg + (ci - 2) * w_c, vals, width=w_c, label=clbl.replace('\n', ' '), color=ccol, edgecolor='black', linewidth=0.5)
    ax.set_xticks(xg)
    ax.set_xticklabels([l for _, l in m_groups])
    ax.set_ylabel('Ground-Truth Progress MAE (%) [Lower = Better]')
    ax.set_ylim(0, 34.5)
    ax.set_title('USC xArm OOD (832 Frames): GT Error Under Counterfactual Masking')
    ax.grid(True, axis='y', alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2)

    # Top-Right: Per-1%-Pixel-Area Causal Sensitivity (Object vs Embodiment) on xArm & Cucumber
    ax = axes[0, 1]
    all6 = [(m, l) for m, l in model_order if m in stage4a_all]
    x6 = np.arange(len(all6))
    bw6 = 0.20
    xarm_obj_s = [stage4a_all[m]['xarm']['conditions']['mask_object']['drift_per_1pct_area'] for m, _ in all6]
    xarm_emb_s = [stage4a_all[m]['xarm']['conditions']['mask_embodiment']['drift_per_1pct_area'] for m, _ in all6]
    cuc_obj_s = [stage4a_all[m]['cucumber']['conditions']['mask_object']['drift_per_1pct_area'] for m, _ in all6]
    cuc_emb_s = [stage4a_all[m]['cucumber']['conditions']['mask_embodiment']['drift_per_1pct_area'] for m, _ in all6]

    ax.bar(x6 - 1.5 * bw6, cuc_obj_s, width=bw6, color='#d35400', edgecolor='black', linewidth=0.5, label='Cucumber: Mask Object / 1% Area')
    ax.bar(x6 - 0.5 * bw6, cuc_emb_s, width=bw6, color='#2ecc71', edgecolor='black', linewidth=0.5, label='Cucumber: Mask Embod. / 1% Area')
    ax.bar(x6 + 0.5 * bw6, xarm_obj_s, width=bw6, color='#e67e22', alpha=0.85, edgecolor='black', linewidth=0.5, label='xArm: Mask Object / 1% Area')
    ax.bar(x6 + 1.5 * bw6, xarm_emb_s, width=bw6, color='#1abc9c', alpha=0.85, edgecolor='black', linewidth=0.5, label='xArm: Mask Embod. / 1% Area')
    ax.set_xticks(x6)
    ax.set_xticklabels([l for _, l in all6])
    ax.set_ylabel('Prediction Drift (%) per 1% Masked Image Area')
    ax.set_ylim(0, 38.0)
    ax.set_title('Pixel-Density Causal Sensitivity: Object State vs. Embodiment')
    ax.grid(True, axis='y', alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2)

    # Bottom-Left: Cross-Embodiment Cucumber Robot Success Terminal Progress (%) across Counterfactuals
    ax = axes[1, 0]
    c_modes = [
        ('clean', 'Clean', '#2c3e50'),
        ('mask_embodiment', 'Mask Gripper/Hand\n(Only Obj+Crate)', '#27ae60'),
        ('mask_object', 'Mask Cucumber', '#e67e22'),
        ('mask_task_fg', 'Mask Cucumber+Crate\n(Only Arm Motion)', '#c0392b'),
    ]
    for ci, (ck, clbl, ccol) in enumerate(c_modes):
        vals = [
            stage4a_all[mk]['cucumber']['cucumber_breakdown']['cross_emb_success_robots'][ck]['terminal_progress_pct']
            for mk, _ in m_groups
        ]
        ax.bar(xg + (ci - 1.5) * 0.18, vals, width=0.18, label=clbl.replace('\n', ' '), color=ccol, edgecolor='black', linewidth=0.5)
    ax.set_xticks(xg)
    ax.set_xticklabels([l for _, l in m_groups])
    ax.set_ylabel('Mean Terminal Predicted Progress (f=26..31, %)')
    ax.set_title('Cross-Embodiment Robot Success (YAM & Wuji): Terminal Progress')
    ax.set_ylim(0, 122)
    ax.grid(True, axis='y', alpha=0.25)
    ax.legend(fontsize=7.6, loc='upper right')

    # Bottom-Right: Excess Drift Over Area-Matched Background Patch (xArm OOD)
    ax = axes[1, 1]
    ex_obj = [stage4a_all[m]['xarm']['causal_specificity']['excess_drift_object_over_bg_pct'] for m, _ in all6]
    ex_emb = [stage4a_all[m]['xarm']['causal_specificity']['excess_drift_embodiment_over_bg_pct'] for m, _ in all6]
    tfg_dr = [stage4a_all[m]['xarm']['conditions']['mask_task_fg']['high_prog_drop_pct'] for m, _ in all6]
    emb_dr = [stage4a_all[m]['xarm']['conditions']['mask_embodiment']['high_prog_drop_pct'] for m, _ in all6]

    ax.bar(x6 - 1.5 * bw6, ex_obj, width=bw6, color='#d35400', edgecolor='black', linewidth=0.5, label='Net Drift: Mask Obj - Matched BG')
    ax.bar(x6 - 0.5 * bw6, ex_emb, width=bw6, color='#27ae60', edgecolor='black', linewidth=0.5, label='Net Drift: Mask Emb - Matched BG')
    ax.bar(x6 + 0.5 * bw6, tfg_dr, width=bw6, color='#c0392b', edgecolor='black', linewidth=0.5, label='High-Prog Drop: Mask Obj+Cont')
    ax.bar(x6 + 1.5 * bw6, emb_dr, width=bw6, color='#16a085', edgecolor='black', linewidth=0.5, label='High-Prog Drop: Mask Emb')
    ax.axhline(0.0, color='black', linewidth=0.8)
    ax.set_xticks(x6)
    ax.set_xticklabels([l for _, l in all6])
    ax.set_ylabel('Progress Shift / Excess Drift (%)')
    ax.set_ylim(-6.0, 39.5)
    ax.set_title('Area-Controlled Net Causal Impact & Terminal Drop (USC xArm)')
    ax.grid(True, axis='y', alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig7_counterfactual_occlusion_impact')

    # =========================================================================
    # Figure 8: Stage 4a Qualitative Rollout Curves (YAM, Wuji Success, Wuji Drop)
    # =========================================================================
    row_models = [m for m in ('temporal_27b', 'yuheng_27b') if m in stage4a_all]
    if len(row_models) < 2:
        row_models = [m for m in ('temporal_4b', 'yuheng_4b') if m in stage4a_all]

    if row_models and 'per_frame_curves' in stage4a_all[row_models[0]]['cucumber']:
        fig, axes = plt.subplots(len(row_models), 3, figsize=(14.8, 4.1 * len(row_models)), sharey=True)
        if len(row_models) == 1:
            axes = np.expand_dims(axes, axis=0)

        traj_cols = [
            ('cucumber_4', 'YAM Parallel Gripper (Success)'),
            ('cucumber_6', 'Wuji Dexterous Hand (Success)'),
            ('cucumber_7', 'Wuji Dexterous Hand (Dropped / Failed!)'),
        ]
        m_titles = {
            'temporal_27b': 'Temporal-ICL-27B',
            'yuheng_27b': 'Yuheng-27B (Semantic ICL)',
            'temporal_4b': 'Temporal-ICL-4B',
            'yuheng_4b': 'Yuheng-4B (Semantic ICL)',
        }

        for r_i, mk in enumerate(row_models):
            pfc = stage4a_all[mk]['cucumber']['per_frame_curves']
            for c_i, (tid, col_title) in enumerate(traj_cols):
                ax = axes[r_i, c_i]
                gt_c = 100.0 * np.asarray(pfc['clean'][tid]['gt'])
                pr_clean = 100.0 * np.asarray(pfc['clean'][tid]['pred'])
                pr_memb = 100.0 * np.asarray(pfc['mask_embodiment'][tid]['pred'])
                pr_mobj = 100.0 * np.asarray(pfc['mask_object'][tid]['pred'])
                pr_mtfg = 100.0 * np.asarray(pfc['mask_task_fg'][tid]['pred'])
                frames_x = np.arange(len(gt_c))

                ax.plot(frames_x, gt_c, color='black', linestyle=':', linewidth=1.6, alpha=0.75, label='Calibrated State GT')
                ax.plot(frames_x, pr_clean, color='#1f77b4', linestyle='-', linewidth=2.3, label='Clean Query')
                ax.plot(frames_x, pr_memb, color='#27ae60', linestyle='--', linewidth=2.1, label='Mask Hand/Gripper')
                ax.plot(frames_x, pr_mobj, color='#e67e22', linestyle='-.', linewidth=1.8, label='Mask Cucumber')
                ax.plot(frames_x, pr_mtfg, color='#c0392b', linestyle='-', linewidth=1.8, alpha=0.85, label='Mask Cucumber+Crate (Arm Only)')

                ax.set_ylim(-5, 106)
                ax.set_xlim(0, len(gt_c) - 1)
                ax.grid(True, alpha=0.25)
                if r_i == len(row_models) - 1:
                    ax.set_xlabel('Rollout Frame Index (t = 0..31)')
                if c_i == 0:
                    ax.set_ylabel(f'{m_titles.get(mk, mk)}\nPredicted Progress (%)')
                short_m = m_titles.get(mk, mk).split(' (')[0]
                ax.set_title(f'{short_m}: {col_title}', fontsize=10.2)
                if r_i == 0 and c_i == 0:
                    ax.legend(loc='upper left', fontsize=7.6)

        fig.tight_layout()
        _save_fig(fig, fig_dir, 'fig8_counterfactual_trajectory_rollouts')

    # =========================================================================
    # Figure 9: Stage 4b Layer-by-Layer Information Bottleneck Linear Probing
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.8))
    families = [
        ('4B Family (36 Backbone Layers -> 256-D Bottleneck)', [
            ('base_4b', 'Base-4B (+Head)', COLORS['base'], '--'),
            ('temporal_4b', 'Temporal-ICL-4B', COLORS['temporal'], '-.'),
            ('yuheng_4b', 'Yuheng-4B (Semantic ICL)', COLORS['yuheng'], '-'),
        ]),
        ('27B Family (64 Hybrid Layers -> 256-D Bottleneck)', [
            ('base_27b', 'Base-27B (LoRA Off)', COLORS['base'], '--'),
            ('temporal_27b', 'Temporal-ICL-27B', COLORS['temporal'], '-.'),
            ('yuheng_27b', 'Yuheng-27B (Semantic ICL)', COLORS['yuheng'], '-'),
        ]),
    ]

    for row, (fam_title, specs) in enumerate(families):
        ax_prog = axes[row, 0]
        ax_emb = axes[row, 1]
        ax_vp = axes[row, 2]

        for mk, lbl, col, ls in specs:
            if mk not in stage4b_all:
                continue
            curve = stage4b_all[mk]['qpos_curve']
            # Exclude input_embed (index 0) on qpos since qpos is static prompt token before Layer 0; plot layer_00 -> final_norm -> query_proj
            c_sub = [e for e in curve if e['site'] != 'input_embed']
            xs_d = [1.11 if e['site'] == 'query_proj' else (0.99 if e['site'] == 'final_norm' else e['norm_depth'] * 0.96) for e in c_sub]
            r2_vals = [e['loeo_progress_r2_all8'] for e in c_sub]
            emb_vals = [e['embodiment_8way_pca128_acc'] for e in c_sub]
            vp_vals = [e['within_robot_viewpoint_pca64_acc'] for e in c_sub]

            ax_prog.plot(xs_d[:-1], r2_vals[:-1], color=col, linestyle=ls, linewidth=1.9, label=lbl)
            ax_prog.scatter([xs_d[-1]], [r2_vals[-1]], color=col, s=58, zorder=5, edgecolors='black', linewidths=0.7)
            ax_prog.plot(xs_d[-2:], r2_vals[-2:], color=col, linestyle=':', linewidth=1.5)

            ax_emb.plot(xs_d[:-1], emb_vals[:-1], color=col, linestyle=ls, linewidth=1.9, label=lbl)
            ax_emb.scatter([xs_d[-1]], [emb_vals[-1]], color=col, s=58, zorder=5, edgecolors='black', linewidths=0.7)
            ax_emb.plot(xs_d[-2:], emb_vals[-2:], color=col, linestyle=':', linewidth=1.5)

            ax_vp.plot(xs_d[:-1], vp_vals[:-1], color=col, linestyle=ls, linewidth=1.9, label=lbl)
            ax_vp.scatter([xs_d[-1]], [vp_vals[-1]], color=col, s=58, zorder=5, edgecolors='black', linewidths=0.7)
            ax_vp.plot(xs_d[-2:], vp_vals[-2:], color=col, linestyle=':', linewidth=1.5)

        for ax_curr in (ax_prog, ax_emb, ax_vp):
            ax_curr.axvline(1.03, color='gray', linestyle=':', linewidth=0.9, alpha=0.7)
            ax_curr.axvspan(1.04, 1.17, color='#f8f9fa', alpha=0.9)
            ax_curr.set_xlim(0.0, 1.17)
            ax_curr.set_xticks([0.03, 0.24, 0.48, 0.72, 0.99, 1.11])
            ax_curr.set_xticklabels(['L1', '25%', '50%', '75%', 'Norm', '256D\nProj'])
            ax_curr.grid(True, alpha=0.25)

        ax_prog.axhline(0.0, color='black', linewidth=0.7, alpha=0.5)
        ax_prog.set_ylim(-0.35, 0.92)
        ax_prog.set_ylabel('LOEO Cross-Embodiment Progress $R^2$')
        ax_prog.set_title(f'{fam_title.split(" (")[0]}: Zero-Shot Progress Readability')
        ax_prog.legend(loc='lower right', fontsize=7.8)

        ax_emb.axhline(12.5, color='gray', linestyle='--', linewidth=0.9, label='8-Class Chance (12.5%)')
        ax_emb.set_ylim(10, 103)
        ax_emb.set_ylabel('8-Embodiment Linear Probe Acc (%)')
        ax_emb.set_title(f'{fam_title.split(" (")[0]}: Embodiment Identity Erasure')
        ax_emb.legend(loc='lower left', fontsize=7.8)

        ax_vp.set_ylim(20, 103)
        ax_vp.set_ylabel('Within-Robot Scene/Viewpoint Acc (%)')
        ax_vp.set_title(f'{fam_title.split(" (")[0]}: Camera/Scene Erasure')
        ax_vp.legend(loc='lower left', fontsize=7.8)

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig9_layerwise_information_bottleneck')

    # =========================================================================
    # Figure 10: 256-D Cross-Embodiment Progress Alignment Cosine Matrices
    # =========================================================================
    fig, axes = plt.subplots(2, 4, figsize=(15.4, 7.6))
    ref_m = 'yuheng_27b' if 'yuheng_27b' in stage4b_all else next(iter(stage4b_all.keys()))

    panel_rows = [
        ('cucumber_3emb_human_yam_wuji', 'Cucumber Cross-Embodiment (Human <-> YAM <-> Wuji)'),
        ('all8_embodiments', 'All 8 Embodiments (5 Robots + Human + YAM + Wuji)'),
    ]
    panel_cols = [
        (ref_m, 'vision_input_qvis', 'Frozen Vision Output'),
        ('base_27b' if 'base_27b' in stage4b_all else 'base_4b', 'query_proj_256d', 'Base Model (256-D)'),
        ('temporal_27b' if 'temporal_27b' in stage4b_all else 'temporal_4b', 'query_proj_256d', 'Temporal-ICL (256-D)'),
        ('yuheng_27b' if 'yuheng_27b' in stage4b_all else 'yuheng_4b', 'query_proj_256d', 'Yuheng Semantic-ICL (256-D)'),
    ]

    decile_lbls = ['0%', '25%', '50%', '75%', '100%']
    decile_ticks = [-0.5, 2.0, 4.5, 7.0, 9.5]

    for r_i, (suite_key, row_name) in enumerate(panel_rows):
        for c_i, (mk, site_key, col_name) in enumerate(panel_cols):
            ax = axes[r_i, c_i]
            if mk not in stage4b_all:
                continue
            sm_info = stage4b_all[mk]['similarity_matrices'][suite_key][site_key]
            mat = np.asarray(sm_info['matrix'], dtype=np.float64)
            margin = sm_info['diagonal_alignment_margin']
            im = ax.imshow(mat, cmap='RdBu_r', vmin=-0.65, vmax=0.85, origin='lower', aspect='equal')
            ax.set_xticks(decile_ticks)
            ax.set_xticklabels(decile_lbls)
            ax.set_yticks(decile_ticks)
            ax.set_yticklabels(decile_lbls if c_i == 0 else [])
            if c_i == 0:
                ax.set_ylabel(f'{row_name.split(" (")[0]}\nEmbodiment A Progress')
            if r_i == 1:
                ax.set_xlabel('Embodiment B Progress')
            ax.set_title(f'{col_name}\nDiag Margin = {margin:+.3f}')
            if c_i == 3:
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label('Cross-Embodiment Cosine')

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig10_cross_embodiment_256d_manifold')
