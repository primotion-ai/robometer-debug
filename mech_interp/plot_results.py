"""Generate publication-quality visualizations for Batch 1 Mechanistic Interpretability."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'figure.dpi': 180,
})

COLORS = {
    'base': '#7f8c8d',
    'temporal': '#e67e22',
    'yuheng': '#1f77b4',
    'keep_bracket': '#2ecc71',
    'keep_rand2': '#f39c12',
    'ko_bracket': '#e74c3c',
    'ko_all': '#8e44ad',
}


def _save_fig(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f'{stem}.png', bbox_inches='tight', dpi=220)
    fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_all_batch1_figures(step1_all: Dict[str, Dict], step2_all: Dict[str, Dict], out_dir: Path) -> None:
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Figure 1: Layer-wise Dynamic BAM Emergence & Signed Offset Decay M(Delta)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))

    families = [
        ('4B Family (36 Full-Attention Layers)', [('base_4b', 'Base-4B', COLORS['base'], '--'),
                                                  ('temporal_4b', 'Temporal-ICL-4B', COLORS['temporal'], '-.'),
                                                  ('yuheng_4b', 'Yuheng-4B (Semantic ICL)', COLORS['yuheng'], '-')]),
        ('27B Family (16 LoRA Full-Attention Layers)', [('base_27b', 'Base-27B (LoRA Off)', COLORS['base'], '--'),
                                                        ('temporal_27b', 'Temporal-ICL-27B', COLORS['temporal'], '-.'),
                                                        ('yuheng_27b', 'Yuheng-27B (Semantic ICL)', COLORS['yuheng'], '-')]),
    ]

    for col, (fam_title, specs) in enumerate(families):
        ax_layer = axes[0, col]
        ax_off = axes[1, col]

        for mkey, label, color, ls in specs:
            if mkey not in step1_all:
                continue
            s1 = step1_all[mkey]
            layers = s1['full_attn_layer_indices']
            # Best per-layer dynamic BAM across Hop1 and Hop2
            g1 = np.array(s1['attention_non_ref_strict_interior']['hop1_vis_to_ref_vis']['dynamic_bam_grid'])
            g2 = np.array(s1['attention_non_ref_strict_interior']['hop2_qry_to_ref_full']['dynamic_bam_grid'])
            best_grid = np.maximum(g1, g2)
            # Top-4 heads mean per layer
            top4_per_layer = np.sort(best_grid, axis=-1)[:, -4:].mean(axis=-1)
            ax_layer.plot(layers, top4_per_layer, label=label, color=color, linestyle=ls, linewidth=2.0, marker='o' if len(layers) <= 16 else None, markersize=4)

            # Offset curve on Top-5% heads (Hop 1 + Hop 2 combined or Hop 2 / Hop 1 whichever stronger)
            h1_d = s1['attention_non_ref_strict_interior']['hop1_vis_to_ref_vis']
            h2_d = s1['attention_non_ref_strict_interior']['hop2_qry_to_ref_full']
            use_d = h1_d if h1_d['top5pct_dynamic_bam'] >= h2_d['top5pct_dynamic_bam'] else h2_d
            offsets = use_d['offsets']
            curve = use_d['offset_curve_top5pct_heads']
            ax_off.plot(offsets, curve, label=f'{label} (Top-5% heads)', color=color, linestyle=ls, linewidth=2.2, marker='s', markersize=4.5)

        ax_layer.axhline(0.0, color='black', linewidth=0.8, alpha=0.5)
        ax_layer.set_title(f'{fam_title}: Layer-wise Dynamic Bracketing Gain')
        ax_layer.set_xlabel('Transformer Layer Index')
        ax_layer.set_ylabel(r'Top-4 Heads $\Delta\mathrm{BAM}_{\mathrm{dyn}}$ (Above Static Null)')
        ax_layer.grid(True, alpha=0.25)
        ax_layer.legend(loc='upper left')

        ax_off.axvspan(-0.35, 1.35, color='#2ecc71', alpha=0.14, label='True Semantic Bracket {0, +1}')
        ax_off.axhline(0.20, color='gray', linestyle=':', linewidth=1.0, label='Uniform 1/K = 0.20')
        ax_off.set_title(f'{fam_title}: Attention Decay vs. Signed Bracket Offset')
        ax_off.set_xlabel(r'Signed Keyframe Offset $\Delta = i - \ell$ ($\Delta \in \{0, +1\}$ = Bracketing Pair)')
        ax_off.set_ylabel('Normalized Reference Attention Mass')
        ax_off.set_xticks(range(-3, 5))
        ax_off.grid(True, alpha=0.25)
        ax_off.legend(loc='upper right')

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig1_bam_emergence_and_offset_decay')

    # -------------------------------------------------------------------------
    # Figure 2: 4x5 State-Conditioned Attention Shift Heatmaps (Base vs Temporal vs Yuheng)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2))
    row_configs = [
        ('4B', ['base_4b', 'temporal_4b', 'yuheng_4b'], 'yuheng_4b'),
        ('27B', ['base_27b', 'temporal_27b', 'yuheng_27b'], 'yuheng_27b'),
    ]
    bracket_labels = ['[0.00, 0.25]', '[0.25, 0.50]', '[0.50, 0.75]', '[0.75, 1.00]']
    ref_labels = ['Ref 0\n(0%)', 'Ref 1\n(25%)', 'Ref 2\n(50%)', 'Ref 3\n(75%)', 'Ref 4\n(100%)']

    for r_idx, (scale_tag, mkeys, yh_key) in enumerate(row_configs):
        for c_idx, mk in enumerate(mkeys):
            ax = axes[r_idx, c_idx]
            if mk not in step1_all:
                ax.axis('off')
                continue
            s1 = step1_all[mk]
            h1 = s1['attention_non_ref_strict_interior']['hop1_vis_to_ref_vis']
            h2 = s1['attention_non_ref_strict_interior']['hop2_qry_to_ref_full']
            chosen = h1 if h1['top5pct_dynamic_bam'] >= h2['top5pct_dynamic_bam'] else h2
            hop_tag = 'Hop1 Vis->Vis' if chosen is h1 else 'Hop2 Qry->Ref'
            mat = np.array(chosen['confusion_top5pct_heads'])
            im = ax.imshow(mat, vmin=0.0, vmax=0.55, cmap='YlGnBu', aspect='auto')
            for ell in range(4):
                for j in range(5):
                    is_br = j in (ell, ell + 1)
                    ax.text(
                        j, ell, f'{mat[ell, j]:.2f}',
                        ha='center', va='center',
                        fontsize=8.5,
                        fontweight='bold' if is_br else 'normal',
                        color='white' if mat[ell, j] > 0.34 else 'black',
                    )
                    if is_br:
                        rect = plt.Rectangle((j - 0.48, ell - 0.48), 0.96, 0.96, fill=False, edgecolor='#d35400', linewidth=1.6)
                        ax.add_patch(rect)
            short_lbl = s1['label'].split('(')[0].strip()
            ax.set_title(f'{short_lbl}\n({hop_tag}, Macro-BAM={chosen["top5pct_macro_bam"]:.2f})')
            ax.set_xticks(range(5))
            ax.set_xticklabels(ref_labels, fontsize=8)
            if c_idx == 0:
                ax.set_yticks(range(4))
                ax.set_yticklabels(bracket_labels, fontsize=8.5)
                ax.set_ylabel('True Query Bracket')
            else:
                ax.set_yticks(range(4))
                ax.set_yticklabels([])

        # Column 3: Yuheng Top-Head Softmax Probability Alignment
        ax_p = axes[r_idx, 3]
        if yh_key in step1_all:
            pmat = np.array(step1_all[yh_key]['bilinear_head_alignment']['softmax_prob_by_bracket'])
            ax_p.imshow(pmat, vmin=0.0, vmax=0.65, cmap='PuBuGn', aspect='auto')
            for ell in range(4):
                for j in range(5):
                    is_br = j in (ell, ell + 1)
                    ax_p.text(
                        j, ell, f'{pmat[ell, j]:.2f}',
                        ha='center', va='center',
                        fontsize=8.5,
                        fontweight='bold' if is_br else 'normal',
                        color='white' if pmat[ell, j] > 0.38 else 'black',
                    )
                    if is_br:
                        rect = plt.Rectangle((j - 0.48, ell - 0.48), 0.96, 0.96, fill=False, edgecolor='#c0392b', linewidth=1.6)
                        ax_p.add_patch(rect)
            ax_p.set_title(f'Yuheng-{scale_tag}\nReadout Softmax P(Ref_i | Bracket)')
            ax_p.set_xticks(range(5))
            ax_p.set_xticklabels(ref_labels, fontsize=8)
            ax_p.set_yticks(range(4))
            ax_p.set_yticklabels([])

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig2_state_conditioned_shift_heatmaps')

    # -------------------------------------------------------------------------
    # Figure 3: Pointer vs Writer Circuit Maps & Co-Localization Scatter
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4))
    for r_idx, mk in enumerate(['yuheng_4b', 'yuheng_27b']):
        if mk not in step1_all:
            continue
        s1 = step1_all[mk]
        g1 = np.array(s1['attention_non_ref_strict_interior']['hop1_vis_to_ref_vis']['dynamic_bam_grid'])
        g2 = np.array(s1['attention_non_ref_strict_interior']['hop2_qry_to_ref_full']['dynamic_bam_grid'])
        ptr_grid = np.maximum(g1, g2)
        wrt_grid = np.array(s1['writer_attribution']['writer_query_span_macro_grid'])
        layers = s1['full_attn_layer_indices']

        ax0, ax1, ax2 = axes[r_idx]
        im0 = ax0.imshow(ptr_grid.T, aspect='auto', cmap='magma', origin='lower')
        plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
        ax0.set_title(f'{s1["label"]}: Pointer Score (Dynamic BAM)')
        ax0.set_xlabel('Full-Attention Layer Position')
        ax0.set_ylabel('Attention Head Index')
        if len(layers) <= 16:
            ax0.set_xticks(range(len(layers)))
            ax0.set_xticklabels([str(l) for l in layers], fontsize=7.5)

        vmax_w = max(1e-4, float(np.percentile(np.abs(wrt_grid), 99)))
        im1 = ax1.imshow(wrt_grid.T, aspect='auto', cmap='coolwarm', vmin=-vmax_w, vmax=vmax_w, origin='lower')
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        ax1.set_title(f'{s1["label"]}: Writer Score (<grad F, head_out>)')
        ax1.set_xlabel('Full-Attention Layer Position')
        ax1.set_ylabel('Attention Head Index')
        if len(layers) <= 16:
            ax1.set_xticks(range(len(layers)))
            ax1.set_xticklabels([str(l) for l in layers], fontsize=7.5)

        fp = ptr_grid.reshape(-1)
        fw = wrt_grid.reshape(-1)
        top_set = set(tuple(x) for x in s1['top5pct_pw_heads'])
        is_top = np.array([
            (layers[li], hi) in top_set
            for li in range(ptr_grid.shape[0])
            for hi in range(ptr_grid.shape[1])
        ])
        ax2.scatter(fp[~is_top], fw[~is_top], s=14, alpha=0.45, color='#7f8c8d', label='Other Heads')
        ax2.scatter(fp[is_top], fw[is_top], s=28, alpha=0.9, color='#e74c3c', label='Top-5% Pointer∩Writer')
        wa = s1['writer_attribution']
        ax2.set_title(
            f'Pointer-Writer Co-Localization\n'
            f'Spearman r={wa["pointer_writer_spearman_rho"]:.2f} (p={wa["pointer_writer_spearman_pval"]:.1e}), '
            f'OR={wa["top10pct_fisher_odds_ratio"]:.1f}x'
        )
        ax2.set_xlabel(r'Pointer Score ($\max \Delta\mathrm{BAM}_{\mathrm{dyn}}$)')
        ax2.set_ylabel('Writer Attribution Score (Logit Margin)')
        ax2.axhline(0.0, color='black', linewidth=0.7, alpha=0.4)
        ax2.axvline(0.0, color='black', linewidth=0.7, alpha=0.4)
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc='upper left')

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig3_pointer_writer_circuit_maps')

    # -------------------------------------------------------------------------
    # Figure 4: Step 2 Causal Reference Attention Knockout & Next-Neighbor Shift
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    ko_order = [
        ('clean', 'Clean\n(All 5 Refs)', '#34495e'),
        ('keep_only_bracket', 'Keep-Only\nBracket (2 Refs)', COLORS['keep_bracket']),
        ('keep_random_2_non_bracket', 'Keep-Random-2\nNon-Bracket', COLORS['keep_rand2']),
        ('knockout_bracket', 'Knockout\nBracket (3 Refs)', COLORS['ko_bracket']),
        ('knockout_all_refs', 'Knockout\nAll Refs (0 Refs)', COLORS['ko_all']),
    ]

    for col, mk in enumerate(['yuheng_4b', 'yuheng_27b']):
        if mk not in step2_all:
            continue
        s2 = step2_all[mk]
        conds = s2['conditions']
        ax_bar = axes[0, col]

        x = np.arange(len(ko_order))
        w = 0.36
        gt_maes = [conds[k]['gt_mae_interior_pct'] for k, _, _ in ko_order]
        drifts = [conds[k]['drift_vs_clean_mae_interior_pct'] for k, _, _ in ko_order]
        bar_colors = [c for _, _, c in ko_order]

        b1 = ax_bar.bar(x - w / 2, gt_maes, width=w, color=bar_colors, alpha=0.92, label='GT Interior MAE (%)')
        b2 = ax_bar.bar(x + w / 2, drifts, width=w, color=bar_colors, alpha=0.42, hatch='//', edgecolor='black', label='Drift vs Clean MAE (%)')
        for bar in b1:
            ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8)
        for bar in b2:
            if bar.get_height() > 0.05:
                ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8)

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([lbl for _, lbl, _ in ko_order], fontsize=8.5)
        ax_bar.set_ylabel('Error / Drift (% Progress Points, Lower = Better)')
        ax_bar.set_title(f'{s2["label"]}: Causal Reference Attention Knockout')
        ax_bar.grid(True, axis='y', alpha=0.25)
        ax_bar.legend(loc='upper left')

        # Bottom panels: Knockout-Bracket probability shift Delta P(Ref_j) by signed offset j - ell
        ax_red = axes[1, col]
        redist = s2['knockout_bracket_redistribution']
        offs = redist['offsets']
        d_prob = redist['mean_prob_shift_knockout_bracket_by_offset']
        bar_c = ['#e74c3c' if o in (0, 1) else ('#2ecc71' if o in (-1, 2) else '#95a5a6') for o in offs]
        ax_red.bar(offs, d_prob, color=bar_c, edgecolor='black', alpha=0.88)
        ax_red.axhline(0.0, color='black', linewidth=0.9)
        nn_mid = redist['middle_brackets_next_neighbor_share_pct']
        nn_bnd = redist['boundary_brackets_nearest_neighbor_share_pct']
        ax_red.set_title(
            f'{s2["label"]}: Knockout-Bracket Probability Redistribution\n'
            f'Next-Neighbor Share: Mid={nn_mid:.1f}% (vs 66.7% unif), Bound={nn_bnd:.1f}% (vs 33.3% unif)'
        )
        ax_red.set_xlabel(r'Signed Keyframe Offset $j - \ell$ (Red={0,+1} Knocked Out, Green={-1,+2} Next Neighbors)')
        ax_red.set_ylabel(r'Mean Softmax Shift $\Delta P(z_j) = P_{\mathrm{KO}}(z_j) - P_{\mathrm{Clean}}(z_j)$')
        ax_red.set_xticks(offs)
        ax_red.grid(True, axis='y', alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig4_causal_knockout_and_redistribution')

    # -------------------------------------------------------------------------
    # Figure 5: Top-5% Pointer∩Writer Head Ablation & Hop-2 Token Anatomy
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: Top-5% PW Head Ablation vs Random-5% Head Ablation
    ax_a = axes[0]
    m_list = [mk for mk in ['yuheng_4b', 'temporal_4b', 'yuheng_27b', 'temporal_27b'] if mk in step2_all]
    if m_list:
        xa = np.arange(len(m_list))
        wa = 0.35
        pw_drops = [step2_all[mk]['conditions']['ablate_top5pct_pw_heads']['bracket_logit_margin_drop'] for mk in m_list]
        rd_drops = [step2_all[mk]['conditions']['ablate_random5pct_heads_mean']['bracket_logit_margin_drop'] for mk in m_list]
        rd_stds = [step2_all[mk]['conditions']['ablate_random5pct_heads_mean']['bracket_logit_margin_drop_std'] for mk in m_list]

        ax_a.bar(xa - wa / 2, pw_drops, width=wa, color='#e74c3c', label='Ablate Top-5% Pointer∩Writer Heads')
        ax_a.bar(xa + wa / 2, rd_drops, width=wa, yerr=rd_stds, capsize=4, color='#95a5a6', label='Ablate Random-5% Heads (3 seeds)')
        ax_a.set_xticks(xa)
        ax_a.set_xticklabels([step2_all[mk]['label'].split('(')[0].strip() for mk in m_list], rotation=12)
        ax_a.set_ylabel(r'Bracketing Logit Margin Drop $\Delta F(x)$')
        ax_a.set_title('Circuit Specificity: Top-5% Pointer∩Writer vs. Random-5% Heads')
        ax_a.axhline(0.0, color='black', linewidth=0.8)
        ax_a.grid(True, axis='y', alpha=0.25)
        ax_a.legend()

    # Panel B: Hop-2 Reference Component Breakdown (Vision Patches vs <vision_end> Anchor vs Text)
    ax_b = axes[1]
    s1_order = [mk for mk in ['base_4b', 'temporal_4b', 'yuheng_4b', 'base_27b', 'temporal_27b', 'yuheng_27b'] if mk in step1_all]
    if s1_order:
        xb = np.arange(len(s1_order))
        vis_p = [step1_all[mk]['hop2_ref_component_breakdown_pct']['vision_patches_pct'] for mk in s1_order]
        anc_p = [step1_all[mk]['hop2_ref_component_breakdown_pct']['vision_end_anchor_pct'] for mk in s1_order]
        txt_p = [step1_all[mk]['hop2_ref_component_breakdown_pct']['progress_prefix_text_pct'] for mk in s1_order]

        ax_b.bar(xb, vis_p, label='Vision Patches', color='#3498db')
        ax_b.bar(xb, anc_p, bottom=vis_p, label='<|vision_end|> Anchor', color='#e67e22')
        ax_b.bar(xb, txt_p, bottom=np.array(vis_p) + np.array(anc_p), label='Progress Prefix Text', color='#2ecc71')
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels([mk.replace('_', '\n') for mk in s1_order], fontsize=8.5)
        ax_b.set_ylabel('Share of Hop-2 Reference Attention (%)')
        ax_b.set_title('Hop-2 Readout Attention Anatomy Across Reference Token Types')
        ax_b.set_ylim(0, 105)
        ax_b.legend(loc='lower right')

    fig.tight_layout()
    _save_fig(fig, fig_dir, 'fig5_head_ablation_and_hop2_anatomy')
