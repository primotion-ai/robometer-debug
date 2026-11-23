"""Generate publication-grade pedagogical schematics (fig0 & fig0b) for the bilingual Mechanistic Interpretability reports."""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle
import numpy as np


OUT_FIG_DIR = Path('/mnt/liuzihao/project/robometer/mech_interp/outputs/figures')


def _box(ax, x, y, w, h, text, fc='#f8f9fa', ec='#34495e', lw=1.4, fontsize=8.8, fontweight='normal', tc='#1a252f', pad=0.012):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad={pad},rounding_size=0.018',
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fontsize,
            fontweight=fontweight, color=tc, zorder=4, linespacing=1.25)
    return patch


def _arrow(ax, x0, y0, x1, y1, color='#2c3e50', lw=1.8, rad=0.0, ls='-', style='-|>', mutation=13, z=5):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle=style,
        mutation_scale=mutation,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=z,
    )
    ax.add_patch(arr)
    return arr


def build_fig0_architecture_and_two_hop(out_dir: Path) -> None:
    fig = plt.figure(figsize=(16.0, 9.6), dpi=220)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.25], hspace=0.26)

    # =========================================================================
    # Panel A: ICLProgressModel Causal Token Sequence & Bilinear Scorer Head
    # =========================================================================
    axA = fig.add_subplot(gs[0])
    axA.set_xlim(0, 1)
    axA.set_ylim(0, 1)
    axA.axis('off')
    axA.text(
        0.0, 0.97,
        'A. ICLProgressModel Causal Sequence Layout & Why Only Anchor Tokens + Final query_pos Enter the Prediction Head',
        fontsize=11.5, fontweight='bold', color='#1a252f', va='top'
    )
    axA.text(
        0.0, 0.90,
        'Strict causal masking (j <= i): Reference tokens cannot see the Query image. Visual patch correspondence (Hop-1) stays inside Query visual patches\n'
        'unless actively read out by the single final token query_pos (Hop-2), which is the ONLY query vector fed into the 256-D bilinear scorer.',
        fontsize=8.7, color='#4a5568', va='top'
    )

    # Causal sequence blocks at y = 0.46..0.66
    y_seq, h_seq = 0.37, 0.20
    _box(axA, 0.015, y_seq, 0.115, h_seq,
         'Task Instruction\n"Task: Place the\ncucumber..."\n(~10-15 tokens)',
         fc='#fef9e7', ec='#d4ac0d', fontsize=8.0, fontweight='bold')

    _box(axA, 0.145, y_seq, 0.145, h_seq,
         'Ref 1 (0%)\nPrefix + 80 Vis Patches\n(8x10 grid)',
         fc='#ebf5fb', ec='#2980b9', fontsize=8.0)
    _box(axA, 0.294, y_seq, 0.040, h_seq,
         'Anc 1\n<vis\nend>',
         fc='#d4e6f1', ec='#1f618d', lw=1.8, fontsize=7.4, fontweight='bold')

    axA.text(0.353, y_seq + h_seq / 2, '...', fontsize=15, fontweight='bold', ha='center', va='center', color='#566573')

    _box(axA, 0.372, y_seq, 0.155, h_seq,
         'Ref ℓ & ℓ+1 (Bracket)\nPrefix + 80 Vis Patches\n(e.g. 50% & 75%)',
         fc='#d6eaf8', ec='#1f77b4', lw=2.0, fontsize=8.0, fontweight='bold')
    _box(axA, 0.531, y_seq, 0.044, h_seq,
         'Anc ℓ\n<vis\nend>',
         fc='#aed6f1', ec='#1b4f72', lw=2.0, fontsize=7.4, fontweight='bold')

    axA.text(0.593, y_seq + h_seq / 2, '...', fontsize=15, fontweight='bold', ha='center', va='center', color='#566573')

    _box(axA, 0.612, y_seq, 0.175, h_seq,
         'Current Query Image\n80 Visual Patch Tokens\n[Obj | Cont | Emb | BG]',
         fc='#fdebd0', ec='#d35400', lw=2.0, fontsize=8.2, fontweight='bold')

    _box(axA, 0.795, y_seq, 0.095, h_seq,
         'Readout Prompt\n"Locate state...\nRelative progress"',
         fc='#f2f4f4', ec='#7f8c8d', fontsize=7.7)

    _box(axA, 0.898, y_seq, 0.086, h_seq,
         'query_pos\n(Final Token\nt = L - 1)',
         fc='#fadbd8', ec='#c0392b', lw=2.3, fontsize=8.3, fontweight='bold', tc='#78281f')

    # Curved Hop-1 and Hop-2 arrows above the sequence
    _arrow(axA, 0.695, y_seq + h_seq + 0.01, 0.450, y_seq + h_seq + 0.01,
           color='#d35400', lw=2.3, rad=0.14)
    axA.text(0.575, 0.735, 'Hop-1: Query Vis Patch -> Ref Vis Patch\n(Cross-Image Patch Correspondence)',
             ha='center', va='center', fontsize=8.3, fontweight='bold', color='#a04000',
             bbox=dict(boxstyle='round,pad=0.2', fc='#fef5e7', ec='#e67e22', lw=1.0))

    _arrow(axA, 0.940, y_seq + h_seq + 0.01, 0.700, y_seq + h_seq + 0.01,
           color='#c0392b', lw=2.2, rad=0.13)
    _arrow(axA, 0.940, y_seq + h_seq + 0.01, 0.480, y_seq + h_seq + 0.01,
           color='#1f77b4', lw=2.2, rad=0.16, ls='--')
    axA.text(0.835, 0.735, 'Hop-2: query_pos -> Query & Ref Tokens\n(State-Conditioned Readout Aggregation)',
             ha='center', va='center', fontsize=8.3, fontweight='bold', color='#922b21',
             bbox=dict(boxstyle='round,pad=0.2', fc='#fdedec', ec='#c0392b', lw=1.0))

    # Bottom projection & bilinear scorer flow (y = 0.05..0.33)
    _box(axA, 0.255, 0.07, 0.250, 0.16,
         'anchor_projection (LN -> Linear -> GELU)\n5 Anchor Vectors a_i in R^256 (i = 1..5)',
         fc='#ebf5fb', ec='#1f618d', lw=1.6, fontsize=8.1, fontweight='bold')
    _arrow(axA, 0.314, y_seq, 0.340, 0.235, color='#1f618d', lw=1.7)
    _arrow(axA, 0.553, y_seq, 0.440, 0.235, color='#1f618d', lw=1.7)

    _box(axA, 0.765, 0.07, 0.218, 0.16,
         'query_projection (256-D Bottleneck)\nQuery Vector q in R^256\n(Embodiment & Viewpoint Erased)',
         fc='#fdedec', ec='#c0392b', lw=1.8, fontsize=8.0, fontweight='bold')
    _arrow(axA, 0.941, y_seq, 0.885, 0.235, color='#c0392b', lw=2.2)

    _box(axA, 0.535, 0.04, 0.205, 0.22,
         'Bilinear Scorer MLP\nfeat_i = [a_i, q, a_i * q, prog_i]\nlogit_i -> Softmax pi_i\ny_hat = sum_i pi_i * prog_i',
         fc='#eafaf1', ec='#1e8449', lw=2.0, fontsize=8.1, fontweight='bold', tc='#145a32')
    _arrow(axA, 0.505, 0.150, 0.533, 0.150, color='#1f618d', lw=1.9)
    _arrow(axA, 0.765, 0.150, 0.742, 0.150, color='#c0392b', lw=1.9)

    # Dead-end note on Query Vis Patches if not read out by Hop-2
    axA.text(0.695, 0.320,
             'Note: Query visual patches NEVER\nenter query_projection directly!\nMust be read out via Hop-2.',
             ha='center', va='center', fontsize=7.7, style='italic', color='#7f8c8d',
             bbox=dict(boxstyle='round,pad=0.18', fc='#ffffff', ec='#bdc3c7', lw=0.9))

    # =========================================================================
    # Panel B: 3-Column Comparison of Information Routing Across Model Regimes
    # =========================================================================
    gsB = gs[1].subgridspec(1, 3, wspace=0.14)
    configs = [
        (
            '1. Un-Finetuned Base-4B / Base-27B\n("Sees Object in Hop-1, Drops It in Hop-2")',
            '#7f8c8d', '#f8f9f9',
            [
                ('Hop-1 (Query Patch -> Ref Patch)', '#eaf2f8', '#2980b9',
                 'Strong Passive Object Correspondence!\nCucumber Obj->Obj: 10.97x (4B) / 6.70x (27B)\nDriven by frozen ViT visual similarity.'),
                ('Hop-2 (query_pos -> Readout)', '#fdedec', '#c0392b',
                 'BROKEN READOUT + STATIC SINK!\nBase-4B stares at Actuator/Hand:\nqpos->RefObj = 0.11x vs RefEmb = 2.00x\nDynamic BAM = 0.017 (no state shift!)'),
                ('Downstream Prediction', '#f2f4f4', '#566573',
                 'Complete Failure:\nCucumber MAE = 32.8 pp (4B) / 29.4 pp (27B)\nxArm OOD MAE = 34.6 pp (4B) / 39.9 pp (27B)'),
            ]
        ),
        (
            '2. Yuheng-4B (Pure 36-Layer Full Attention)\n("Direct Object Readout + Local 2-Frame Bracketing")',
            '#1f77b4', '#f4f9fd',
            [
                ('Hop-1 (Query Patch -> Ref Patch)', '#eaf2f8', '#2980b9',
                 'Focused Bracket Object Matching:\nCucumber Bracket Obj->Obj = 10.18x\nObj/Emb Selectivity = 6.41x'),
                ('Hop-2 (58 Sparse Pointer ∩ Writer Heads)', '#d4efdf', '#1e8449',
                 'FLIPPED TO OBJECT-CENTRIC READOUT!\nqpos->RefObj = 2.08x (19x over Base!)\nqpos->QryObj = 3.45x | Macro-BAM = 67.2%\nKeep-Only-2-Bracket MAE: 10.6 -> 10.9 pp!'),
                ('256-D Bottleneck & Prediction', '#d6eaf8', '#1b4f72',
                 'Active Nuisance Erasure & Precision:\n8-Embodiment Acc: 100% -> 50.2% (SNR 5.53x)\nCucumber MAE = 8.82 pp | Slip Fail = 8.5%'),
            ]
        ),
        (
            '3. Yuheng-27B (48 Linear + 16 Full-Attn LoRA)\n("Recurrent State Compression + Anchor Decoding")',
            '#117864', '#f2fbf9',
            [
                ('Hop-1 + 48 Gated DeltaNet Linear Layers', '#e8f8f5', '#117864',
                 'Visual Match + Recurrent State S_t:\nBracket Obj->Obj = 14.03x (Cucumber)\n48 linear layers compress frame diffs into\neach frame\'s <|vision_end|> summary token.'),
                ('Hop-2 (19 Sparse LoRA Heads @ L43, L47)', '#d4efdf', '#1e8449',
                 'ANCHOR SUMMARY DECODING + QRY OBJECT!\n66% + 11% Hop-2 reads prefix/<|vision_end|>;\nDirect Query Object focus QryObj = 1.05x\nL43H14 Writer attribution jumps 200x!'),
                ('256-D Bottleneck & Prediction', '#d1f2eb', '#0e6251',
                 'Best Cross-Embodiment Generalization:\nLOEO R^2 = 0.711 (r = 0.844), SNR = 3.82x\nxArm MAE = 8.31 pp | Slip Fail = 4.49%'),
            ]
        ),
    ]

    for idx, (title, border_col, bg_col, stages) in enumerate(configs):
        ax = fig.add_subplot(gsB[idx])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        outer = FancyBboxPatch(
            (0.01, 0.02), 0.98, 0.95,
            boxstyle='round,pad=0.012,rounding_size=0.025',
            facecolor=bg_col, edgecolor=border_col, linewidth=2.0, zorder=1
        )
        ax.add_patch(outer)
        ax.text(0.50, 0.915, title, ha='center', va='center', fontsize=9.5, fontweight='bold', color=border_col, zorder=3)

        ys = [0.58, 0.30, 0.05]
        hs = [0.23, 0.23, 0.20]
        for si, (st_title, sfc, sec, body) in enumerate(stages):
            _box(ax, 0.05, ys[si], 0.90, hs[si],
                 f'{st_title}\n{body}',
                 fc=sfc, ec=sec, lw=1.4, fontsize=8.0, pad=0.01)
            if si < 2:
                _arrow(ax, 0.50, ys[si] - 0.005, 0.50, ys[si + 1] + hs[si + 1] + 0.008,
                       color=border_col, lw=1.8, mutation=12)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / 'fig0_architecture_and_two_hop_schematic.png', bbox_inches='tight', dpi=220)
    fig.savefig(out_dir / 'fig0_architecture_and_two_hop_schematic.pdf', bbox_inches='tight')
    plt.close(fig)


def build_fig0b_metrics_visual_glossary(out_dir: Path) -> None:
    fig = plt.figure(figsize=(16.4, 9.0), dpi=220)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.36)

    # Panel 1: Dynamic Bracketing Attention Mass (Macro-BAM vs Null-BAM vs Dynamic BAM)
    ax1 = fig.add_subplot(gs[0, 0])
    refs = ['Ref 1\n(0%)', 'Ref 2\n(25%)', 'Ref 3\n(50%)', 'Ref 4\n(75%)', 'Ref 5\n(100%)']
    x = np.arange(5)
    sink_attn = np.array([0.56, 0.11, 0.11, 0.11, 0.11])
    uniform_attn = np.array([0.20, 0.20, 0.20, 0.20, 0.20])
    yuheng_attn = np.array([0.05, 0.08, 0.39, 0.41, 0.07])
    w = 0.25
    ax1.axvspan(1.55, 3.45, color='#d4efdf', alpha=0.55, label='True Bracketing Pair {Ref 3, Ref 4} for Query = 62%')
    ax1.bar(x - w, uniform_attn * 100, width=w, color='#bdc3c7', edgecolor='#7f8c8d', label='Uniform Null (BAM = 40%, DynBAM = 0.00)')
    ax1.bar(x, sink_attn * 100, width=w, color='#e74c3c', alpha=0.82, edgecolor='#922b21', label='Static Sink Head (Raw BAM = 22%, DynBAM = 0.00)')
    ax1.bar(x + w, yuheng_attn * 100, width=w, color='#1f77b4', edgecolor='#1b4f72', label='Semantic Bracketing Head (BAM = 80%, DynBAM > +0.25)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(refs)
    ax1.set_ylabel('Share of Reference Attention (%)')
    ax1.set_ylim(0, 68)
    ax1.set_title('1. Dynamic Bracketing (ΔBAM_dyn = Macro-BAM − Static Null)', fontweight='bold')
    ax1.legend(loc='upper right', fontsize=7.5, framealpha=0.92)
    ax1.grid(axis='y', alpha=0.25)

    # Panel 2: Pointer ∩ Writer Co-Localization & Fisher Odds Ratio
    ax2 = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(42)
    bg_p = rng.normal(0.02, 0.045, 340)
    bg_w = rng.normal(0.00, 0.035, 340)
    pw_p = rng.normal(0.20, 0.035, 18)
    pw_w = rng.normal(0.42, 0.14, 18)
    p_th, w_th = 0.13, 0.12
    ax2.axvspan(p_th, 0.30, ymin=0.28, ymax=1.0, color='#fdebd0', alpha=0.55)
    ax2.scatter(bg_p, bg_w, s=18, color='#95a5a6', alpha=0.55, label='Non-Circuit Heads (95% of heads)')
    ax2.scatter(pw_p, pw_w, s=52, color='#c0392b', edgecolor='black', linewidth=0.6, zorder=5,
                label='Pointer ∩ Writer Circuit Heads (OR = 3.95x-6.68x)')
    ax2.axvline(p_th, color='#2980b9', ls='--', lw=1.3)
    ax2.axhline(w_th, color='#d35400', ls='--', lw=1.3)
    ax2.text(0.215, 0.66, 'Co-Localized Circuit!\nLooks at Bracket (Pointer)\nAND Pushes Logit Margin (Writer)',
             ha='center', va='center', fontsize=8.0, fontweight='bold', color='#78281f',
             bbox=dict(boxstyle='round,pad=0.25', fc='#fdedec', ec='#c0392b'))
    ax2.set_xlim(-0.10, 0.30)
    ax2.set_ylim(-0.12, 0.78)
    ax2.set_xlabel('Pointer Score: Dynamic Bracketing Gain ΔBAM_dyn (prob. units)')
    ax2.set_ylabel('Writer Score: <grad F(x), o^(l,h)> (logit nats)')
    ax2.set_title('2. Pointer ∩ Writer Circuit Head Co-Localization (Stage 1 & 2)', fontweight='bold')
    ax2.legend(loc='upper left', fontsize=7.6)
    ax2.grid(alpha=0.25)

    # Panel 3: Why Area-Normalized Enrichment (x) Is Essential
    ax3 = fig.add_subplot(gs[1, 0])
    cats = ['Target Object\n(Cucumber: 0.91% area)', 'Actuator / Hand\n(Robot/Hand: 15.29% area)']
    xc = np.arange(2)
    area_share = [0.91, 15.29]
    obs_hop2_yuheng = [1.90, 16.80]  # illustrative % share of ref visual attention -> 2.08x vs 1.10x
    enrichment = [2.08, 1.10]
    w3 = 0.26
    b1 = ax3.bar(xc - w3, area_share, width=w3, color='#bdc3c7', edgecolor='#7f8c8d', label='Screen Pixel Area Share (%)')
    b2 = ax3.bar(xc, obs_hop2_yuheng, width=w3, color='#85c1e9', edgecolor='#2874a6', label='Raw Attention Share (%) [Confounded by Size!]')
    ax3_r = ax3.twinx()
    b3 = ax3_r.bar(xc + w3, enrichment, width=w3, color='#1e8449', edgecolor='#145a32', label='Area-Normalized Enrichment (x over Null)')
    ax3_r.axhline(1.0, color='#145a32', ls=':', lw=1.3)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats)
    ax3.set_ylabel('Area / Raw Attention Share (%)')
    ax3_r.set_ylabel('Enrichment Ratio (x, 1.0x = Random Area Null)', color='#145a32')
    ax3.set_ylim(0, 22)
    ax3_r.set_ylim(0, 3.0)
    for rect, val in zip(b3, enrichment):
        ax3_r.text(rect.get_x() + rect.get_width() / 2, val + 0.08, f'{val:.2f}x', ha='center', fontweight='bold', color='#145a32', fontsize=8.8)
    ax3.set_title('3. Area-Normalized Enrichment (Attn Share ÷ Area Share)', fontweight='bold')
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_r.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=7.4)
    ax3.grid(axis='y', alpha=0.25)

    # Panel 4: Information Bottleneck Erasure & LOEO R^2
    ax4 = fig.add_subplot(gs[1, 1])
    depth = np.array([0, 20, 40, 55, 70, 85, 100])
    loeo_r2 = np.array([-0.05, 0.02, 0.14, 0.58, 0.69, 0.70, 0.72])
    emb_acc = np.array([0.99, 1.00, 1.00, 0.96, 0.89, 0.84, 0.502])
    vp_acc = np.array([0.99, 1.00, 1.00, 0.97, 0.91, 0.86, 0.498])
    ax4.plot(depth, loeo_r2, '-o', color='#1f77b4', lw=2.4, label='Zero-Shot Cross-Embodiment Progress (LOEO R^2 ↑)')
    ax4.plot(depth, emb_acc, '-s', color='#e67e22', lw=2.0, label='8-Embodiment Classification Acc (↓ Nuisance Erasure)')
    ax4.plot(depth, vp_acc, '--^', color='#8e44ad', lw=1.9, label='Same-Robot Camera Viewpoint Acc (↓ View Erasure)')
    ax4.axvspan(45, 75, color='#ebf5fb', alpha=0.6, label='Pointer ∩ Writer Circuit Zone (45%-75% Depth)')
    ax4.annotate('256-D query_projection\nSNR = 5.53x!', xy=(100, 0.502), xytext=(72, 0.22),
                 arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.6),
                 fontsize=8.2, fontweight='bold', color='#922b21',
                 bbox=dict(boxstyle='round,pad=0.2', fc='#fdedec', ec='#c0392b'))
    ax4.set_xticks([0, 25, 50, 75, 100])
    ax4.set_xticklabels(['ViT Out\n(0%)', 'Early\n(25%)', 'Mid\n(50%)', 'Late\n(75%)', '256-D Proj\n(Bottleneck)'])
    ax4.set_ylim(-0.12, 1.08)
    ax4.set_ylabel('Score (R^2 or Classification Fraction)')
    ax4.set_title('4. Zero-Shot LOEO R² Emergence & 256-D Erasure (Stage 4b)', fontweight='bold')
    ax4.legend(loc='lower left', fontsize=7.3, framealpha=0.93)
    ax4.grid(alpha=0.25)

    fig.savefig(out_dir / 'fig0b_metrics_visual_glossary.png', bbox_inches='tight', dpi=220)
    fig.savefig(out_dir / 'fig0b_metrics_visual_glossary.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    build_fig0_architecture_and_two_hop(OUT_FIG_DIR)
    build_fig0b_metrics_visual_glossary(OUT_FIG_DIR)
    print('Successfully generated fig0 and fig0b in', OUT_FIG_DIR)
