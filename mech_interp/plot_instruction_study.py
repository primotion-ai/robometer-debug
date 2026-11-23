"""Generate publication-quality Figure 11 for Stage 3c/4c Counterfactual Language Instruction Conditioning."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


CONDS = ['object_original', 'embodiment_centric', 'task_agnostic', 'wrong_object']
COND_LABELS = [
    'Object-Centric (Original)',
    'Embodiment-Centric ("Move robot arm...")',
    'Task-Agnostic ("Estimate progress...")',
    'Wrong-Object ("Pour water...")',
]
COND_COLORS = ['#1f77b4', '#e67e22', '#27ae60', '#8e44ad']

MODELS = ['base_4b', 'temporal_4b', 'yuheng_4b', 'base_27b', 'temporal_27b', 'yuheng_27b']
MODEL_SHORT = ['Base-4B', 'Temp-4B', 'Yuheng-4B', 'Base-27B', 'Temp-27B', 'Yuheng-27B']


def plot_fig11_instruction_study(out_dir: Path) -> None:
    per_dir = out_dir / 'per_model'
    data = {m: json.loads((per_dir / f'{m}_stage3c_instr.json').read_text()) for m in MODELS}

    plt.rcParams.update({
        'font.size': 9.2,
        'axes.titlesize': 10.3,
        'axes.labelsize': 9.2,
        'xtick.labelsize': 8.3,
        'ytick.labelsize': 8.3,
        'legend.fontsize': 8.4,
        'figure.dpi': 200,
    })

    fig = plt.figure(figsize=(17.0, 10.2))
    gs = fig.add_gridspec(2, 3, top=0.90, bottom=0.08, left=0.05, right=0.98, hspace=0.36, wspace=0.27)

    # -------------------------------------------------------------------------
    # Panel A: Cross-Modal Visual->Text Grounding (Obj/Emb Ratio to Task Text)
    # -------------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    focus_models = ['base_4b', 'yuheng_4b', 'base_27b', 'yuheng_27b']
    focus_labels = ['Base-4B', 'Yuheng-4B', 'Base-27B', 'Yuheng-27B']
    x = np.arange(len(focus_models))
    w = 0.19
    legend_handles = []
    for ci, (cond, clab, col) in enumerate(zip(CONDS, COND_LABELS, COND_COLORS)):
        vals = [
            data[m]['cucumber']['conditions'][cond]['task_text_grounding']['circuit_top5pct_pw_heads']['qvis_obj_vs_emb_to_task_ratio']
            for m in focus_models
        ]
        bars = axA.bar(x + (ci - 1.5) * w, vals, width=w, color=col, edgecolor='black', linewidth=0.55, label=clab)
        if ci == 0 or ci == 1:
            for bx, bv in zip(x + (ci - 1.5) * w, vals):
                axA.text(bx, bv + 0.07, f'{bv:.2f}×', ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#1f2d3d')
        legend_handles.append(bars[0])
    null_line = axA.axhline(1.0, color='#34495e', ls='--', lw=1.25, label='1.0× Random / Equal Baseline')
    legend_handles.append(null_line)
    axA.set_ylim(0, 4.25)
    axA.set_xticks(x)
    axA.set_xticklabels(focus_labels)
    axA.set_ylabel('Per-Patch Obj÷Emb -> Task Text Ratio (×)')
    axA.set_title('A. Cross-Modal Grounding (Cucumber, Circuit)\nQuery Patch (Obj÷Emb) -> Task Text', fontweight='bold')
    axA.grid(axis='y', alpha=0.25)

    # Shared top figure legend across Panels A-E
    fig.legend(
        handles=legend_handles,
        labels=COND_LABELS + ['1.0× Equal / Random Area Baseline'],
        loc='upper center',
        bbox_to_anchor=(0.51, 0.985),
        ncol=5,
        frameon=True,
        framealpha=0.95,
        edgecolor='#bdc3c7',
        fontsize=8.6,
    )

    # -------------------------------------------------------------------------
    # Panel B: Hop-1 Cross-Image Obj->Obj Enrichment on Cucumber (Circuit Heads)
    # -------------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    x6 = np.arange(len(MODELS))
    w6 = 0.19
    for ci, (cond, clab, col) in enumerate(zip(CONDS, COND_LABELS, COND_COLORS)):
        vals = [
            data[m]['cucumber']['conditions'][cond]['region_attention']['circuit_top5pct_pw_heads']['hop1_obj_to_obj_enrichment']
            for m in MODELS
        ]
        axB.bar(x6 + (ci - 1.5) * w6, vals, width=w6, color=col, edgecolor='black', linewidth=0.55)
    axB.axhline(1.0, color='#34495e', ls='--', lw=1.25)
    axB.set_xticks(x6)
    axB.set_xticklabels(MODEL_SHORT, rotation=15)
    axB.set_ylabel('Hop-1 Obj->Obj Enrichment (× over Area Null)')
    axB.set_title('B. Hop-1 Obj->Obj Correspondence (Cucumber)\nVirtually Invariant Across Instructions', fontweight='bold')
    axB.grid(axis='y', alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel C: Hop-1 Obj->Obj Enrichment on Same-Embodiment USC xArm
    # -------------------------------------------------------------------------
    axC = fig.add_subplot(gs[0, 2])
    for ci, (cond, clab, col) in enumerate(zip(CONDS, COND_LABELS, COND_COLORS)):
        vals = [
            data[m]['xarm']['conditions'][cond]['region_attention']['circuit_top5pct_pw_heads']['hop1_obj_to_obj_enrichment']
            for m in MODELS
        ]
        axC.bar(x6 + (ci - 1.5) * w6, vals, width=w6, color=col, edgecolor='black', linewidth=0.55)
    axC.axhline(1.0, color='#34495e', ls='--', lw=1.25)
    axC.set_xticks(x6)
    axC.set_xticklabels(MODEL_SHORT, rotation=15)
    axC.set_ylabel('Hop-1 Obj->Obj Enrichment (× over Area Null)')
    axC.set_title('C. Hop-1 Obj->Obj Correspondence (USC xArm)\nSame-Embodiment OOD Benchmark', fontweight='bold')
    axC.grid(axis='y', alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel D: Hop-2 Readout Object Enrichment (Yuheng-4B vs Base-4B & 27B)
    # -------------------------------------------------------------------------
    axD = fig.add_subplot(gs[1, 0])
    h2_groups = [
        ('base_4b', 'cucumber', 'hop2_ref_obj_enrichment', 'Base-4B\nRef (Cuc)'),
        ('yuheng_4b', 'cucumber', 'hop2_ref_obj_enrichment', 'Yuheng-4B\nRef (Cuc)'),
        ('yuheng_4b', 'cucumber', 'hop2_qry_obj_enrichment', 'Yuheng-4B\nQry (Cuc)'),
        ('yuheng_4b', 'xarm', 'hop2_ref_obj_enrichment', 'Yuheng-4B\nRef (xArm)'),
        ('yuheng_27b', 'cucumber', 'hop2_qry_obj_enrichment', 'Yuheng-27B\nQry (Cuc)'),
    ]
    xd = np.arange(len(h2_groups))
    for ci, (cond, clab, col) in enumerate(zip(CONDS, COND_LABELS, COND_COLORS)):
        vals = [
            data[m][coh]['conditions'][cond]['region_attention']['circuit_top5pct_pw_heads'][metric]
            for (m, coh, metric, _) in h2_groups
        ]
        axD.bar(xd + (ci - 1.5) * w, vals, width=w, color=col, edgecolor='black', linewidth=0.55)
        if ci in (0, 1):
            for idx_g, (bx, bv) in enumerate(zip(xd + (ci - 1.5) * w, vals)):
                if idx_g in (1, 2):
                    axD.text(bx, bv + 0.06, f'{bv:.2f}×', ha='center', va='bottom', fontsize=6.8, fontweight='bold')
    axD.axhline(1.0, color='#34495e', ls='--', lw=1.25)
    axD.set_ylim(0, 3.85)
    axD.set_xticks(xd)
    axD.set_xticklabels([g[3] for g in h2_groups])
    axD.set_ylabel('Hop-2 Object Readout Enrichment (×)')
    axD.set_title('D. Hop-2 Final Readout (query_pos -> Object)\nStrongly Language-Gated in Yuheng', fontweight='bold')
    axD.grid(axis='y', alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel E: Downstream Progress Error (GT MAE in Percentage Points)
    # -------------------------------------------------------------------------
    axE = fig.add_subplot(gs[1, 1])
    mae_groups = [
        ('temporal_4b', 'xarm', 'Temp-4B\n(xArm)'),
        ('yuheng_4b', 'xarm', 'Yuheng-4B\n(xArm)'),
        ('yuheng_27b', 'xarm', 'Yuheng-27B\n(xArm)'),
        ('yuheng_4b', 'cucumber', 'Yuheng-4B\n(Cuc)'),
        ('yuheng_27b', 'cucumber', 'Yuheng-27B\n(Cuc)'),
    ]
    xe = np.arange(len(mae_groups))
    for ci, (cond, clab, col) in enumerate(zip(CONDS, COND_LABELS, COND_COLORS)):
        vals = [
            data[m][coh]['conditions'][cond]['prediction_metrics']['gt_mae_pct']
            for (m, coh, _) in mae_groups
        ]
        axE.bar(xe + (ci - 1.5) * w, vals, width=w, color=col, edgecolor='black', linewidth=0.55)
    axE.set_ylim(0, 20.5)
    axE.set_xticks(xe)
    axE.set_xticklabels([g[2] for g in mae_groups])
    axE.set_ylabel('Progress Prediction MAE (pp, ↓ better)')
    axE.set_title('E. Downstream Progress MAE (pp)\nYuheng Language-Gated vs. Temp-ICL Blind', fontweight='bold')
    axE.grid(axis='y', alpha=0.25)

    # -------------------------------------------------------------------------
    # Panel F: Rollout on Wuji Slip-Failure (`cucumber_7`) Across Instructions
    # -------------------------------------------------------------------------
    axF = fig.add_subplot(gs[1, 2])
    frames = np.arange(32)
    short_conds = ['Object-Centric', 'Embodiment-Centric', 'Task-Agnostic', 'Wrong-Object']
    for ci, (cond, sclab, col) in enumerate(zip(CONDS, short_conds, COND_COLORS)):
        seq_27b = 100.0 * np.asarray(
            data['yuheng_27b']['cucumber']['conditions'][cond]['prediction_metrics']['per_traj_predictions']['cucumber_7']
        )
        ls = '-' if ci in (0, 1) else '--'
        lw = 2.3 if ci in (0, 1) else 1.7
        axF.plot(frames, seq_27b, ls=ls, lw=lw, color=col, label=f'Yuheng-27B: {sclab}')
    seq_t4b = 100.0 * np.asarray(
        data['temporal_4b']['cucumber']['conditions']['object_original']['prediction_metrics']['per_traj_predictions']['cucumber_7']
    )
    axF.plot(frames, seq_t4b, ls=':', lw=2.0, color='#7f8c8d', label='Temporal-4B (Orig, Hand False-Pos)')
    axF.axhline(0.0, color='black', lw=1.0, alpha=0.5)
    axF.set_ylim(-5, 118)
    axF.set_xlabel('Video Frame Index (t = 0..31, Cucumber Slips Mid-Traj)')
    axF.set_ylabel('Predicted Task Progress (%)')
    axF.set_title('F. Wuji Slip-Failure (cucumber_7, GT End = 0%)\nRollouts Under Counterfactual Instructions', fontweight='bold')
    axF.legend(loc='upper left', fontsize=7.2, ncol=1, framealpha=0.93)
    axF.grid(alpha=0.25)

    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / 'fig11_instruction_conditioning_routing.png', bbox_inches='tight', dpi=220)
    fig.savefig(fig_dir / 'fig11_instruction_conditioning_routing.pdf', bbox_inches='tight')
    plt.close(fig)
    print('Saved polished fig11_instruction_conditioning_routing.{png,pdf}')


if __name__ == '__main__':
    plot_fig11_instruction_study(Path('/mnt/liuzihao/project/robometer/mech_interp/outputs'))
