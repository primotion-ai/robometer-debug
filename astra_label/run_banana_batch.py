"""Annotate the six banana/red-plate trajectories using official Astra and the existing prompts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astra_label.backend import CodexBackend, write_json
from astra_label.connection import Connection
from astra_label.data import load_trajectory
from astra_label.pipeline import make_anchors, run, save_frame, validate_reference
from astra_label.prompts import REFERENCE_SCHEMA, reference_prompt
from astra_label.run_drawer_batch import SharedReferenceBackend

PACKAGE = Path(__file__).resolve().parent
OUTPUT = PACKAGE / 'outputs' / 'banana_red_plate_official_0_20_31'
DATA = Path('/mnt_slow/dataset/robometer-1m')
CATEGORY = 'aliangdw_usc_xarm_policy_ranking_usc_xarm_policy_ranking'
TASK = 'Put the banana on the red plate'
REFERENCE_ID = '11210ee0-2e3d-4f82-9319-91b0ff5b3d0d'
KEYFRAMES = [0, 20, 31]
IDS = [
    '7db062cd-38c6-4307-a672-51a956b73095',
    'b996d26a-b4dc-446c-9ba4-a8b1cbb2f06f',
    'b4b680a5-a5a7-4458-ab89-3b1491f2db4e',
    '9c64e9bd-4e2c-4c50-9b8f-8920e88a3aed',
    REFERENCE_ID,
    'e51140b4-7742-4023-aaf3-f38b3f30696f',
]


class OfficialConnection(Connection):
    """Use saved ChatGPT login and OpenAI defaults, ignoring custom provider configuration."""

    def process_settings(self):
        _, env = super().process_settings()
        return ['--ignore-user-config', '-c', 'model_provider="openai"'], env


def config_for(trajectory_id, data_root):
    return {
        'data_root': str(data_root),
        # Default make_anchors assigns equal progress to the ordered selected keyframes.
        'reference': {'category': CATEGORY, 'id': REFERENCE_ID, 'keyframes': KEYFRAMES},
        'target': {'category': CATEGORY, 'id': trajectory_id},
        'instruction': TASK, 'model': 'gpt-6-astra', 'reasoning': 'high',
        'batch_size': 32, 'context_frames': 2, 'overview_frames': 8,
        'reference_neighbors': 1, 'max_image_side': 768, 'timeout': 900,
    }


def calibrate(output, data_root):
    trajectory = load_trajectory(data_root, CATEGORY, REFERENCE_ID)
    anchors = make_anchors(KEYFRAMES, len(trajectory.frames))
    indices = sorted({j for i in KEYFRAMES for j in range(max(0, i-1), min(len(trajectory.frames), i+2))})
    folder = output / 'reference_calibration'
    images_dir = folder / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    images = [save_frame(trajectory.frames, i, 'REFERENCE', images_dir, 768) for i in indices]
    manifest = [{'role': 'reference', 'frame_index': i, 'file': p.name} for i, p in zip(indices, images)]
    prompt = reference_prompt(TASK, trajectory.task, anchors, manifest)
    connection = OfficialConnection()
    rubric = CodexBackend(folder, connection=connection).ask('reference', prompt, images, REFERENCE_SCHEMA)
    validate_reference(rubric, anchors)
    write_json(folder / 'rubric.json', rubric)
    write_json(folder / 'shared_input.json', {
        'prompt': prompt, 'image_hashes': [hashlib.sha256(p.read_bytes()).hexdigest() for p in images],
        'connection': connection.public(), 'model': 'gpt-6-astra', 'reasoning': 'high',
    })


def annotate(trajectory_id, output, data_root):
    folder = output / trajectory_id
    folder.mkdir(parents=True, exist_ok=True)
    config = config_for(trajectory_id, data_root)
    write_json(folder / 'job.json', config)
    backend = SharedReferenceBackend(folder, output)
    backend.target.connection = OfficialConnection()
    run(config, folder, backend=backend)
    return trajectory_id


def summarize(output, data_root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    reference = load_trajectory(data_root, CATEGORY, REFERENCE_ID)
    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(2, 3, height_ratios=[2.6, 1], hspace=.4)
    ax = fig.add_subplot(grid[0, :])
    summary, all_labels = [], []
    colors = plt.get_cmap('tab10').colors
    for n, ident in enumerate(IDS):
        result = json.loads((output / ident / 'labels.json').read_text())
        raw = json.loads((output / ident / 'chunks' / 'target_000000_000031.json').read_text())
        labels = result['labels']
        assert labels == raw['labels'], 'Exported labels differ from the raw model response'
        assert [v['frame_index'] for v in labels] == list(range(32))
        assert result['reference']['id'] == REFERENCE_ID
        assert result['score_source'] == 'model_direct_no_postprocessing'
        assert all(0 <= v['progress'] <= 1 for v in labels)
        is_ref = ident == REFERENCE_ID
        values = [v['progress'] for v in labels]
        ax.plot(range(32), values, color=colors[n], linewidth=2.7 if is_ref else 1.8,
                marker='.', markersize=4, label=ident[:8] + (' (ICL reference)' if is_ref else ''))
        if is_ref:
            ax.scatter(KEYFRAMES, [values[i] for i in KEYFRAMES], marker='D', facecolors='white',
                       edgecolors=colors[n], s=65, linewidths=1.7, zorder=6)
        review = [v['frame_index'] for v in labels if v['needs_review']]
        summary.append({'id': ident, 'is_reference': is_ref, 'frames': len(labels),
                        'initial_progress': values[0], 'final_progress': values[-1],
                        'max_progress': max(values), 'needs_review_frames': review,
                        'decrease_count': sum(b < a for a, b in zip(values, values[1:]))})
        all_labels.extend({'trajectory_id': ident, **v} for v in labels)
    for index in KEYFRAMES:
        ax.axvline(index, color='gray', linestyle=':', alpha=.3)
    ax.set(title=TASK + '\nGPT-6 Astra (high) | official OpenAI | direct model scores',
           xlabel='Stored frame index (zero-based)', ylabel='Task progress', xlim=(0, 31), ylim=(-.025, 1.04))
    ax.set_xticks([0, 5, 10, 15, 20, 25, 31])
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.2)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    for n, (index, progress) in enumerate(zip(KEYFRAMES, [0, 50, 100])):
        panel = fig.add_subplot(grid[1, n])
        panel.imshow(reference.frames[index])
        panel.set_title(f'ICL reference: index {index} = {progress}%', fontsize=11)
        panel.axis('off')
    fig.text(.5, .025, 'All 192 scores are direct model outputs; lines join observations. '
             'Reference anchors are equally spaced by selected-keyframe order.', ha='center', fontsize=9)
    fig.savefig(output / 'comparison.png', dpi=180, bbox_inches='tight')
    fig.savefig(output / 'comparison.pdf', bbox_inches='tight')
    fig.savefig(output / 'comparison.svg', bbox_inches='tight')
    plt.close(fig)
    write_json(output / 'summary.json', summary)
    with (output / 'all_labels.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_labels[0]))
        writer.writeheader()
        writer.writerows(all_labels)
    # Audit the actual saved CLI command for every fresh model request.
    commands = sorted(output.glob('*/calls/*/command.json'))
    assert len(commands) == 7, f'Expected one calibration and six target calls, got {len(commands)}'
    for path in commands:
        command = json.loads(path.read_text())
        assert '--ignore-user-config' in command and 'model_provider="openai"' in command
        assert command[command.index('--model')+1] == 'gpt-6-astra'
    write_json(output / 'COMPLETE.json', {
        'trajectories': 6, 'direct_frame_labels': len(all_labels), 'model_calls': len(commands),
        'model': 'gpt-6-astra', 'reasoning': 'high', 'provider': 'openai',
        'authentication': 'saved ChatGPT login', 'ignore_user_config': True,
        'reference_id': REFERENCE_ID, 'anchors': make_anchors(KEYFRAMES, 32),
        'all_exported_labels_equal_raw_responses': True, 'score_postprocessing': 'none',
        'prompt_module_sha256': hashlib.sha256((PACKAGE / 'prompts.py').read_bytes()).hexdigest(),
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    output, data_root = args.output.resolve(), args.data_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        summarize(output, data_root)
        return
    for ident in IDS:
        trajectory = load_trajectory(data_root, CATEGORY, ident)
        assert trajectory.task == TASK and trajectory.frames.shape == (32, 240, 320, 3)
        previous = json.loads((PACKAGE.parent / 'eval_figure' / 'output' / 'usc_xarm' /
                               'official4b' / 'raw' / f'{ident}.json').read_text())
        assert hashlib.sha256(trajectory.frames.tobytes()).hexdigest() == previous['frame_sha256']
        if args.prepare_only:
            run(config_for(ident, data_root), output / ident, prepare_only=True)
    if args.prepare_only:
        print('Prepared all six trajectories; no model calls.', flush=True)
        return
    calibrate(output, data_root)
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(annotate, ident, output, data_root): ident for ident in IDS}
        for future in as_completed(futures):
            try:
                print(f'COMPLETE {future.result()}', flush=True)
            except Exception as exc:
                errors.append({'id': futures[future], 'error': str(exc)})
                print(f'FAILED {futures[future]}: {exc}', flush=True)
    write_json(output / 'errors.json', errors)
    if errors:
        raise SystemExit('Some trajectories failed; inspect errors.json and rerun to resume cached calls.')
    summarize(output, data_root)


if __name__ == '__main__':
    main()
