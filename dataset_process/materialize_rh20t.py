#!/usr/bin/env python3
"""Replace RH20T asset symlinks with checksum-verified regular files in place."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time


def materialize_file(path):
    path = Path(path)
    original_link = os.readlink(path)
    source = path.resolve(strict=True)
    before = source.stat()
    if not source.is_file():
        raise ValueError(f'Expected a file target: {path}')
    fd, temporary = tempfile.mkstemp(prefix='.materializing-', dir=path.parent)
    temporary = Path(temporary)
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, 'wb') as target, source.open('rb') as stream:
            while block := stream.read(8 * 1024 * 1024):
                digest.update(block)
                target.write(block)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'Source changed during copy: {source}')
        copied = hashlib.sha256()
        with temporary.open('rb') as stream:
            while block := stream.read(8 * 1024 * 1024):
                copied.update(block)
        if temporary.stat().st_size != before.st_size or digest.digest() != copied.digest():
            raise RuntimeError(f'Copy verification failed: {path}')
        shutil.copystat(source, temporary)
        if not path.is_symlink() or os.readlink(path) != original_link:
            raise RuntimeError(f'Destination changed during copy: {path}')
        temporary.replace(path)
        return before.st_size
    finally:
        temporary.unlink(missing_ok=True)


def materialize(root, workers=4):
    root = Path(root).absolute()
    if root.is_symlink():
        raise ValueError('Pass the actual dataset directory, not a symlink')
    manifest_path = root/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('collection') != 'rh20t_all':
        raise ValueError('Expected an rh20t_all cache')
    links = sorted(p for p in root.rglob('*') if p.is_symlink())
    for path in links:
        if path.parent not in (root/'frames', root/'embeddings') or not path.is_file():
            raise ValueError(f'Unexpected or broken symlink: {path}')
    total_bytes = sum(p.stat().st_size for p in links)
    if shutil.disk_usage(root).free < total_bytes + 1024**3:
        raise RuntimeError('Insufficient free space to materialize all assets')
    print(json.dumps(dict(files=len(links),bytes=total_bytes,workers=workers)), flush=True)
    copied_bytes, last_log = 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for completed, size in enumerate(pool.map(materialize_file, links), 1):
            copied_bytes += size
            if time.monotonic()-last_log >= 15 or completed == len(links):
                print(f'{completed}/{len(links)} files; {copied_bytes/1024**3:.2f}/{total_bytes/1024**3:.2f} GiB verified', flush=True)
                last_log = time.monotonic()
    remaining = [str(p) for p in root.rglob('*') if p.is_symlink()]
    if remaining:
        raise RuntimeError(f'Symlinks remain: {remaining[:5]}')
    manifest['asset_mode'] = 'copy'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    report = dict(files_materialized=len(links),bytes_materialized=copied_bytes,
                  checksum='SHA-256 source stream vs destination readback',
                  symlinks_remaining=0,completed_at=datetime.now(timezone.utc).isoformat())
    (root/'materialization.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/dataset/robometer-1m/rh20t_all'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(materialize(args.root,args.workers),indent=2))


if __name__ == '__main__':
    main()
