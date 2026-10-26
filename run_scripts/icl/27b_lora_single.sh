#!/usr/bin/env bash
set -euo pipefail
# Four GPUs by default; GPUS_PER_NODE can explicitly override the allocation.
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" single 27b_lora "$@"
