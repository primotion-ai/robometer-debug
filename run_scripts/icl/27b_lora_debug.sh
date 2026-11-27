#!/usr/bin/env bash
set -euo pipefail
# Real batch/workers and dataset; three updates, no SwanLab/eval/checkpoint writes.
exec bash "$(dirname "${BASH_SOURCE[0]}")/launch.sh" debug 27b_lora "$@"
