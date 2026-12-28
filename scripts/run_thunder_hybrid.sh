#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "$*" in
    "")        config=modded_nanogpt_hybrid.py ;;
    --3k)      config=modded_nanogpt_hybrid_3k.py ;;
    --gnome)   config=modded_nanogpt_hybrid_gnome.py ;;
    --small)   config=modded_nanogpt_hybrid_small.py ;;
    *)         echo "Usage: $0 [--3k | --gnome | --small]" >&2; exit 2 ;;
esac

exec uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
    --config "experiments/configs/transformers/$config"
