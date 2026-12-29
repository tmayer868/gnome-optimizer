#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "Usage: $0 [--3k | --resume-3k CHECKPOINT | --gnome | --small]" >&2
    exit 2
}

case "$*" in
    --resume-3k\ *)
        [[ $# == 2 && -n "$2" ]] || usage
        export GNOME_3K_CHECKPOINT="$2"
        config=modded_nanogpt_hybrid_3k_resume.py ;;
    "")        config=modded_nanogpt_hybrid.py ;;
    --3k)      config=modded_nanogpt_hybrid_3k.py ;;
    --gnome)   config=modded_nanogpt_hybrid_gnome.py ;;
    --small)   config=modded_nanogpt_hybrid_small.py ;;
    *)         usage ;;
esac

exec uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
    --config "experiments/configs/transformers/$config"
