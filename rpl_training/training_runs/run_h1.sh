#!/usr/bin/env bash
# Run from the repository root in a PyTorch + MuJoCo environment.
set -euo pipefail
if [[ "${ROBOT:-h1}" != h1 ]]; then
    echo "These launchers support only ROBOT=h1." >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
launcher=("${PYTHON:-python}")
if (( ${NGPUS:-1} > 1 )); then
    launcher+=(-m torch.distributed.run --standalone --nproc_per_node="$NGPUS")
fi
exec "${launcher[@]}" -m rpl_training.h1.train "$@"
