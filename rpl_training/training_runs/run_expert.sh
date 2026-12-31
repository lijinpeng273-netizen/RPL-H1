#!/usr/bin/env bash
# EXPERT=stones|stairs|slopes selects the H1 terrain teacher.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_h1.sh" teacher \
    --expert "${EXPERT:?Set EXPERT to stones, stairs or slopes}" "$@"
