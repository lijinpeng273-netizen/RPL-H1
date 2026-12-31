#!/usr/bin/env bash
# Both students use the same three frozen H1 terrain teachers.
set -euo pipefail
case "${STUDENT:-distill}" in
    distill|hybrid) exec bash "$(dirname "${BASH_SOURCE[0]}")/run_h1.sh" "${STUDENT:-distill}" "$@" ;;
    *) echo "Set STUDENT to distill or hybrid." >&2; exit 2 ;;
esac
