#!/usr/bin/env bash
set -e

python -m catechol_hybrid.run_full_cv \
  --data-dir data/catechol-benchmark-hackathon \
  --out submission.csv
