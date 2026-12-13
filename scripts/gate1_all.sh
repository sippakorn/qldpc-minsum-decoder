#!/bin/sh
# Gate 1 run sequence (E1-E4 of docs/study-plan-v2.md), in order of value.
# Usage: sh scripts/gate1_all.sh [workers]      (from the repository root)
# On the sprint machine (2 cores): steps 1-3 about 30 min, step 4 about
# 1.5 h, step 5 minutes, step 6 about 1.5 h. Outputs in results/gate1/.
set -e
W=${1:-2}
ALL="MS MSDloc MSDloc1 MSDguess SC SB SPL1 SPL2 SPL3 SPL1rand SPL2rand SPL3rand"
python scripts/validate_ducrest.py                                                           # E1: must say ALL PASS
python scripts/gate1_run.py --d 7 9 11 --wmax 3 --decoders $ALL --workers $W                 # E2 (H1) and the weight<=3 rows
python scripts/gate1_run.py --d 9 --wmin 4 --wmax 4 --decoders $ALL --workers $W             # E3 at weight 4, E4
python scripts/gate1_run.py --d 7 --wmin 4 --wmax 4 --decoders $ALL --workers $W             # T7 weight 4 (2w >= d: logical failures appear)
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MS MSDloc MSDloc1 SB --workers $W          # E3 weight 5, cheap rows
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MSDguess --kmax 2 --workers $W             # E3 weight 5, R_guess k<=2 (all errors)
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MSDguess --kmax 3 --nondeg-only --workers $W   # E3 weight 5, rho_nd for k<=3
python scripts/make_tables.py
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders SPL1 SPL2 SPL3 SPL1rand SPL2rand SPL3rand SC --workers $W   # E4 at weight 5 (slow)
python scripts/make_tables.py
