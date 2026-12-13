#!/bin/sh
# Gate 1 run sequence (E1-E4 of docs/study-plan-v2.md), in order of value.
# Usage: sh scripts/gate1_all.sh [workers]      (from the repository root)
# Sprint machine (2 cores): steps 1-4 about 35 min; step 5 about 45 min;
# step 6 minutes; steps 7-8 about 2.5 h (exact F_5 counts and E4 at weight 5;
# optional for Gate 1). Outputs in results/gate1/.
set -e
W=${1:-2}
ALL="MS MSDloc MSDloc1 MSDguess SC SB SPL1 SPL2 SPL3 SPL1rand SPL2rand SPL3rand"
python scripts/validate_ducrest.py                                                           # 1 E1: must say ALL PASS
python scripts/gate1_run.py --d 7 9 11 --wmax 3 --decoders $ALL --workers $W                 # 2 E2 (H1) and the weight<=3 rows
python scripts/gate1_run.py --d 9 --wmin 4 --wmax 4 --decoders $ALL --workers $W             # 3 E3 at weight 4, E4
python scripts/gate1_run.py --d 7 --wmin 4 --wmax 4 --decoders $ALL --workers $W             # 4 T7 weight 4 (2w >= d: logical failures appear)
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MS SB MSDloc MSDloc1 --kmax 2 --workers $W      # 5 weight 5, all errors, k<=2
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MSDloc MSDloc1 MSDguess --kmax 3 --nondeg-only --workers $W   # 6 rho_nd at weight 5, k<=3
python scripts/make_tables.py
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MSDguess --kmax 2 --workers $W                   # 7 exact F_5 of R_guess k<=2
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders SPL1 SPL2 SPL3 SPL1rand SPL2rand SPL3rand SC --workers $W   # 8 E4 at weight 5
python scripts/make_tables.py
