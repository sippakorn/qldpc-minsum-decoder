#!/bin/sh
# Runs R3 (T11 up to weight 5) and then R6 (T13 up to weight 5, with the weight-6
# test of three L-shapes) in the background. Claude-written, disclosed.
#
#   sh scripts/r3_r6.sh [workers]     start, or resume after a stop, crash or reboot
#   tail -f results/long/run.log      watch (Ctrl-C leaves the runs going)
#   sh scripts/r3_r6.sh stop          stop; nothing finished is lost
#
# Default: one worker per CPU core. Options of scripts/long_runs.py go after the
# number of workers, for example "sh scripts/r3_r6.sh 8 --r6-wmax 4". The tests
# and the validation run first (about half a minute the first time) and must
# pass. Needs Linux, WSL or macOS.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
OUT=results/long
mkdir -p $OUT

if [ "$1" = stop ]; then
    if [ -f $OUT/pid ] && ps -o args= -p "$(cat $OUT/pid)" 2>/dev/null | grep -q long_runs.py; then
        kill "$(cat $OUT/pid)"
        echo "Stopping. The same start command resumes from here."
    else
        echo "The runs are not going."
    fi
    exit 0
fi

W=${1:-$($PY -c 'import os; print(os.cpu_count())')}
[ $# -gt 0 ] && shift   # anything after the number of workers goes to long_runs.py
if [ -f $OUT/pid ] && ps -o args= -p "$(cat $OUT/pid)" 2>/dev/null | grep -q long_runs.py; then
    echo "The runs are already going (process $(cat $OUT/pid)). Watch: tail -f $OUT/run.log"
    exit 0
fi

$PY -m pytest tests/test_enum.py -q
$PY scripts/validate_ducrest.py

nohup nice -n 10 $PY scripts/long_runs.py R3 R6 --workers "$W" "$@" >> $OUT/run.log 2>&1 &
echo $! > $OUT/pid
sleep 8
if ! kill -0 "$(cat $OUT/pid)" 2>/dev/null && ! tail -1 $OUT/run.log | grep -q "ALL RUNS FINISHED"; then
    echo "The runs stopped at once. The end of $OUT/run.log:"
    tail -5 $OUT/run.log
    exit 1
fi
tail -3 $OUT/run.log
echo
echo "R3 and then R6 are going with $W workers (process $(cat $OUT/pid)). You can close this terminal."
echo "Watch: tail -f $OUT/run.log      Stop: sh scripts/r3_r6.sh stop      Resume: the same command as now"
