#!/bin/bash
# after runtime reset: remaining references (bi-level TM r450/s450; width-bias strips in the 6x5 cell)
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
O=/content/out/fdtd/runs; B=/content/out/fdtd/runs_big; mkdir -p $O $B
P="/content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py"
for g in r450 s450; do echo "START st_$g TM $(date -u +%H:%M)"
  $P st_$g TM 30 0 $O > $O/st_${g}_TM.log 2>&1; grep -E "RESULT|rror" $O/st_${g}_TM.log | tail -2; done
for a in "TE 0.28 0.18" "TM 0.28 0.18" "TE 0.32 0.22" "TM 0.32 0.22"; do set -- $a; echo "START N0 big $1 $2 $3 $(date -u +%H:%M)"
  EXTRA=1.0 $P swg $1 30 0 $B $2 $3 > $B/log_$1_N0_W$2_s$3.log 2>&1; grep -E "RESULT|rror" $B/log_$1_N0_W$2_s$3.log | tail -2; done
echo QUEUE10 DONE $(date -u +%H:%M)
