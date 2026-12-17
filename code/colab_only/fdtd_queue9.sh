#!/bin/bash
# replaces queue7 (rest) + queue8: bi-level straight TM references first, then width-bias strip references
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[f]dtd_steps.py' > /dev/null; do sleep 20; done
O=/content/out/fdtd/runs; P="/content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py"
for g in thin810 r180 r450 s450; do echo "START st_$g TM $(date -u +%H:%M)"
  $P st_$g TM 30 0 $O > $O/st_${g}_TM.log 2>&1; grep -E "RESULT|rror" $O/st_${g}_TM.log | tail -2; done
B=/content/out/fdtd/runs_big
for a in "TE 0.28 0.18" "TM 0.28 0.18" "TE 0.32 0.22" "TM 0.32 0.22"; do set -- $a; echo "START N0 big $1 $2 $3 $(date -u +%H:%M)"
  EXTRA=1.0 $P swg $1 30 0 $B $2 $3 > $B/log_$1_N0_W$2_s$3.log 2>&1; grep -E "RESULT|rror" $B/log_$1_N0_W$2_s$3.log | tail -2; done
echo QUEUE9 DONE $(date -u +%H:%M)
