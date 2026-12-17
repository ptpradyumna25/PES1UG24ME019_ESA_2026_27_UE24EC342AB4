#!/bin/bash
# FDTD cell-size check of the chosen hand-off (EXTRA = 1 um more oxide on every side); runs after queue 3
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[f]dtd_queue3.sh' > /dev/null; do sleep 20; done
O=/content/out/fdtd/runs_big; mkdir -p $O
for p in TE TM; do echo "START big $p $(date -u +%H:%M)"
  EXTRA=1.0 /content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py swg $p 30 8 $O 0.30 0.20 > $O/big_$p.log 2>&1
  grep -E "RESULT|rror" $O/big_$p.log | tail -2; done
echo QUEUE4 DONE $(date -u +%H:%M)
