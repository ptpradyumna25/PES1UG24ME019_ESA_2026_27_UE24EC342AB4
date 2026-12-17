#!/bin/bash
# normalisation sanity in the big cell: straight 200 nm strip (N0), must give T = 1; runs after queue5
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[f]dtd_queue5.sh' > /dev/null; do sleep 20; done
B=/content/out/fdtd/runs_big
for p in TE TM; do echo "START N0 big $p $(date -u +%H:%M)"
  EXTRA=1.0 /content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py swg $p 30 0 $B 0.30 0.20 > $B/log_N0_$p.log 2>&1
  grep -E "RESULT|rror" $B/log_N0_$p.log | tail -2; done
echo QUEUE6 DONE $(date -u +%H:%M)
