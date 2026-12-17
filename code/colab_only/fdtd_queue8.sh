#!/bin/bash
# straight references for the bi-level FDTD steps (TM), same 5x4 cell; runs after queue7
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[f]dtd_queue7.sh' > /dev/null; do sleep 20; done
O=/content/out/fdtd/runs; P="/content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py"
for g in thin810 r180 r450 s450; do echo "START st_$g TM $(date -u +%H:%M)"
  $P st_$g TM 30 0 $O > $O/st_${g}_TM.log 2>&1; grep -E "RESULT|rror" $O/st_${g}_TM.log | tail -2; done
echo QUEUE8 DONE $(date -u +%H:%M)
