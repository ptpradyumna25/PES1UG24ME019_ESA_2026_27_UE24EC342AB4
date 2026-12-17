#!/bin/bash
# rerun of the two bi-level straight refs lost in the reset (spectra needed), after queue10
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[f]dtd_queue10.sh' > /dev/null; do sleep 20; done
O=/content/out/fdtd/runs; P="/content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py"
for g in thin810 r180; do echo "START st_$g TM $(date -u +%H:%M)"
  $P st_$g TM 30 0 $O > $O/st_${g}_TM.log 2>&1; grep -E "RESULT|rror" $O/st_${g}_TM.log | tail -2; done
echo QUEUE11 DONE $(date -u +%H:%M)
