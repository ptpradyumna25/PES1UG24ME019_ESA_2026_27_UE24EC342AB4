#!/bin/bash
# queue 3 (replaces queue 2 after its current job): 4 MPI ranks, so that 4 MPB workers (SWG tolerance) can run alongside
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
pkill -f '[f]dtd_queue2.sh'
while pgrep -f '[f]dtd_steps.py' > /dev/null; do sleep 10; done
O=/content/out/fdtd/runs; mkdir -p $O
run() { tag="$1_N$4_$2_r$3"; [ -n "$5" ] && tag="${tag}_W$(python3 -c "print(int(round($5*1e3)))")_s$(python3 -c "print(int(round($6*1e3)))")"
  if [ -f $O/$tag.json ]; then echo skip $tag; return; fi
  echo "START $tag $(date -u +%H:%M)"; /content/meepmpi/bin/mpirun -np 4 /content/meepmpi/bin/python /content/code/fdtd_steps.py $1 $2 $3 $4 $O $5 $6 > $O/$tag.log 2>&1; grep -E "RESULT|error|Error" $O/$tag.log | tail -2; }
run slabend TM 30 0
for p in TE TM; do run swg $p 30 12 0.30 0.20; done
for p in TE TM; do run swg $p 30 8 0.28 0.18; run swg $p 30 8 0.32 0.22; done
run swg TE 40 8 0.30 0.20
run swg TM 40 8 0.30 0.20
echo QUEUE3 DONE $(date -u +%H:%M)