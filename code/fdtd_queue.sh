#!/bin/bash
# sequential FDTD queue, 8 MPI ranks each; skips finished cases (copy of /content/code/fdtd_queue.sh, 15 Dec 2026)
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
O=/content/out/fdtd/runs; mkdir -p $O; cd /content/out/fdtd
run() { tag="$1_N$4_$2_r$3"; if [ -f $O/$tag.json ]; then echo skip $tag; return; fi
  echo "START $tag $(date -u +%H:%M)"; /content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py $1 $2 $3 $4 $O > $O/$tag.log 2>&1; grep -E "RESULT|error|Error" $O/$tag.log | tail -2; }
run swg TE 30 0
run swg TE 30 6
run swg TM 30 6
run ronset TE 30 0
run ronset TM 30 0
run slabend TE 30 0
run slabend TM 30 0
run swg TE 30 12
run swg TM 30 12
run swg TE 40 6
run swg TM 40 6
run slabend TE 40 0
run slabend TM 40 0
run ronset TM 40 0
echo QUEUE DONE $(date -u +%H:%M)
