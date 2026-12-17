#!/bin/bash
# queue 2 (copy of /content/code/fdtd_queue2.sh, 15 Dec 2026 21:15 local): replaces queue 1 after its current job
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
pkill -f '[f]dtd_queue.sh'
while pgrep -f '[f]dtd_steps.py' > /dev/null; do sleep 10; done
O=/content/out/fdtd/runs; mkdir -p $O; cd /content/out/fdtd
run() { tag="$1_N$4_$2_r$3"; [ -n "$5" ] && tag="${tag}_W$(python3 -c "print(int(round($5*1e3)))")_s$(python3 -c "print(int(round($6*1e3)))")"
  if [ -f $O/$tag.json ]; then echo skip $tag; return; fi
  echo "START $tag $(date -u +%H:%M)"; /content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py $1 $2 $3 $4 $O $5 $6 > $O/$tag.log 2>&1; grep -E "RESULT|error|Error" $O/$tag.log | tail -2; }
for p in TE TM; do run swg $p 30 8 0.30 0.20; run swg $p 30 8 0.35 0.22; run swg $p 30 8 0.40 0.25; done
run swg TM 30 6
run ronset TE 30 0; run ronset TM 30 0; run slabend TE 30 0; run slabend TM 30 0
for p in TE TM; do run swg $p 30 12 0.30 0.20; run swg $p 30 12 0.35 0.22; run swg $p 30 12 0.40 0.25; done
run swg TE 30 12; run swg TM 30 12
run slabend TE 40 0; run slabend TM 40 0; run ronset TM 40 0; run swg TE 40 6
echo QUEUE2 DONE $(date -u +%H:%M)
