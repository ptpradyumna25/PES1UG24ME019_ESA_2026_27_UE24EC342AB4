#!/bin/bash
# straight-strip references (N=0) for normalising each hand-off run in its OWN cell (PML eats the narrow strip's tail along x)
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[f]dtd_queue6.sh' > /dev/null; do sleep 20; done
P="/content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py"
go() { ex=$1; dir=$2; shift 2; mkdir -p $dir; echo "START EXTRA=$ex $* $(date -u +%H:%M)"
  EXTRA=$ex $P $1 $2 $3 $4 $dir $5 $6 > $dir/log_$2_N$4_W$5_s$6.log 2>&1; grep -E "RESULT|rror" $dir/log_$2_N$4_W$5_s$6.log | tail -2; }
go 2.0 /content/out/fdtd/runs_big2 swg TE 30 0 0.30 0.20
go 0.0 /content/out/fdtd/runs_small0 swg TE 30 0 0.30 0.20
go 0.0 /content/out/fdtd/runs_small0 swg TM 30 0 0.30 0.20
go 1.0 /content/out/fdtd/runs_big swg TE 30 0 0.28 0.18
go 1.0 /content/out/fdtd/runs_big swg TE 30 0 0.32 0.22
go 1.0 /content/out/fdtd/runs_big swg TM 30 0 0.28 0.18
go 1.0 /content/out/fdtd/runs_big swg TM 30 0 0.32 0.22
echo QUEUE7 DONE $(date -u +%H:%M)
