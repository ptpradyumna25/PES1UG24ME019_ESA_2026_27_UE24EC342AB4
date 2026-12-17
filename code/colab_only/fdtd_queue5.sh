#!/bin/bash
# Hand-off REDO in the larger cell (EXTRA = 1 um per side): the 4x3 um cell clipped the mode tail (big-cell TE N8 0.9072 vs 0.8708).
# Order: nominal N12 (ripple mean), convergence of the big cell (EXTRA 2), width bias.  Runs after queue4.
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[f]dtd_queue4.sh' > /dev/null; do sleep 20; done
P="/content/meepmpi/bin/mpirun -np 8 /content/meepmpi/bin/python /content/code/fdtd_steps.py"
go() { ex=$1; dir=$2; shift 2; mkdir -p $dir; echo "START EXTRA=$ex $* $(date -u +%H:%M)"
  EXTRA=$ex $P $1 $2 $3 $4 $dir $5 $6 > $dir/log_$2_N$4_W$5_s$6.log 2>&1; grep -E "RESULT|rror" $dir/log_$2_N$4_W$5_s$6.log | tail -2; }
B=/content/out/fdtd/runs_big; B2=/content/out/fdtd/runs_big2
go 1.0 $B swg TE 30 12 0.30 0.20
go 1.0 $B swg TM 30 12 0.30 0.20
go 2.0 $B2 swg TE 30 8 0.30 0.20
go 1.0 $B swg TE 30 8 0.28 0.18
go 1.0 $B swg TE 30 8 0.32 0.22
go 1.0 $B swg TM 30 8 0.28 0.18
go 1.0 $B swg TM 30 8 0.32 0.22
echo QUEUE5 DONE $(date -u +%H:%M)
