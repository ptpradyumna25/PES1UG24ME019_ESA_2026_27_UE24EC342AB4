cd /tmp
run() { /home/user/pmp/bin/mpirun -np 2 /home/user/pmp/bin/python -I /home/user/work/code/phase5/swg_leaky.py "$@" 2>&1 | grep RESULT >> /home/user/work/results/phase5_validation/swg_facet_meep/swg_leaky.jsonl; }
while pgrep -f "run_swg2.sh $1" > /dev/null; do sleep 30; done
run $1 30 nosub 1.0 10 8 300; run $1 36 sub 1.0 10 8 300; run $1 36 nosub 1.0 10 8 300
