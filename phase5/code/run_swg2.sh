cd /tmp
run() { /home/user/pmp/bin/mpirun -np 2 /home/user/pmp/bin/python -I /home/user/work/code/phase5/swg_leaky.py "$@" 2>&1 | grep RESULT >> /home/user/work/results/phase5_validation/swg_facet_meep/swg_leaky.jsonl; }
while pgrep -f "swg_leaky.py $1 30 nosub" > /dev/null; do sleep 20; done
run $1 30 sub 1.0 10 8 300; run $1 24 sub 1.0 10 8 300; run $1 24 sub 1.01 10 8 300; run $1 24 nosub 1.0 10 8 300
