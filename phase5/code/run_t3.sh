cd /tmp
for c in steps st180 st220; do /home/user/pmp/bin/mpirun -np 2 /home/user/pmp/bin/python -I /home/user/work/code/phase5/fdtd_nearfacet.py $c $1 30 8 6 /home/user/work/results/phase5_validation/task3_fdtd 2>&1 | grep -E "RESULT|Error" >> /home/user/work/results/phase5_validation/task3_fdtd/log_$1.txt; done
