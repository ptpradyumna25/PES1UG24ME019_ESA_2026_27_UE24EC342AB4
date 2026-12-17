#!/bin/bash
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
while pgrep -f '[c]hain4.sh' > /dev/null; do sleep 30; done
/content/meepenv/bin/python /content/code/sens_stations.py /content/out/sens 4 ov > /content/out/sens_ov.log 2>&1
echo CHAIN5 DONE $(date -u +%H:%M) >> /content/out/sens_ov.log
