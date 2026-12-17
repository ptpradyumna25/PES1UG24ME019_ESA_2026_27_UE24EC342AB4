#!/bin/bash
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
P=/content/meepenv/bin/python
# (1) 2-D cell/leak checks now, 2 workers
$P /content/code/conv_cell.py /content/out/conv 2 A > /content/out/conv_A.log 2>&1
$P /content/code/conv_cell.py /content/out/conv 2 B > /content/out/conv_B.log 2>&1
# (2) after the running SWG tolerance batch: its new 1.45/1.65 points, then the 3-D cell/leak checks
while pgrep -f '[s]ens_stations.py /content/out/sens 4 swg' > /dev/null; do sleep 20; done
$P /content/code/sens_stations.py /content/out/sens 4 swg > /content/out/sens_swg2.log 2>&1
$P /content/code/conv_cell.py /content/out/conv 4 C > /content/out/conv_C.log 2>&1
echo CHAIN4 DONE $(date -u +%H:%M) >> /content/out/conv_C.log