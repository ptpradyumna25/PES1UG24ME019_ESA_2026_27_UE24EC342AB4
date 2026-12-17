# each line -> one EME run; info per cell saved next to the result
cat queue_eme.txt | xargs -P 3 -L 1 bash -c 'tag=$(echo "$@" | tr " " "_"); INFO=/home/user/work/results/phase5_validation/eme/info_$tag.json NW=1 /home/user/venv/bin/python eme_run.py "$@" >> /home/user/work/results/phase5_validation/eme/device.jsonl 2>> /home/user/work/results/phase5_validation/eme/err_$tag.log' _
