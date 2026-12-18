#!/bin/bash
# STOPRULE (user-approved 2026-09-29 20:2x): stop a seed once its per-epoch validation is >= 95.0 % on TWO CONSECUTIVE epochs, both >= E12
# ("after epoch 11"), then that run's last checkpoint is the one scored. Kills ONLY the PIDs listed below (my jobs), by PID, after checking
# the PID's cmdline still carries "--run_name NAME ". Never pkill. Log: logs/stoprule.log. Usage: stoprule.sh NAME:PID [NAME:PID ...]
set -u
cd $HOME/remote-work/ZFINAL_20261001
LOG=logs/stoprule.log; echo "$(date +%H:%M) start: $*" >> $LOG
declare -A PID; for a in "$@"; do PID[${a%%:*}]=${a##*:}; done
while [ ${#PID[@]} -gt 0 ]; do
  for N in "${!PID[@]}"; do P=${PID[$N]}
    if ! ps -o args= -p $P 2>/dev/null | grep -q -- "--run_name $N "; then echo "$(date +%H:%M) $N pid $P gone (finished or died) -> unwatched" >> $LOG; unset PID[$N]; continue; fi
    hit=$(grep -E "^Epoch +[0-9]+/" logs/$N.log 2>/dev/null | awk '{e=$2; sub("/.*","",e); a=$5; sub("%","",a); if (e+0>=12 && a+0>=95.0) {if (prev==e-1) {print e; exit} prev=e} else prev=-9}')
    if [ -n "$hit" ]; then kill $P && echo "$(date +%H:%M) STOP $N pid $P: val >= 95 % on E$((hit-1)) and E$hit -> score checkpoint_E$hit" >> $LOG; unset PID[$N]; fi
  done
  sleep 60
done
echo "$(date +%H:%M) nothing left to watch, exit" >> $LOG
