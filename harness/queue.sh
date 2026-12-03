#!/usr/bin/env bash
# queue.sh GPU WAIT_SENTINEL QUEUE_FILE
# Wait until WAIT_SENTINEL exists ("none" = start now), then run each line of QUEUE_FILE in order:
#   "<job.sh args with GPU field X>"   or   "CMD <name> <shell command>".
# A job whose <work>/logs/<name>.DONE exists is skipped, so a queue can be restarted safely.
GPU=$1; WAIT=$2; Q=$3
H=$(cd "$(dirname "$0")" && pwd)
W=${TFSQL_WORK:-$H/../work}
mkdir -p "$W/logs"
cd "$H"
LOG=$W/logs/queue_gpu$GPU.log
echo "[$(date '+%F %T')] queue gpu$GPU waiting for $WAIT" >> "$LOG"
while [ -n "$WAIT" ] && [ "$WAIT" != none ] && [ ! -e "$WAIT" ]; do sleep 60; done
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  if [[ "$line" == CMD\ * ]]; then
    name=$(echo $line | awk '{print $2}'); cmd=${line#CMD $name }
    if [ -e "$W/logs/$name.DONE" ]; then echo "skip $name (done)" >> "$LOG"; continue; fi
    echo "[$(date '+%F %T')] start: $line" >> "$LOG"
    env CUDA_VISIBLE_DEVICES=$GPU VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false \
      bash -c "$cmd" >> "$W/logs/$name.log" 2>&1 && touch "$W/logs/$name.DONE"
    echo "[$(date '+%F %T')] end ($?): $name" >> "$LOG"
    continue
  fi
  name=$(echo $line | awk '{print $1}')
  if [ -e "$W/logs/$name.DONE" ]; then echo "skip $name (done)" >> "$LOG"; continue; fi
  echo "[$(date '+%F %T')] start: $line" >> "$LOG"
  ./job.sh $(echo $line | awk -v g=$GPU '{$6=g; print}')
  echo "[$(date '+%F %T')] end ($?): $name" >> "$LOG"
done < "$Q"
echo "[$(date '+%F %T')] queue gpu$GPU finished" >> "$LOG"
touch "$W/logs/queue_gpu$GPU.DONE"
