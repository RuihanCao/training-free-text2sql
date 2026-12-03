#!/usr/bin/env bash
# job.sh RUN_PREFIX EVAL_SET PROMPT SEEDS N GPU MODEL QUANT TOKENIZER [EXTRA_GEN_ARGS...]
# gen (all seeds, one model load) -> eval stage a (CPU) -> SC gen (one model load) -> eval stage b
# -> for c142/aw498 also score the same system outputs against the original (and, for aw498,
#    the replaced "mini") gold.
# Env: PY (python, default: python3), TFSQL_WORK (outputs, default: <repo>/work), TFSQL_DATA.
set -uo pipefail
RUN=$1; SET=$2; PROMPT=$3; SEEDS=$4; N=$5; GPU=$6; MODEL=$7; QUANT=$8; TOK=$9; shift 9
EXTRA="$*"
H=$(cd "$(dirname "$0")" && pwd)
W=${TFSQL_WORK:-$H/../work}
PY=${PY:-python3}
export CUDA_VISIBLE_DEVICES=$GPU VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
cd "$H"
mkdir -p "$W/logs"
LOG=$W/logs/${RUN}.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "START run=$RUN set=$SET prompt=$PROMPT seeds=$SEEDS n=$N gpu=$GPU model=$MODEL quant=$QUANT extra=$EXTRA"
$PY gen.py --phase gen --run $RUN --eval-set $SET --prompt $PROMPT --seeds $SEEDS --n $N \
  --model $MODEL --quant $QUANT $EXTRA >> "$LOG" 2>&1 || { log "GEN FAILED"; exit 1; }
for s in ${SEEDS//,/ }; do
  $PY evaluate.py --run ${RUN}_s$s --eval-set $SET --stage a --prompt $PROMPT --tokenizer $TOK >> "$LOG" 2>&1 \
    || { log "EVAL A FAILED s$s"; exit 1; }
done
$PY gen.py --phase sc --run $RUN --eval-set $SET --prompt $PROMPT --seeds $SEEDS --n 1 \
  --model $MODEL --quant $QUANT $EXTRA >> "$LOG" 2>&1 || { log "SC FAILED"; exit 1; }
for s in ${SEEDS//,/ }; do
  $PY evaluate.py --run ${RUN}_s$s --eval-set $SET --stage b --prompt $PROMPT --tokenizer $TOK >> "$LOG" 2>&1 \
    || { log "EVAL B FAILED s$s"; exit 1; }
done
GOLDS=""
[[ "$SET" == c142 ]] && GOLDS="orig"
[[ "$SET" == aw498 ]] && GOLDS="orig mini"
for g in $GOLDS; do
  for s in ${SEEDS//,/ }; do
    $PY evaluate.py --run ${RUN}_s$s --eval-set $SET --stage a --prompt $PROMPT --tokenizer $TOK --gold $g >> "$LOG" 2>&1 \
      && $PY evaluate.py --run ${RUN}_s$s --eval-set $SET --stage b --prompt $PROMPT --tokenizer $TOK --gold $g >> "$LOG" 2>&1 \
      || log "EVAL $g FAILED s$s"
  done
done
log "JOB DONE"
touch "$W/logs/${RUN}.DONE"
