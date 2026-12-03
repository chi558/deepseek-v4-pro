#!/bin/bash
# One launcher for all remaining jobs on GPUs 2,3, then the rotated-stream BF16 cost.
cd "$(dirname "$0")"; PY=/mnt/data/chi/envs/moe-sensitivity-20261019/bin/python
$PY queue2.py --jobs jobs_multi4.tsv --gpus 2,3 --margin-gib 2 > logs/queue2_multi4.log 2>&1
until ! pgrep -f "stacking_20261203/full_model2.py" >/dev/null; do sleep 15; done
$PY queue2.py --jobs jobs_multi4.tsv --gpus 2,3 --margin-gib 2 > logs/queue2_multi4b.log 2>&1   # anything an earlier launcher left unfinished
for m in glm deepseek hy qwen kimi; do CUDA_VISIBLE_DEVICES=2 $PY rot_stream_cost.py --model $m > logs/rot_stream_cost_$m.log 2>&1; done
echo chain4 done >> logs/queue2_multi4.log
