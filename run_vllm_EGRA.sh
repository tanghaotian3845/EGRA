#!/bin/bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn

embed_model_path=/root/paddlejob/workspace/tanghaotian/lab/exp/rde/RSTPReid/20260907_120537_RDE_TAL+sr0.3_tau0.015_margin0.1_n0.0+aug
model_dir=/root/paddlejob/workspace/tanghaotian/lab/model/qwen2vl_7b_eal
root_dir=/root/paddlejob/workspace/tanghaotian/lab/data

xi=0.50 # target-CUHK-PEDES/RSTPReid/UFine6926: 0.5, target-ICFG-PEDES: 0.55
lambda=0.80
iaq_scheme=A        # A: IAQ (EGRA)   off: ICL's first-positive anchor
iaq_m=3             # shortlist size M of P_q
source=RSTPReid     # CUHK-PEDES ICFG-PEDES RSTPReid UFine6926
target=RSTPReid     # CUHK-PEDES ICFG-PEDES RSTPReid UFine6926
CUDA_VISIBLE_DEVICES=0,1 python vllm_infer_EGRA.py \
        --xi ${xi} \
        --embed_model_path ${embed_model_path} \
        --source ${source} \
        --target ${target} \
        --model_dir ${model_dir} \
        --lambda ${lambda} \
        --base_model RDE \
        --root_dir ${root_dir} \
        --iaq_scheme ${iaq_scheme} \
        --iaq_m ${iaq_m} \
        --tag test

# python: /root/paddlejob/workspace/tanghaotian/lab/.venv-egra (vllm 0.11.0, transformers 4.57.1)
