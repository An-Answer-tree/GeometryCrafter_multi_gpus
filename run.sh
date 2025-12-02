#!/bin/bash

cd /Path/to/GeometryCrafter_multi_gpus

export CUDA_VISIBLE_DEVICES=0                           # Your visible gpu id
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 
export TF_ENABLE_ONEDNN_OPTS=0

echo $http_proxy
echo $https_proxy
echo $HF_HOME
echo $CUDA_VISIBLE_DEVICES

nvidia-smi

# Set --nproc_per_node="Number_of_GPUs" you want to use.
torchrun --nproc_per_node=0 run.py \
  --videos_path /Your/video/path/with/all_the_videos.mp4 \
  --save_folder /Where/to/save/results \
  --done_path /Where/to/save/results \
  --low_memory_usage True
