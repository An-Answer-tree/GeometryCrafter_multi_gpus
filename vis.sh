#! /usr/bin/ bash
set -e

source /home/liutong/.bashrc
conda activate geometrycrafter

cd /home/liutong/Projects/Workspace/GeometryCrafter


# Visualization
python visualize/vis_point_maps.py \
  --video_path /opt/liutong/bridge_videos_all/episode_000001.mp4 \
  --data_path /opt/liutong/bridge_geometry/episode_000001.npz