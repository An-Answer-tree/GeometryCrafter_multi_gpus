from pathlib import Path
import torch
from tqdm import tqdm
from decord import VideoReader, cpu
from diffusers.training_utils import set_seed
from fire import Fire
import os
import numpy as np
import torch.nn.functional as F

from third_party import MoGe
from geometrycrafter import (
    GeometryCrafterDiffPipeline,
    GeometryCrafterDetermPipeline,
    PMapAutoencoderKLTemporalDecoder,
    UNetSpatioTemporalConditionModelVid2vid
)

# --------------------- Tong Liu ADD ---------------------
def get_runtime_env():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_num_threads(1)

    return local_rank, world_size, device
# --------------------- Tong Liu ADD ---------------------


def main(
    videos_path: str,
    save_folder: str = "workspace/output/",
    cache_dir: str = "workspace/cache", 
    done_path: str = "workspace/output", 
    height: int = None,
    width: int = None,
    downsample_ratio: float = 1.0,
    num_inference_steps: int = 5,
    guidance_scale: float = 1.0,
    window_size: int = 110,
    decode_chunk_size: int = 8,
    overlap: int = 25,
    process_length: int = -1,
    process_stride: int = 1,
    seed: int = 42,
    model_type: str = 'diff', # 'determ'
    force_projection: bool = True,
    force_fixed_focal: bool = True,
    use_extract_interp: bool = False,
    track_time: bool = False,
    low_memory_usage: bool = False
):
    assert model_type in ['diff', 'determ']

    local_rank, world_size, device = get_runtime_env()

    set_seed(seed + local_rank)

    unet = UNetSpatioTemporalConditionModelVid2vid.from_pretrained(
        'TencentARC/GeometryCrafter',
        subfolder='unet_diff' if model_type == 'diff' else 'unet_determ',
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        # cache_dir=cache_dir
    ).requires_grad_(False).to(device, dtype=torch.float16)
    point_map_vae = PMapAutoencoderKLTemporalDecoder.from_pretrained(
        'TencentARC/GeometryCrafter',
        subfolder='point_map_vae',
        low_cpu_mem_usage=True,
        torch_dtype=torch.float32,
        # cache_dir=cache_dir
    ).requires_grad_(False).to(device, dtype=torch.float32)
    prior_model = MoGe(
        # cache_dir=cache_dir,
    ).requires_grad_(False).to(device, dtype=torch.float32)
    if model_type == 'diff':
        pipe = GeometryCrafterDiffPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            unet=unet,
            torch_dtype=torch.float16,
            variant="fp16",
            # cache_dir=cache_dir
        ).to(device)
    else:
        pipe = GeometryCrafterDetermPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",
            unet=unet,
            torch_dtype=torch.float16,
            variant="fp16",
            # cache_dir=cache_dir
        ).to(device)

    
    # try:
    #     pipe.enable_xformers_memory_efficient_attention()
    # except Exception as e:
    #     print(e)
    #     print("Xformers is not enabled")
    # bugs at https://github.com/continue-revolution/sd-webui-animatediff/issues/101
    # pipe.enable_xformers_memory_efficient_attention()
    pipe.enable_attention_slicing()
    
    # ##################### Read Videos [ADD by Tong Liu, Begin] ##################### 
    done_name = [p.stem for p in Path(done_path).iterdir() if p.is_file()]

    # Default Config
    default_height = height
    default_width = width

    default_process_length = process_length
    default_window_size = window_size
    default_overlap = overlap

    all_video_path = []
    videos_path = os.path.abspath(videos_path)
    for name in sorted(os.listdir(videos_path)):
        path = os.path.join(videos_path, name)
        if os.path.isfile(path) and name.lower().endswith('.mp4'):
            all_video_path.append(path)
    
    for id in tqdm(range(local_rank, len(all_video_path), world_size)):
        # Recover default seeting
        height = default_height
        width = default_width
        process_length = default_process_length
        window_size = default_window_size
        overlap = default_overlap

        video_path = all_video_path[id]
        # Drop done
        if Path(video_path).stem in done_name:
            print(f"Dropping {video_path}")
            continue
        # ##################### Read Videos [ADD by Tong Liu, End] ##################### 
    
        video_base_name = os.path.basename(video_path).split('.')[0]
        vid = VideoReader(video_path, ctx=cpu(0))
        original_height, original_width = vid.get_batch([0]).shape[1:3]

        # ##################### solve resolution [MOD by Tong Liu, Begin] ##################### 
        if height is None or width is None:
            if height is None:
                if original_height < 64:
                    height = 64
                else:
                    height = original_height - (original_height % 64)
                    if height == 0:
                        height = 64

            if width is None:
                if original_width < 64:
                    width = 64
                else:
                    width = original_width - (original_width % 64)
                    if width == 0:
                        width = 64
        # ##################### solve resolution [MOD by Tong Liu, End] ##################### 

        assert height % 64 == 0
        assert width % 64 == 0

        frames_idx = list(range(0, len(vid), process_stride))
        frames = vid.get_batch(frames_idx).asnumpy().astype(np.float32) / 255.0
        if process_length > 0:
            process_length = min(process_length, len(frames))
            frames = frames[:process_length]
        else:
            process_length = len(frames)
        window_size = min(window_size, process_length)
        if window_size == process_length: 
            overlap = 0
        frames_tensor = torch.tensor(frames.astype("float32"), device=device).float().permute(0, 3, 1, 2)
        # t,3,h,w

        if downsample_ratio > 1.0:
            original_height, original_width = frames_tensor.shape[-2], frames_tensor.shape[-1]
            frames_tensor = F.interpolate(frames_tensor, (round(frames_tensor.shape[-2]/downsample_ratio), round(frames_tensor.shape[-1]/downsample_ratio)), mode='bicubic', antialias=True).clamp(0, 1)

        save_path = Path(save_folder)
        save_path.mkdir(parents=True, exist_ok=True)

        with torch.inference_mode():
            rec_point_map, rec_valid_mask = pipe(
                frames_tensor,
                point_map_vae,
                prior_model,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                window_size=window_size,
                decode_chunk_size=decode_chunk_size,
                overlap=overlap,
                force_projection=force_projection,
                force_fixed_focal=force_fixed_focal,
                use_extract_interp=use_extract_interp,
                track_time=track_time,
                low_memory_usage=low_memory_usage
            )

            if downsample_ratio > 1.0:
                rec_point_map = F.interpolate(rec_point_map.permute(0,3,1,2), (original_height, original_width), mode='bilinear').permute(0, 2, 3, 1)
                rec_valid_mask = F.interpolate(rec_valid_mask.float().unsqueeze(1), (original_height, original_width), mode='bilinear').squeeze(1) > 0.5

            print(video_base_name, ":\nframes_in:", frames_tensor.shape[0],"frames_out:", rec_point_map.shape[0])

            np.savez(
                str(save_path / f"{video_base_name}.npz"), 
                point_map=rec_point_map.detach().cpu().numpy().astype(np.float16), 
                mask=rec_valid_mask.detach().cpu().numpy().astype(np.bool_))
            
        del frames, frames_tensor, rec_point_map, rec_valid_mask, vid
        torch.cuda.empty_cache()

if __name__ == "__main__":
    Fire(main)
