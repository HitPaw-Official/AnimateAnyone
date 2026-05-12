from tqdm import tqdm
from src.dwpose import DWposeDetector
import os
from pathlib import Path

from src.utils.util import get_fps, read_frames, save_videos_from_pil
import numpy as np


def save_audio_from_video(video_file, audio_file):
    import subprocess

    # 设置视频文件路径和音频输出文件路径
    # video_file = "input.mp4"
    # audio_file = "output.mp3"

    # 构造FFmpeg命令
    command = ["ffmpeg", "-i", video_file, "-q:a", "0", "-map", "a", audio_file, "-y"]

    # 通过subprocess调用FFmpeg命令
    subprocess.run(command)
    
def compress_fps_to_15(video_file, low_fps_video):
    import subprocess
    
    # set the path of original video and compressed video
    # video_file = "input.mp4"
    # low_fps_video = "output.mp3"
    
    # construct the FFmpeg command
    command = ["ffmpeg", "-i", video_file, "-r", "15", low_fps_video]
    
    #apply FFmpeg command via subprocess
    subprocess.run(command)


if __name__ == "__main__":

    test_data_path = "test-video-0326"
    output_data_path = test_data_path + "_kps"
    if not os.path.exists(output_data_path):
        os.makedirs(output_data_path)

    video_path_list = os.listdir(test_data_path)

    # 15fps
    out_video_path = test_data_path + "_15fps"
    if not os.path.exists(out_video_path):
        os.mkdir(out_video_path)

    # audio
    output_audio_path = test_data_path + "_audio"
    if not os.path.exists(output_audio_path):
        os.makedirs(output_audio_path)

    for video_path in video_path_list:
        print("video_path:", video_path)
        video_path = os.path.join(test_data_path, video_path)
        dir_path, video_name = (
            os.path.dirname(video_path),
            os.path.splitext(os.path.basename(video_path))[0])
        out_path = os.path.join(output_data_path, video_name + "_kps.mp4")
        
        out_path_15fps = os.path.join(out_video_path, video_name + "_15fps.mp4")
        print(out_path_15fps)
        compress_fps_to_15(video_path, out_path_15fps)

        detector = DWposeDetector()
        detector = detector.to(f"cuda")

        fps = get_fps(out_path_15fps)
        frames = read_frames(out_path_15fps)
        kps_results = []
        for i, frame_pil in tqdm(enumerate(frames)):
            result, score = detector(frame_pil)
            score = np.mean(score, axis=-1)

            kps_results.append(result)

        print(out_path)
        save_videos_from_pil(kps_results, out_path, fps=fps)

        out_path_audio = os.path.join(output_audio_path, video_name + ".mp3")
        print(out_path_audio)
        save_audio_from_video(video_path, out_path_audio)
