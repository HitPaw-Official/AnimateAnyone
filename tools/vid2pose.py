import cv2
from PIL import Image
from tqdm import tqdm

from src.dwpose import DWposeDetector, draw_pose
import os
from pathlib import Path

from src.utils.util import get_fps, read_frames, save_videos_from_pil
import numpy as np


def smoothing_pose(data_arr):
    from scipy import signal
    window_length, polyorder = 7, 2
    data_x_arr = data_arr[..., 0]
    data_y_arr = data_arr[..., 1]
    data_len = data_x_arr.shape[-1]
    for i in range(data_len):
        # plot
        # frames = data_x_arr.shape[0]
        # t = np.linspace(0, frames-1, frames, dtype=np.uint8)
        # import matplotlib.pyplot as plt
        # plt.plot(t, data_x_arr[..., i], label="ori", color='g')
        data_x_arr[..., i] = signal.savgol_filter(data_x_arr[..., i], window_length, polyorder)
        # plt.plot(t, data_x_arr[..., i], label="res", color='b')
        # plt.legend()
        # plt.show()
        # plt.savefig("./savgol.png")
        data_y_arr[..., i] = signal.savgol_filter(data_y_arr[..., i], window_length, polyorder)


def run_by_refImg_demo(video_path, ref_img, out_path):
    detector = DWposeDetector()
    detector = detector.to(f"cuda")
    frames = read_frames(video_path)
    kps_results = []
    bodies_list = []
    # hands_left_list = []
    # hands_right_list = []
    faces_list = []
    pose_list = []
    for i, frame_pil in tqdm(enumerate(frames)):
        result, pose = detector.run_by_refImg(frame_pil, ref_img)
        bodies = pose['bodies']['candidate']
        # hands_left = pose['hands'][0]
        # hands_right = pose['hands'][1]
        faces = pose['faces']
        kps_results.append(result)
        pose_list.append(pose)
        bodies_list.append(bodies[np.newaxis, :])
        # hands_left_list.append(hands_left[np.newaxis, :])
        # hands_right_list.append(hands_right[np.newaxis, :])
        faces_list.append(faces)
    # save_videos_from_pil(kps_results, out_path, fps=15)
    #
    bodys_arr = np.vstack(bodies_list)
    # hands_left_arr = np.vstack(hands_left_list)
    # hands_right_arr = np.vstack(hands_right_list)
    faces_arr = np.vstack(faces_list)
    smoothing_pose(bodys_arr)
    # smoothing_pose(hands_left_arr)
    # smoothing_pose(hands_right_arr)
    smoothing_pose(faces_arr)

    W, H = kps_results[0].size
    results = []
    for i in range(len(bodies_list)):
        pose = pose_list[i]
        pose['bodies']['candidate'] = bodys_arr[i]
        # pose['hands'][0] = hands_left_arr[i]
        # pose['hands'][1] = hands_right_arr[i]
        pose['faces'][0] = faces_arr[i]
        detected_map = draw_pose(pose, H, W)
        results.append(Image.fromarray(detected_map))
    save_videos_from_pil(results, out_path, fps=15)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, default="test-video-0326/old_tongyi_video_10.mp4")
    args = parser.parse_args()

    if not os.path.exists(args.video_path):
        raise ValueError(f"Path: {args.video_path} not exists")

    dir_path, video_name = (
        os.path.dirname(args.video_path),
        os.path.splitext(os.path.basename(args.video_path))[0],
    )
    # out_path = os.path.join(dir_path, video_name + "_kps.mp4")

    out_path = os.path.join("./" + video_name + "_kps.mp4")

    detector = DWposeDetector()
    detector = detector.to(f"cuda")

    ref_img = Image.open("test-img-0326/e原图.png")
    # result, score = detector(ref_img, output_type="cv")

    fps = get_fps(args.video_path)
    frames = read_frames(args.video_path)
    kps_results = []
    for i, frame_pil in tqdm(enumerate(frames)):
        # result, score = detector.run_by_refImg(frame_pil, ref_img)
        result, score = detector(frame_pil)
        score = np.mean(score, axis=-1)
        kps_results.append(result)
    print(out_path)
    save_videos_from_pil(kps_results, out_path, fps=15)
