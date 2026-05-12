import numpy as np
import torch
import cv2


def norm_img(np_img):
    if len(np_img.shape) == 2:
        np_img = np_img[:, :, np.newaxis]
    np_img = np.transpose(np_img, (2, 0, 1))
    np_img = np_img.astype("float32") / 255
    return np_img


def infer(model, image, mask):
    image = norm_img(image)
    mask = norm_img(mask)
    mask = (mask > 0) * 1
    image = torch.from_numpy(image).unsqueeze(0).to('cuda')
    mask = torch.from_numpy(mask).unsqueeze(0).to('cuda')
    inpainted_image = model(image, mask)
    output = inpainted_image[0].permute(1, 2, 0).detach().cpu().numpy()
    output = np.clip(output * 255, 0, 255).astype("uint8")
    return output


def _crop_box(image, mask, box, min_size, crop_margin):
    """

    Args:
        image: [H, W, C] RGB
        mask: [H, W, 1]
        box: [left,top,right,bottom]

    Returns:
        BGR IMAGE, (l, r, r, b)
    """
    box_h = box[3] - box[1]
    box_w = box[2] - box[0]
    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    img_h, img_w = image.shape[:2]

    w = max(box_w + crop_margin * 2, min_size)
    h = max(box_h + crop_margin * 2, min_size)

    # square
    w = max(w, h)
    h = max(w, h)

    _l = cx - w // 2
    _r = cx + w // 2
    _t = cy - h // 2
    _b = cy + h // 2

    l = max(_l, 0)
    r = min(_r, img_w)
    t = max(_t, 0)
    b = min(_b, img_h)

    # try to get more context when crop around image edge
    if _l < 0:
        r += abs(_l)
    if _r > img_w:
        l -= _r - img_w
    if _t < 0:
        b += abs(_t)
    if _b > img_h:
        t -= _b - img_h

    l = max(l, 0)
    r = min(r, img_w)
    t = max(t, 0)
    b = min(b, img_h)

    crop_img = image[t:b, l:r, :]
    crop_mask = mask[t:b, l:r]

    print(f"box size: ({box_h},{box_w}) crop size: {crop_img.shape} min_size: {min_size}")

    return crop_img, crop_mask, [l, t, r, b]


def ceil_modulo(x, mod):
    if x % mod == 0:
        return x
    return (x // mod + 1) * mod


def pad_img_to_modulo(
        img: np.ndarray, mod: int, square: bool = False, min_size=None
):
    """

    Args:
        img: [H, W, C]
        mod:
        square: 是否为正方形
        min_size:

    Returns:

    """
    if len(img.shape) == 2:
        img = img[:, :, np.newaxis]
    height, width = img.shape[:2]
    out_height = ceil_modulo(height, mod)
    out_width = ceil_modulo(width, mod)

    if min_size is not None:
        assert min_size % mod == 0
        out_width = max(min_size, out_width)
        out_height = max(min_size, out_height)

    if square:
        max_size = max(out_height, out_width)
        out_height = max_size
        out_width = max_size

    return np.pad(
        img,
        ((0, out_height - height), (0, out_width - width), (0, 0)),
        mode="edge",
    )


def resize_max_size(
        np_img, size_limit: int, interpolation=cv2.INTER_CUBIC
) -> np.ndarray:
    # Resize image's longer size to size_limit if longer size larger than size_limit
    h, w = np_img.shape[:2]
    ratio = 1.0
    if max(h, w) > size_limit:
        ratio = size_limit / max(h, w)
        new_w = int(w * ratio + 0.5)
        new_h = int(h * ratio + 0.5)
        return cv2.resize(np_img, dsize=(new_w, new_h), interpolation=interpolation), ratio
    else:
        return np_img, ratio


def _pad_forward(model, image, mask, resize_limit):
    origin_height, origin_width = image.shape[:2]

    downsize_image = image.copy()
    downsize_mask = mask.copy()

    if max(origin_height, origin_width) > resize_limit:
        downsize_image, _ = resize_max_size(image, size_limit=resize_limit)
        downsize_mask, _ = resize_max_size(mask, size_limit=resize_limit)

    downsize_height, downsize_width = downsize_image.shape[:2]

    pad_image = pad_img_to_modulo(downsize_image, mod=8, square=True, min_size=resize_limit)
    pad_mask = pad_img_to_modulo(downsize_mask, mod=8, square=True, min_size=resize_limit)

    inpaint_result = infer(model, pad_image, pad_mask)
    inpaint_result = inpaint_result[0:downsize_height, 0:downsize_width, :]

    # only paste masked area result
    inpaint_result = cv2.resize(inpaint_result, (origin_width, origin_height), interpolation=cv2.INTER_CUBIC)
    original_pixel_indices = mask < 127
    inpaint_result[original_pixel_indices] = image[original_pixel_indices]

    return inpaint_result


def run_model(model, image, mask, box, min_size, crop_margin):
    crop_img, crop_mask, crop_box = _crop_box(image, mask, box, min_size, crop_margin)
    result = _pad_forward(model, crop_img, crop_mask, min_size)

    inpaint_result = image.copy()
    x1, y1, x2, y2 = crop_box
    inpaint_result[y1:y2, x1:x2, :] = result

    return inpaint_result


class lama:
    def __init__(self, checkpoint: str):
        self.model = torch.jit.load(checkpoint, map_location="cpu")
        self.model = self.model.to('cuda')
        self.model.eval()

    def process(self, image, mask_image):
        _, mask_image = cv2.threshold(mask_image, 0, 255, 0)
        kernel = np.ones((11, 11), dtype=np.uint8)
        mask_image = cv2.dilate(mask_image, kernel, iterations=3)
        _, mask_image = cv2.threshold(mask_image, 0, 255, 0)
        contours, _ = cv2.findContours(mask_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        concatenated_contours = np.concatenate(contours)
        x, y, w, h = cv2.boundingRect(concatenated_contours)
        box = [x, y, x + w, y + h]
        out_img = run_model(self.model, image, mask_image, box, 512, 128)
        return out_img


def apply_mask_and_replace_background(original_video_path, mask_video_path, background_image_path, output_video_path):
    # 读取视频源文件
    cap_original = cv2.VideoCapture(original_video_path)
    cap_mask = cv2.VideoCapture(mask_video_path)

    # 获取原视频的宽高和帧率
    frame_width = int(cap_original.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap_original.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap_original.get(cv2.CAP_PROP_FPS)

    # 读取背景图像，并调整为与视频相同的分辨率
    background_image = cv2.imread(background_image_path)
    background_image = cv2.resize(background_image, (frame_width, frame_height))

    # 定义视频编码器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    while True:
        ret_original, frame_original = cap_original.read()
        ret_mask, frame_mask = cap_mask.read()

        # 如果任一视频流结束，退出循环
        if not ret_original or not ret_mask:
            break

        # 将mask图像转换为二值图像
        ret, frame_mask = cv2.threshold(frame_mask, 127, 255, cv2.THRESH_BINARY)

        # 创建遮罩层，并使用mask覆盖原视频中的人物部分
        masked_frame = cv2.bitwise_and(frame_original, frame_mask)

        # 使用逆向遮罩与背景合成，保证背景中的非人物部分覆盖
        inverse_mask = cv2.bitwise_not(frame_mask)
        background_part = cv2.bitwise_and(background_image, inverse_mask)

        # 将人物和背景合并在一起
        combined_frame = cv2.add(masked_frame, background_part)

        # 写入合成帧到输出视频
        out.write(combined_frame)

    # 释放资源
    cap_original.release()
    cap_mask.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    test = lama("pretrained_weights/big-lama.pt")
    image = cv2.imread("output/demo-640x960-7/20240223T144005_image/src.png")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread("output/demo-640x960-7/20240223T144005_image/0000.png", cv2.IMREAD_GRAYSCALE)
    out = test.process(image, mask)
    out_lama = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.imwrite("output/demo-640x960-7/20240223T144005_image/dst.png", out_lama)
    #
    # apply_mask_and_replace_background("output/demo-640x960-2/20240203T1808.mp4",
    #                                   "output/demo-640x960-2/20240203T1808_alpha.mp4",
    #                                   "output/demo-640x960-2/20240203T1808_image/dst.png",
    #                                   "output/demo-640x960-2/20240203T1808_replace.mp4")
