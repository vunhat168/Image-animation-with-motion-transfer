import streamlit as st
import os
import tempfile
import imageio
from PIL import Image
from Motion_model import load_checkpoints, make_animation
from skimage import img_as_ubyte
from skimage.transform import resize
import numpy as np
import torch

st.title("🧠 Motion Transfer từ Ảnh + Video bằng TPSMM")

# Config
device = torch.device("cpu")  # Hoặc 'cuda' nếu có GPU
predict_mode = 'relative'
find_best_frame = True
config_path = 'config/vox-256.yaml'
checkpoint_path = 'checkpoints/vox.pth.tar'
pixel = 256

#load model
inpainting, kp_detector, dense_motion_network, avd_network = load_checkpoints(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device=device,
        )

# Upload ảnh
st.subheader("1. Tải ảnh khuôn mặt (source image)")
source_file = st.file_uploader("Ảnh (png, jpg, jpeg)", type=["png", "jpg", "jpeg"], key="source")

# Upload video
st.subheader("2. Tải video điều khiển (driving video)")
video_file = st.file_uploader("Video (mp4)", type=["mp4"], key="driving")

# Khi có đủ input
if source_file is not None and video_file is not None:
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = os.path.join(tmpdir, "source.png")
        video_path = os.path.join(tmpdir, "driving.mp4")
        output_path = os.path.join(tmpdir, "generated.mp4")

        # Lưu file tạm
        with open(source_path, "wb") as f:
            f.write(source_file.read())
        with open(video_path, "wb") as f:
            f.write(video_file.read())

        # Đọc ảnh & video
        source_image = imageio.imread(source_path)
        reader = imageio.get_reader(video_path)
        fps = reader.get_meta_data()['fps']
        source_image = resize(source_image, (pixel, pixel))[..., :3]

        driving_video = []
        for frame in reader:
            driving_video.append(resize(frame, (pixel, pixel))[..., :3])
        reader.close()

        # Tìm best frame nếu cần
        def find_best(source, driving):
            import face_alignment
            from scipy.spatial import ConvexHull
            from tqdm import tqdm

            def normalize_kp(kp):
                kp = kp - kp.mean(axis=0, keepdims=True)
                area = ConvexHull(kp[:, :2]).volume
                area = np.sqrt(area)
                kp[:, :2] = kp[:, :2] / area
                return kp

            fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=True, device="cpu")
            kp_source = fa.get_landmarks(255 * source)[0]
            kp_source = normalize_kp(kp_source)
            norm = float('inf')
            best = 0
            for i, frame in tqdm(enumerate(driving), total=len(driving)):
                try:
                    kp_driving = fa.get_landmarks(255 * frame)[0]
                    kp_driving = normalize_kp(kp_driving)
                    new_norm = (np.abs(kp_source - kp_driving) ** 2).sum()
                    if new_norm < norm:
                        norm = new_norm
                        best = i
                except:
                    continue
            return best

        # Animate
        st.text("🎬 Đang tạo video đầu ra...")
        if predict_mode == 'relative' and find_best_frame:
            best_frame = find_best(source_image, driving_video)
            driving_forward = driving_video[best_frame:]
            driving_backward = driving_video[:best_frame + 1][::-1]

            pred_forward = make_animation(source_image, driving_forward, inpainting, kp_detector, dense_motion_network, avd_network, device=device, mode=predict_mode)
            pred_backward = make_animation(source_image, driving_backward, inpainting, kp_detector, dense_motion_network, avd_network, device=device, mode=predict_mode)
            predictions = pred_backward[::-1] + pred_forward[1:]
        else:
            predictions = make_animation(source_image, driving_video, inpainting, kp_detector, dense_motion_network, avd_network, device=device, mode=predict_mode)

        imageio.mimsave(output_path, [img_as_ubyte(frame) for frame in predictions], fps=fps)

        # Hiển thị kết quả
        st.subheader("📺 Video kết quả")
        st.video(output_path)
