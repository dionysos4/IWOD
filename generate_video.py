from iwod.dataset import kitti_multiview_detection_video as kvd
from iwod.utils.helper import load_config
from iwod.utils.transforms import Normalize, PadImages, ToTensor, CropImages
from iwod.model.predict_kitti import Predictor
import torchvision
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt


config_path = "/home/dennis/git_repos/IWOD/config/train_cam2_cam3.yaml"
cfg = load_config(config_path)

### LOAD TRANSFORMS
transform = torchvision.transforms.Compose([
    Normalize(mean_ref=cfg["mean_ref"],
                std_ref=cfg["std_ref"],
                means=cfg["mean_target"],
                stds=cfg["std_target"]),
    PadImages((cfg["pad_image_h"], cfg["pad_image_w"])),
    CropImages((cfg["crop_image_h"], cfg["crop_image_w"])),
    ToTensor()
])

### LOAD DATASET
cameras = {"cam2": True, "cam0": False, "cam3": True, "cam1": False}

randn_file = "/home/dennis/git_repos/IWOD/kitti_tools/mapping/train_rand.txt"
mapping_file = "/home/dennis/git_repos/IWOD/kitti_tools/mapping/train_mapping.txt"
val_test_file = "/home/dennis/git_repos/IWOD/config/kitti_config/val_test.txt"
dataset_dir = "/mnt/deepdoubt/dennis_data/mulitview_kitti"
dataset = kvd.KittiMultiviewDatasetVideo(dataset_dir, randn_file, mapping_file, val_test_file, transform, cfg, None, cameras)

checkpoint_path = "/mnt/deepdoubt/dennis_data/logging/kitti_stereo/1012/kitti-stereo-epoch=116-train_loss=0.00.ckpt"
pred =Predictor(config_path, checkpoint_path, dataset, gpu_id=0)

idx = 0
video_path = "combined_view.mp4"
video_writer = None

for idx in range(300):
    prediction = pred.predict(idx, score_threshold=0.6, nms_threshold=0.0001, apply_nms=True)

    data = dataset[idx]
    annotations = data[2].numpy()
    depth_map = data[1][0].numpy()
    K_l = np.linalg.inv(data[0][4].numpy())

    Z = depth_map[depth_map != 0]
    # use depth and K_l to compute 3D points for Z values with non-zero depth
    u, v = np.where(depth_map != 0)
    pc = np.zeros((len(Z), 3))
    pc[:, 0] = (v - K_l[0, 2]) * Z / K_l[0, 0]
    pc[:, 1] = (u - K_l[1, 2]) * Z / K_l[1, 1]
    pc[:, 2] = Z

    pc = dataset.get_pc()

    x, z, score, regressions, rot = prediction

    img_l = data[0][0].numpy().transpose(1, 2, 0)
    img_l = (img_l * cfg["std_ref"] + cfg["mean_ref"]).clip(0, 1)
    img_r = data[0][1][0].numpy().transpose(1, 2, 0)
    img_r = (img_r * cfg["std_target"] + cfg["mean_target"]).clip(0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    axes[0].imshow(img_l)
    axes[0].set_title("Left Image")
    axes[0].axis("off")

    axes[1].imshow(img_r)
    axes[1].set_title("Right Image")
    axes[1].axis("off")

    axes[2].scatter(pc[:, 0], pc[:, 2], c="b", s=1)

    # plot annotations in bev view
    for ann in annotations:
        if ann.sum() == 0:
            break
        cat, x_a, y_a, z_a, w, h, l, rot_a = ann
        c1 = np.array([-w / 2, l / 2])
        c2 = np.array([w / 2, l / 2])
        c3 = np.array([w / 2, -l / 2])
        c4 = np.array([-w / 2, -l / 2])
        corners = np.array([c1, c2, c3, c4])
        R = np.array([[np.cos(rot_a), np.sin(rot_a)],
                    [-np.sin(rot_a), np.cos(rot_a)]])
        corners = corners @ R.T
        corners[:, 0] += x_a
        corners[:, 1] += z_a
        axes[2].plot(corners[[0, 1, 2, 3, 0], 0], corners[[0, 1, 2, 3, 0], 1], c='g')

    for i in range(len(score)):
        X = x[i].item()
        Z = z[i].item()
        X = X + regressions[i][0].item()
        Z = Z + regressions[i][1].item()
        w = regressions[i][2].item()
        l = regressions[i][3].item()
        r = rot[i].item()
        c1 = np.array([-w / 2, l / 2])
        c2 = np.array([w / 2, l / 2])
        c3 = np.array([w / 2, -l / 2])
        c4 = np.array([-w / 2, -l / 2])
        corners = np.array([c1, c2, c3, c4])
        R = np.array([[np.cos(r), np.sin(r)],
                    [-np.sin(r), np.cos(r)]])
        corners = corners @ R.T
        corners[:, 0] += X
        corners[:, 1] += Z
        axes[2].plot(corners[[0, 1, 2, 3, 0], 0], corners[[0, 1, 2, 3, 0], 1], c='r')

    axes[2].set_title("BEV View")
    axes[2].set_ylim(0, 41)
    axes[2].set_xlim(-30, 30)
    axes[2].set_aspect("equal", adjustable="box")

    fig.tight_layout()

    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if video_writer is None:
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_path, fourcc, 5.0, (width, height))

    video_writer.write(frame)
    plt.close(fig)

if video_writer is not None:
    video_writer.release()