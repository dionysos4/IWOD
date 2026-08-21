from iwod.dataset import kitti_multiview_detection_video as kvd
from iwod.utils.helper import load_config
from iwod.utils.transforms import Normalize, PadImages, ToTensor, CropImages, AddThermalNoise, ImageFreeze, ZeroImage
from iwod.model.predict_kitti import Predictor
import torchvision
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt


config_path = "/home/dennis/git_repos/IWOD/config/train_cam2_cam0_cam3_cam1.yaml"
cfg = load_config(config_path)

### LOAD TRANSFORMS
transform = torchvision.transforms.Compose([
    torchvision.transforms.RandomApply([
    torchvision.transforms.RandomChoice([
        AddThermalNoise(cfg),
        ImageFreeze(cfg, train="test"),
        ZeroImage()
    ])
    ], p=1.),
    Normalize(mean_ref=cfg["mean_ref"],
                std_ref=cfg["std_ref"],
                means=cfg["mean_target"],
                stds=cfg["std_target"]),
    PadImages((cfg["pad_image_h"], cfg["pad_image_w"])),
    CropImages((cfg["crop_image_h"], cfg["crop_image_w"])),
    ToTensor()
])

### LOAD DATASET
cameras = {"cam2": True, "cam0": True, "cam3": True, "cam1": True}

randn_file = "/home/dennis/git_repos/IWOD/kitti_tools/mapping/train_rand.txt"
mapping_file = "/home/dennis/git_repos/IWOD/kitti_tools/mapping/train_mapping.txt"
val_test_file = "/home/dennis/git_repos/IWOD/config/kitti_config/val_test.txt"
dataset_dir = "/mnt/deepdoubt/dennis_data/mulitview_kitti"
dataset = kvd.KittiMultiviewDatasetVideo(dataset_dir, randn_file, mapping_file, val_test_file, transform, cfg, "2011_09_26_drive_0039_sync", cameras)

checkpoint_path = "/mnt/deepdoubt/dennis_data/logging/kitti_stereo/2007/kitti-stereo-epoch=167-train_loss=0.00.ckpt"
pred =Predictor(config_path, checkpoint_path, dataset, gpu_id=0)

idx = 0
video_path = "combined_view1.mp4"
video_writer = None

# colors
orange = (255/255, 140/255, 0/255)
green = (57/255, 255/255, 20/255)
red = (254/255, 0/255, 0/255)

for idx in range(len(dataset)):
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
    img_r = (img_r * cfg["std_target"][0] + cfg["mean_target"][0]).clip(0, 1)
    img3 = data[0][1][1].numpy().transpose(1, 2, 0)
    img_cam3 = (img3 * cfg["std_target"][1] + cfg["mean_target"][1]).clip(0, 1)
    img_cam1 = data[0][1][2].numpy().transpose(1, 2, 0)
    img_cam1 = (img_cam1 * cfg["std_target"][2] + cfg["mean_target"][2]).clip(0, 1)

    fig = plt.figure(figsize=(16, 8), facecolor="white", dpi=250)
    gs = fig.add_gridspec(4, 3, width_ratios=[3, 3, 5.5], height_ratios=[1.0, 1.0, 1.0, 1.0])

    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[1, 0])
    ax_cam3 = fig.add_subplot(gs[2, 0])
    ax_cam1 = fig.add_subplot(gs[3, 0])
    ax_bev = fig.add_subplot(gs[:, 1:])

    ax_l.imshow(img_l)
    ax_l.set_title("Cam 2 Image", fontsize=11, pad=6)
    ax_l.axis("off")
    ax_l.set_aspect("equal")

    ax_r.imshow(img_r, cmap="gray")
    ax_r.set_title("Cam 0 Image", fontsize=11, pad=6)
    ax_r.axis("off")
    ax_r.set_aspect("equal")

    ax_cam3.imshow(img_cam3)
    ax_cam3.set_title("Cam 3 Image", fontsize=11, pad=6)
    ax_cam3.axis("off")
    ax_cam3.set_aspect("equal")
    
    ax_cam1.imshow(img_cam1, cmap="gray")
    ax_cam1.set_title("Cam 1 Image", fontsize=11, pad=6)
    ax_cam1.axis("off")
    ax_cam1.set_aspect("equal")

    ax_bev.scatter(pc[:, 0], pc[:, 2], c=orange, s=1)
  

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
        ax_bev.plot(corners[[0, 1, 2, 3, 0], 0], corners[[0, 1, 2, 3, 0], 1], c=green)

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
        ax_bev.plot(corners[[0, 1, 2, 3, 0], 0], corners[[0, 1, 2, 3, 0], 1], c=red)

    ax_bev.set_title("BEV View", fontsize=12, pad=8)
    ax_bev.set_xlabel("X [m]", fontsize=10, labelpad=4)
    ax_bev.set_ylabel("Z [m]", fontsize=10, labelpad=4)
    ax_bev.set_ylim(0, 41)
    ax_bev.set_xlim(-30, 30)
    ax_bev.set_aspect("equal", adjustable="box")
    ax_bev.set_facecolor("#c6c6c6")

    fig.subplots_adjust(left=0.02, right=0.99, bottom=0.05, top=0.96, wspace=0.08, hspace=0.08)

    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    #plt.imsave(f"frame_{idx}.png", frame)

    if video_writer is None:
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_path, fourcc, 5.0, (width, height))

    video_writer.write(frame)
    plt.close(fig)

if video_writer is not None:
    video_writer.release()