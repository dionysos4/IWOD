import numpy as np
import torchvision
import tqdm
import matplotlib.pyplot as plt
from iwod.dataset import lake_constance_bag as lcodbag
from iwod.model.lightning_module import LitPSDepth
from iwod.model.submodules import PSCoder
from iwod.utils.transforms import Normalize, PadImages, ToTensor
from iwod.utils.helper import load_config
import torch
import detectron2.layers as dt2
import cv2
import copy

def init_grid(cfg, device):
    Z_MIN, Z_MAX = cfg["z_min"], cfg["z_max"]
    X_MIN, X_MAX = cfg["x_min"], cfg["x_max"]
    VOXEL_Z_SIZE = cfg["z_size"]
    VOXEL_X_SIZE = cfg["x_size"]

    shifts_z = torch.arange(Z_MAX, Z_MIN - np.sign(VOXEL_Z_SIZE) * 1e-10, step=VOXEL_Z_SIZE, 
        dtype=torch.float32, device=device) + VOXEL_Z_SIZE / 2.
    shifts_x = torch.arange(X_MIN, X_MAX - np.sign(VOXEL_X_SIZE) * 1e-10, step=VOXEL_X_SIZE,
        dtype=torch.float32, device=device) + VOXEL_X_SIZE / 2.
        
    # indexing='ij' verhindert Warnungen bei neueren PyTorch-Versionen
    shifts_z, shifts_x = torch.meshgrid(shifts_z, shifts_x, indexing='ij') 
    locations_bev = torch.stack([shifts_x, shifts_z], dim=-1).reshape(-1, 2)
    return locations_bev



def predict(idx, dataset, locations_bev, model, ps_coder, device, score_threshold=0.3, nms_threshold=0.0001):
    """
    Runs the prediction pipeline for a single sample in the dataset.

    args:
        idx (int): Index of the sample in the dataset.
        dataset: The dataset object containing the samples.
        locations_bev: Pre-computed BEV grid locations.
        model: The trained model for prediction.
        ps_coder: The PSCoder object for decoding angles.
        device: The device (CPU or GPU) to run the computations on.
        score_threshold (float): Threshold for filtering predictions based on confidence score.
        nms_threshold (float): IoU threshold for Non-Maximum Suppression (NMS).

    returns:
        Tuple of detected bounding boxes and their properties.
    """
    #prepare input data
    data, depth_target, annotations = dataset[idx]
    
    ref_img = data[0].unsqueeze(0).to(device)
    src_imgs = [img.unsqueeze(0).to(device) for img in data[1]]
    T_rcam_lcam = [t.unsqueeze(0).to(device) for t in data[2]]
    intrinsics = [i.unsqueeze(0).to(device) for i in data[3]]
    ref_cam_inv_intrinsic = data[4].unsqueeze(0).to(device)
    Tr_cam_plane_hom = data[5].unsqueeze(0).to(device)

    network_input = (ref_img, src_imgs, T_rcam_lcam, intrinsics, ref_cam_inv_intrinsic, Tr_cam_plane_hom)

    # inference
    with torch.no_grad():
        depth, score, bbox_cent, bbox_dim, centerness, bbox_reg_angle = model(network_input)
        
        # Squeeze Batch Dimension
        score = score.squeeze(0)
        bbox_cent = bbox_cent.squeeze(0)
        bbox_dim = bbox_dim.squeeze(0)
        centerness = centerness.squeeze(0)
        bbox_reg_angle = bbox_reg_angle.squeeze(0)

    # --- POST-PROCESSING ---
    score_sigmoid = torch.sigmoid(score[0])
    centerness_sigmoid = torch.sigmoid(centerness[0])
    weighted_score = score_sigmoid * centerness_sigmoid
    score_mask = weighted_score > score_threshold

    X = locations_bev[:,0].view(weighted_score.shape)
    Z = locations_bev[:,1].view(weighted_score.shape)

    regression = torch.cat((bbox_cent, bbox_dim), dim=0)

    # decode angle
    angle_regression = bbox_reg_angle.permute(1, 2, 0)
    angle_regression = angle_regression.reshape(-1, angle_regression.shape[2])
    angle_regression = ps_coder.decode(angle_regression)
    angle_regression = angle_regression.reshape(regression.shape[1], regression.shape[2])

    # Filter detections based on score threshold
    zfxf = torch.nonzero(score_mask)
    zf, xf = zfxf[:,0], zfxf[:,1]
    
    detected_X = X[zf, xf]
    detected_Z = Z[zf, xf]
    detected_regressions = regression.permute(1,2,0)[zf, xf]
    detected_angles = angle_regression[zf, xf]
    detected_scores = weighted_score[score_mask]

    # --- NMS ---
    if len(detected_scores) > 0:
        x_center = detected_X + detected_regressions[:, 0]
        z_center = detected_Z + detected_regressions[:, 1]
        w = detected_regressions[:, 2]
        l = detected_regressions[:, 3]
        
        potential_boxes = torch.cat((
            x_center.unsqueeze(dim=1), 
            z_center.unsqueeze(dim=1),
            w.unsqueeze(dim=1), 
            l.unsqueeze(dim=1),
            torch.rad2deg(detected_angles).unsqueeze(dim=1)
        ), dim=1)

        nms_idx = dt2.nms_rotated(potential_boxes, detected_scores, nms_threshold)

        detected_X = detected_X[nms_idx]
        detected_Z = detected_Z[nms_idx]
        detected_scores = detected_scores[nms_idx]
        detected_regressions = detected_regressions[nms_idx]
        detected_angles = detected_angles[nms_idx]

    return detected_X, detected_Z, detected_scores, detected_regressions, detected_angles


CONFIG_PATH = "/home/dennis/git_repos/IWOD/config/train_lcod.yaml"
DATASET_PATH = "/mnt/deepdoubt/dennis_data/bags/Solgenia_10_06_2021/seq_2_0/extracted_dataset_factor_2"
CKPT_PATH = "/mnt/deepdoubt/dennis_data/logging/kitti_stereo/1052/lcod-epoch=81-train_loss=0.00.ckpt"
VIDEO_PATH = "seq_2_0.mp4"

video_writer = None

# read cfg
cfg = load_config(CONFIG_PATH)

transform = torchvision.transforms.Compose([
    Normalize(mean_ref=cfg["mean_ref"],
                std_ref=cfg["std_ref"],
                means=cfg["mean_target"],
                stds=cfg["std_target"]),
    PadImages((cfg["pad_image_h"], cfg["pad_image_w"])),
    ToTensor()
])

dataset = lcodbag.LCDBagDataset(
    DATASET_PATH,
    transform=transform
)

# 4. Load Model
model = LitPSDepth.load_from_checkpoint(CKPT_PATH)
device = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# 5. Init PSCoder
ps_coder = PSCoder("le90", 4, device=device)

# 6. Pre-compute BEV Grid
locations_bev = init_grid(cfg, device)

# colors
orange = (255/255, 140/255, 0/255)
green = (57/255, 255/255, 20/255)
red = (254/255, 0/255, 0/255)

for idx in tqdm.tqdm(range(len(dataset))):
    det_X, det_Z, det_scores, det_regs, det_angles = predict(idx=idx, dataset=dataset, locations_bev=locations_bev, model=model, ps_coder=ps_coder, device=device)
    
    data = dataset[idx]
    img_l = data[0][0].numpy().transpose(1, 2, 0)
    img_l = (img_l * cfg["std_ref"] + cfg["mean_ref"]).clip(0, 1)
    img_r = data[0][1][0].numpy().transpose(1, 2, 0)
    img_r = (img_r * cfg["std_target"][0] + cfg["mean_target"][0]).clip(0, 1)
    K_l = np.linalg.inv(data[0][4].numpy())
    T_cam_plane = data[0][5].numpy()
    T_cam_plane_hom = np.eye(4)
    T_cam_plane_hom[:3] = T_cam_plane
    T_plane_cam_hom = np.linalg.inv(T_cam_plane_hom) 
    
    # get pointcloud         
    pc = dataset.get_point_cloud() 
    # transform pointcloud to plane coordinates
    pc_hom = pc[:, :4]
    pc_hom[:, 3] = 1
    pc = np.einsum("ij,nj->ni", T_plane_cam_hom, pc_hom)[:, :3]
    
    fig = plt.figure(figsize=(16, 8), facecolor="white", dpi=250)
    gs = fig.add_gridspec(2, 3, width_ratios=[3, 3, 6], height_ratios=[1.0, 1.5])

    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_det = fig.add_subplot(gs[1, 0:2])
    ax_bev = fig.add_subplot(gs[:, 2])

    ax_l.imshow(img_l)
    ax_l.set_title("Left Image", fontsize=11, pad=6)
    ax_l.axis("off")
    ax_l.set_aspect("equal")

    ax_r.imshow(img_r, cmap="gray")
    ax_r.set_title("Right Image", fontsize=11, pad=6)
    ax_r.axis("off")
    ax_r.set_aspect("equal")

    ax_bev.scatter(pc[:, 0], pc[:, 2], c=orange, s=1)
    
    img_l_detection = copy.deepcopy(img_l)    
    
    for j in range(len(det_X)):  
        x = det_X[j]
        z = det_Z[j]
        x = x + det_regs[j][0]
        z = z + det_regs[j][1]
        w = det_regs[j][2]
        l = det_regs[j][3]
        theta = det_angles[j]
        x, z, w, l, theta = x.item(), z.item(), w.item(), l.item(), theta.item()
        
        # l always greater than w
        if w > l:
            w, l = l, w
            theta += np.pi / 2
            # 2. Normalize theta in [−π/2, π/2]
            #    Note: (θ + π/2) % π − π/2 bringt alles in [−π/2, π/2]
            theta = (theta + np.pi / 2) % np.pi - np.pi / 2
        
        c1 = np.array([-w / 2, l / 2])
        c2 = np.array([w / 2, l / 2])
        c3 = np.array([w / 2, -l / 2])
        c4 = np.array([-w / 2, -l / 2])
        corners = np.array([c1, c2, c3, c4])
        R = np.array([[np.cos(theta), np.sin(theta)],
                    [-np.sin(theta), np.cos(theta)]])
        corners = corners @ R.T
        corners[:, 0] += x
        corners[:, 1] += z
        ax_bev.plot(corners[[0, 1, 2, 3, 0], 0], corners[[0, 1, 2, 3, 0], 1], c=red)
        
        # plot into left camera image
        constant_height = 4
        c1 = np.array([-w / 2, 0, l / 2])
        c2 = np.array([w / 2, 0, l / 2])
        c3 = np.array([w / 2, 0, -l / 2])
        c4 = np.array([-w / 2, 0, -l / 2])
        c5 = np.array([-w / 2, -constant_height, l / 2])
        c6 = np.array([w / 2, -constant_height, l / 2])
        c7 = np.array([w / 2, -constant_height, -l / 2])
        c8 = np.array([-w / 2, -constant_height, -l / 2])
        corners_3d = np.array([c1, c2, c3, c4, c5, c6, c7, c8])
        R = np.array([[np.cos(theta), 0, np.sin(theta)],
                    [0, 1, 0],
                    [-np.sin(theta), 0, np.cos(theta)]])
        corners_3d = corners_3d @ R.T
        corners_3d[:, 0] += x
        corners_3d[:, 2] += z
        corners_3d_hom = np.hstack((corners_3d, np.ones((corners_3d.shape[0], 1))))
        corners_3d_cam = np.einsum("ij,nj->ni", T_cam_plane, corners_3d_hom)
        corners_2d_hom = np.einsum("ij,nj->ni", K_l, corners_3d_cam)
        corners_2d = corners_2d_hom[:, :2] / corners_2d_hom[:, 2:3]

        # draw lines between the corners to form the 3D bounding box and project it onto the left camera image using cv2.line
        corners_2d = corners_2d.astype(int)
        # draw the edges of the box
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
            cv2.line(img_l_detection, tuple(corners_2d[i]), tuple(corners_2d[j]), color=red, thickness=2)
    
    ax_det.imshow(img_l_detection) # Dein Detection-Bild hier einfügen
    ax_det.set_title("Detection", fontsize=11, pad=6)
    ax_det.axis("off")
    ax_det.set_aspect("equal")
        
    ax_bev.set_title("BEV View", fontsize=12, pad=8)
    ax_bev.set_xlabel("X [m]", fontsize=10, labelpad=4)
    ax_bev.set_ylabel("Z [m]", fontsize=10, labelpad=4)
    ax_bev.set_ylim(30, 240)
    ax_bev.set_xlim(-105, 110)
    ax_bev.set_aspect("equal", adjustable="box")
    ax_bev.set_facecolor("#c6c6c6")
    

    # KAMERA FRUSTUM EINZEICHNEN
    fx = K_l[0, 0]
    cx = K_l[0, 2]
    W = img_l.shape[1]
    # Maximale Tiefe für die Linien (passt zu deinem ax.set_ylim(10, 100))
    z_max = 240.0
    x_left = (0 - cx) * z_max / fx
    x_right = (W - cx) * z_max / fx
    # Punkte in homogenen Kamerakoordinaten (x, y, z, 1) definieren. y = 0 ist Kamerahöhe.
    cam_origin = np.array([0, 0, 0, 1])
    cam_left = np.array([x_left, 0, z_max, 1])
    cam_right = np.array([x_right, 0, z_max, 1])

    origin_plane = T_plane_cam_hom @ cam_origin
    left_plane = T_plane_cam_hom @ cam_left
    right_plane = T_plane_cam_hom @ cam_right

    # Linien vom Ursprung zum linken und rechten Rand zeichnen (X = Index 0, Z = Index 2)
    ax_bev.plot([origin_plane[0], left_plane[0]], [origin_plane[2], left_plane[2]], 
            color='black', linestyle='--', linewidth=1, alpha=0.7) # Weiß und gestrichelt
    ax_bev.plot([origin_plane[0], right_plane[0]], [origin_plane[2], right_plane[2]], 
            color='black', linestyle='--', linewidth=1, alpha=0.7)
    
    plt.tight_layout()
    fig.subplots_adjust(left=0.02, right=0.99, bottom=0.05, top=0.96, wspace=0.08, hspace=0.08)

    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    

    if video_writer is None:
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(VIDEO_PATH, fourcc, 10.0, (width, height))

    video_writer.write(frame)
    plt.close(fig)

if video_writer is not None:
    video_writer.release()