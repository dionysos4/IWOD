import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
from get_data_from_timestamp import get_data
from decimal import Decimal


def extract_data(bag_file, save_dir, downsample_factor, timestamp_from, timestamp_to):
    """
    Extracts data from bag file and save them as png and npz files.
    Args:
        bag_file: path to bag file
        save_dir: directory to save extracted data
        downsample_factor: downsample factor
        timestamp_from: start timestamp
        timestamp_to: end timestamp
    """

    print(bag_file, save_dir, downsample_factor)

    BAG_FILE = bag_file
    DOWNSAMPLE_FACTOR = downsample_factor
    SAVE_DIR = save_dir


    np.random.seed(1)

    # create save dir
    EXTRACTED_DIR = os.path.join(SAVE_DIR, "extracted_dataset_factor_" + str(DOWNSAMPLE_FACTOR))
    os.makedirs(EXTRACTED_DIR, exist_ok=True)

    # train dir
    train_dir = os.path.join(EXTRACTED_DIR, "train")
    os.makedirs(train_dir, exist_ok=True)
    train_left_img_dir = os.path.join(train_dir, "left_img")
    os.makedirs(train_left_img_dir, exist_ok=True)
    train_right_img_dir = os.path.join(train_dir, "right_img")
    os.makedirs(train_right_img_dir, exist_ok=True)
    train_annotation_dir = os.path.join(train_dir, "annotations")
    os.makedirs(train_annotation_dir, exist_ok=True)
    train_calib_dir = os.path.join(train_dir, "calibration")
    os.makedirs(train_calib_dir, exist_ok=True)
    train_lidar_dir = os.path.join(train_dir, "lidar")
    os.makedirs(train_lidar_dir, exist_ok=True)

    # generate timestamps
    start = Decimal(timestamp_from)
    end = Decimal(timestamp_to)
    step = Decimal("0.100000000") # 10 Hz is 0.1 seconds

    timestamps = []
    current = start
    while current <= end:
        timestamps.append(format(current, ".9f"))
        current += step

    # loop over time stamps and extract data
    for i, timestamp in enumerate(timestamps):
        img_l, img_r, K_l, D_l, R_l, P_l, K_r, D_r, R_r, P_r, ply_vec, T_camr_caml, T_caml_velo = get_data(timestamp, BAG_FILE)

        K_l = np.array(K_l).reshape(3,3)
        K_r = np.array(K_r).reshape(3,3)
        D_l = np.array(D_l)
        D_r = np.array(D_r)
        R_l = np.array(R_l).reshape(3,3)
        R_r = np.array(R_r).reshape(3,3)
        P_l = np.array(P_l).reshape(3,4)
        P_r = np.array(P_r).reshape(3,4)
        ply_vec = np.array(ply_vec)
        pc = np.stack((ply_vec["x"], ply_vec["y"], ply_vec["z"], ply_vec["intensity"], ply_vec["ring"]), axis=1)

        left_img = cv2.undistort(img_l, K_l, D_l)
        right_img = cv2.undistort(img_r, K_r, D_r)

        height, width = left_img.shape[:2]
        
        # resize images and intrinsics
        left_img = cv2.resize(left_img, (width//DOWNSAMPLE_FACTOR, height//DOWNSAMPLE_FACTOR),
                            interpolation=cv2.INTER_CUBIC)
        right_img = cv2.resize(right_img, (width//DOWNSAMPLE_FACTOR, height//DOWNSAMPLE_FACTOR),
                            interpolation=cv2.INTER_CUBIC)
        # clip images
        left_img = np.clip(left_img, 0, 1)
        right_img = np.clip(right_img, 0, 1)

        K_l[:2] /= DOWNSAMPLE_FACTOR
        K_r[:2] /= DOWNSAMPLE_FACTOR
        P_l[:2] /= DOWNSAMPLE_FACTOR
        P_r[:2] /= DOWNSAMPLE_FACTOR
        
        filename = timestamp.split(".")[0] + "_" + timestamp.split(".")[1][:3]

        plt.imsave(os.path.join(train_left_img_dir, filename + ".png"), left_img)
        plt.imsave(os.path.join(train_right_img_dir, filename + ".png"), right_img)


        np.savez(os.path.join(train_calib_dir, filename + ".npz"), 
                            K_l=K_l, K_r=K_r, 
                            D_l=D_l, D_r=D_r, 
                            R_l=R_l, R_r=R_r, 
                            P_l=P_l, P_r=P_r,
                            Tr_cam_velo=T_caml_velo,
                            Tr_lcam_rcam=np.linalg.inv(T_camr_caml))
    
        np.savez(os.path.join(train_lidar_dir, filename + ".npz"),
                            lidar_pc=pc)


def main():
    extract_data("/mnt/deepdoubt/dennis_data/bags/Solgenia_10_06_2021/seq_8_0.bag", "/mnt/deepdoubt/dennis_data/bags/Solgenia_10_06_2021/seq_8_0", 2, "1623334315.500000000", "1623334347.500000000")


if __name__ == "__main__":
    main()