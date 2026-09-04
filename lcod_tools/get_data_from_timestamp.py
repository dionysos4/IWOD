#!/usr/bin/env python
import sys
import roslib
import rospy
import rosbag
from rospy import rostime
import argparse
import os
import copy
import py_cpp_utils
import numpy as np
import cv2
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage
from scipy.spatial.transform import Rotation

#### INSTALL DEPENDENCIES TO USE THIS SCRIPT
# conda create -n ros python=3.8
# conda activate ros
# conda config --env --add channels conda-forge
# conda config --env --add channels robostack
# conda config --env --set channel_priority strict
# conda install ros-noetic-desktop
# pip install numpy opencv-python scipy

DUMMY_FIELD_PREFIX = '__'

# mappings between PointField types and numpy types
type_mappings = [(PointField.INT8, np.dtype('int8')), (PointField.UINT8, np.dtype('uint8')), (PointField.INT16, np.dtype('int16')),
                (PointField.UINT16, np.dtype('uint16')), (PointField.INT32, np.dtype('int32')), (PointField.UINT32, np.dtype('uint32')),
                (PointField.FLOAT32, np.dtype('float32')), (PointField.FLOAT64, np.dtype('float64'))]
pftype_to_nptype = dict(type_mappings)
nptype_to_pftype = dict((nptype, pftype) for pftype, nptype in type_mappings)

# sizes (in bytes) of PointField types
pftype_sizes = {PointField.INT8: 1, PointField.UINT8: 1, PointField.INT16: 2, PointField.UINT16: 2,
                PointField.INT32: 4, PointField.UINT32: 4, PointField.FLOAT32: 4, PointField.FLOAT64: 8}


def pointcloud2_to_array(cloud_msg, squeeze=True):

    dtype_list = fields_to_dtype(cloud_msg.fields, cloud_msg.point_step)
    cloud_arr = np.fromstring(cloud_msg.data, dtype_list)

    cloud_arr = cloud_arr[[fname for fname, _type in dtype_list if not (fname[:len(DUMMY_FIELD_PREFIX)] == DUMMY_FIELD_PREFIX)]]
    
    if squeeze and cloud_msg.height == 1:
        return np.reshape(cloud_arr, (cloud_msg.width,))
    else:
        return np.reshape(cloud_arr, (cloud_msg.height, cloud_msg.width))


def fields_to_dtype(fields, point_step):

    offset = 0
    np_dtype_list = []
    for f in fields:
        while offset < f.offset:
            # might be extra padding between fields
            np_dtype_list.append(('%s%d' % (DUMMY_FIELD_PREFIX, offset), np.uint8))
            offset += 1

        dtype = pftype_to_nptype[f.datatype]
        if f.count != 1:
            dtype = np.dtype((dtype, f.count))

        np_dtype_list.append((f.name, dtype))
        offset += pftype_sizes[f.datatype] * f.count

    # might be extra padding between points
    while offset < point_step:
        np_dtype_list.append(('%s%d' % (DUMMY_FIELD_PREFIX, offset), np.uint8))
        offset += 1
        
    return np_dtype_list



def get_data(timestamp, bagfile):
    timestamp_0 = rospy.Time(int(timestamp.split(".")[0]), timestamp.split(".")[1])
    timestamp_1 = copy.deepcopy(timestamp_0)
    timestamp_1.nsecs += 50000000

    ros_start_time = copy.deepcopy(timestamp_0)
    ros_start_time.secs = ros_start_time.secs - 1  
    ros_end_time = copy.deepcopy(timestamp_0)
    ros_end_time.secs = ros_end_time.secs + 1

    transform_flag = 0

    img_l = []
    img_r = []
    K_l = []
    K_r = []
    D_l = []
    D_r = []
    R_l = []
    R_r = []
    P_l = []
    P_r = []
    R = []
    T = []

    R_camera_in_velo = []
    R_camera_in_velo_2_cam = []
    T_camera_in_velo_2_cam = []

    msg_buffer = []

    T_camr_caml = None
    T_caml_velo = None

    # calibration is for the whole sequence the same
    for topic, msg, t in rosbag.Bag(bagfile).read_messages():
        if topic == "/tf":
            for transformation in msg.transforms:
                if transformation.header.frame_id == "base_camera_left":
                    T = transformation.transform.translation
                    R = transformation.transform.rotation
                    T = [T.x, T.y, T.z]
                    R = [R.x, R.y, R.z, R.w]
                    R_caml_camr = Rotation.from_quat(R).as_matrix()
                    T_camr_caml = np.zeros((4,4))
                    T_camr_caml[:3,:3] = R_caml_camr.T
                    T_camr_caml[:3,3] = -R_caml_camr.T @ T
                    T_camr_caml[3,3] = 1

                if transformation.child_frame_id == "camera_in_velodyne_coords":
                    T = transformation.transform.translation
                    R = transformation.transform.rotation
                    T_camera_in_velo_2_cam = [T.x, T.y, T.z]
                    R_camera_in_velo_2_cam = [R.x, R.y, R.z, R.w]
                    T_velo_caminvel = np.zeros((4,4))
                    T_velo_caminvel[:3,:3] = Rotation.from_quat(R_camera_in_velo_2_cam).as_matrix()
                    T_velo_caminvel[:3,3] = T_camera_in_velo_2_cam
                    T_velo_caminvel[3,3] = 1

                    T_caminvel_caml = np.zeros((4,4))
                    T_caminvel_caml[:3,:3] = Rotation.from_quat([0.5, -0.5, 0.5, -0.5]).as_matrix()
                    T_caminvel_caml[3,3] = 1

                    T_velo_caml = T_velo_caminvel @ T_caminvel_caml
                    T_caml_velo = np.linalg.inv(T_velo_caml)

                if T_camr_caml is not None and T_caml_velo is not None:
                    break



    for topic, msg, t in rosbag.Bag(bagfile).read_messages(start_time=ros_start_time, end_time=ros_end_time):

        if topic == "/stereo/left/image_raw":
            if msg.header.stamp >= timestamp_0 and msg.header.stamp < timestamp_1:
                msg_buffer.append(msg.header.stamp)
                img_l = py_cpp_utils.unpack_12bit_packed(msg.data, 2880, 1920)
                img_l = cv2.cvtColor(img_l, cv2.COLOR_BayerBG2RGB)
                ### save as 8 bit image
                img_l = img_l / (np.power(2, 16) - 1)
            
        if topic == "/stereo/right/image_raw":
            if msg.header.stamp >= timestamp_0 and msg.header.stamp < timestamp_1:
                msg_buffer.append(msg.header.stamp)
                img_r = py_cpp_utils.unpack_12bit_packed(msg.data, 2880, 1920)
                img_r = cv2.cvtColor(img_r, cv2.COLOR_BayerBG2RGB)
                ### save as 8 bit image
                img_r = img_r / (np.power(2, 16) - 1)

        if topic == "/stereo/left/camera_info":
            if msg.header.stamp >= timestamp_0 and msg.header.stamp < timestamp_1:
                msg_buffer.append(msg.header.stamp)
                K_l = msg.K
                D_l = msg.D
                R_l = msg.R
                P_l = msg.P

        if topic == "/stereo/right/camera_info":
            if msg.header.stamp >= timestamp_0 and msg.header.stamp < timestamp_1:
                msg_buffer.append(msg.header.stamp)
                K_r = msg.K
                D_r = msg.D
                R_r = msg.R
                P_r = msg.P
        
        if topic == "/velodyne_points":
            local_timestamp = copy.deepcopy(timestamp_0) 
            local_timestamp.nsecs -= 10000000
            if msg.header.stamp >= timestamp_0 and msg.header.stamp < timestamp_1:
                msg_buffer.append(msg.header.stamp)
                pc = pointcloud2_to_array(msg)
                x = pc['x']
                y = pc['y']
                z = pc['z']
                
                x[x!=x] = 0.0
                y[y!=y] = 0.0
                z[z!=z] = 0.0

                ply_vec = np.zeros((x.flatten().shape[0], 3))
                ply_vec[:,0] = x.flatten()
                ply_vec[:,1] = y.flatten()
                ply_vec[:,2] = z.flatten()

                mask = ply_vec[:,:3].sum(axis=1) > 0.
                ply_vec = ply_vec[mask]

    # check if all timestamps are the same
    for i, msg_timestamp in enumerate(msg_buffer):
        for j in range(len(msg_buffer)):
            if i == j:
                continue
            if abs(msg_timestamp - msg_buffer[j]) >= rospy.Duration(0,5000000):
                rospy.logerr("Data isn't synced")
                exit(1)


    return img_l, img_r, K_l, D_l, R_l, P_l, K_r, D_r, R_r, P_r, pc, T_camr_caml, T_caml_velo



# if __name__ == "__main__":
#     img_l, img_r, K_l, D_l, R_l, P_l, K_r, D_r, R_r, P_r, ply_vec, _, _ = get_data("1623332868.500000000", "/mnt/deepdoubt/dennis_data/bags/Solgenia_10_06_2021/seq_1_0.bag")
#     print(img_l.shape)