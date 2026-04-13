#!/usr/bin/env python3
"""
ChArUco 标定脚本 — 针孔相机模型 + 畸变

标定板参数:
  - ChArUco board: 12×9 squares
  - Square size: 15 mm
  - Marker size: 11.25 mm
  - Dictionary: DICT_5X5_100
"""

import glob
import os
import sys

import cv2
import numpy as np

# ─── 标定板参数 ───
SQUARES_X = 12
SQUARES_Y = 9
SQUARE_LENGTH = 0.015       # 15 mm → meters
MARKER_LENGTH = 0.01125     # 11.25 mm → meters
ARUCO_DICT = cv2.aruco.DICT_5X5_100

# ─── 输入输出 ───
IMAGE_DIR = "calibration_images/camera3"
OUTPUT_YAML = "calibration/camera3_intrinsics.yaml"


def create_charuco_board():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_LENGTH, MARKER_LENGTH, dictionary
    )
    return dictionary, board


def detect_charuco(image_paths, dictionary, board):
    """检测所有图像中的 ChArUco 角点"""
    all_charuco_corners = []
    all_charuco_ids = []
    image_size = None
    used_images = []

    charuco_params = cv2.aruco.CharucoParameters()
    detector_params = cv2.aruco.DetectorParameters()
    charuco_detector = cv2.aruco.CharucoDetector(board, charuco_params, detector_params)

    for i, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            print(f"  [WARN] 无法读取: {path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]  # (width, height)

        # 检测 ChArUco 角点
        charuco_corners, charuco_ids, marker_corners, marker_ids = (
            charuco_detector.detectBoard(gray)
        )

        if charuco_ids is None or len(charuco_ids) < 6:
            n = 0 if charuco_ids is None else len(charuco_ids)
            print(f"  [{i+1:3d}] {os.path.basename(path)}: corners={n} < 6, 跳过")
            continue

        ret = len(charuco_ids)

        all_charuco_corners.append(charuco_corners)
        all_charuco_ids.append(charuco_ids)
        used_images.append(path)
        nm = 0 if marker_ids is None else len(marker_ids)
        print(f"  [{i+1:3d}] {os.path.basename(path)}: {ret} corners, {nm} markers ✓")

    return all_charuco_corners, all_charuco_ids, image_size, used_images


def calibrate(all_corners, all_ids, board, image_size):
    """运行标定"""
    print(f"\n标定中... ({len(all_corners)} 张有效图像, 分辨率 {image_size})")

    # 使用 board.matchImagePoints 获取 obj/img 点对，再调 calibrateCamera
    all_obj_points = []
    all_img_points = []
    for corners, ids in zip(all_corners, all_ids):
        obj_pts, img_pts = board.matchImagePoints(corners, ids)
        all_obj_points.append(obj_pts)
        all_img_points.append(img_pts)

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_obj_points, all_img_points, image_size,
        None, None,
        flags=0,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    )

    print(f"\n标定完成!")
    print(f"  重投影误差 (RMS): {ret:.4f} px")
    print(f"  fx={camera_matrix[0,0]:.2f}  fy={camera_matrix[1,1]:.2f}")
    print(f"  cx={camera_matrix[0,2]:.2f}  cy={camera_matrix[1,2]:.2f}")
    print(f"  畸变系数: {dist_coeffs.ravel()}")

    return ret, camera_matrix, dist_coeffs, rvecs, tvecs


def save_calibration(output_path, camera_matrix, dist_coeffs, image_size, rms_error):
    """保存标定结果为 YAML"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fs = cv2.FileStorage(output_path, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", image_size[0])
    fs.write("image_height", image_size[1])
    fs.write("camera_matrix", camera_matrix)
    fs.write("distortion_coefficients", dist_coeffs)
    fs.write("rms_reprojection_error", rms_error)
    fs.release()
    print(f"\n已保存至: {output_path}")


def save_undistort_preview(used_images, camera_matrix, dist_coeffs, image_size):
    """保存几张去畸变预览"""
    preview_dir = "calibration_images/camera3_undistorted"
    os.makedirs(preview_dir, exist_ok=True)

    new_cam_mtx, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, image_size, 1, image_size
    )

    for path in used_images[:5]:
        img = cv2.imread(path)
        undist = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_cam_mtx)
        x, y, w, h = roi
        if w > 0 and h > 0:
            undist = undist[y:y+h, x:x+w]
        out_path = os.path.join(preview_dir, os.path.basename(path))
        cv2.imwrite(out_path, undist)

    print(f"去畸变预览 ({min(5, len(used_images))} 张) → {preview_dir}")


def main():
    image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.png")))
    if not image_paths:
        print(f"错误: 在 {IMAGE_DIR} 中未找到图像")
        sys.exit(1)

    print(f"找到 {len(image_paths)} 张图像")
    print(f"标定板: ChArUco {SQUARES_X}x{SQUARES_Y}, "
          f"square={SQUARE_LENGTH*1000:.1f}mm, marker={MARKER_LENGTH*1000:.2f}mm")
    print(f"字典: DICT_5X5_100\n")

    dictionary, board = create_charuco_board()

    # 检测
    all_corners, all_ids, image_size, used_images = detect_charuco(
        image_paths, dictionary, board
    )

    if len(all_corners) < 5:
        print(f"\n有效图像只有 {len(all_corners)} 张，太少了，无法标定")
        sys.exit(1)

    # 标定
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate(
        all_corners, all_ids, board, image_size
    )

    # 保存
    save_calibration(OUTPUT_YAML, camera_matrix, dist_coeffs, image_size, rms)
    save_undistort_preview(used_images, camera_matrix, dist_coeffs, image_size)


if __name__ == "__main__":
    main()
