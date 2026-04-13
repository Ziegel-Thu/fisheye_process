#!/usr/bin/env python3
"""
针孔相机内参标定脚本

支持两种标定板:
  1. 棋盘格 (Chessboard)
  2. ChArUco (棋盘格 + ArUco 标记, 推荐, 容忍部分遮挡)

用法:
  # 棋盘格
  python calibrate_pinhole.py --image_dir ./calib_images --board chessboard --rows 9 --cols 6 --square_size 25

  # ChArUco (推荐)
  python calibrate_pinhole.py --image_dir ./calib_images --board charuco --rows 7 --cols 5 --square_size 35 --marker_size 26 --dict DICT_4X4_50

  # 生成 ChArUco 标定板 PDF
  python calibrate_pinhole.py --generate_board --board charuco --rows 7 --cols 5 --square_size 35 --marker_size 26

输出:
  calibration/pinhole_intrinsics.yaml
  会自动更新 config.yaml 中的 pinhole 内参
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np
import yaml


# ============================================================
# 从视频抽帧
# ============================================================
def extract_frames_from_video(video_path, output_dir, interval=15, max_frames=80, blur_threshold=80.0):
    """
    从视频中抽取清晰帧用于标定

    Args:
        video_path: 视频文件路径
        output_dir: 输出帧图像目录
        interval: 每隔多少帧抽一帧
        max_frames: 最大抽帧数
        blur_threshold: 拉普拉斯方差阈值, 低于此值认为模糊而跳过
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] 无法打开视频: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"视频: {video_path}")
    print(f"分辨率: {w}x{h}, FPS: {fps:.1f}, 总帧数: {total_frames}")
    print(f"抽帧间隔: {interval} 帧 (~{interval/fps:.1f}s), 模糊阈值: {blur_threshold}")
    print()

    os.makedirs(output_dir, exist_ok=True)
    saved = 0
    frame_idx = 0

    while saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % interval == 0:
            # 模糊检测: 拉普拉斯方差
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            if laplacian_var >= blur_threshold:
                out_path = os.path.join(output_dir, f"frame_{saved:04d}.png")
                cv2.imwrite(out_path, frame)
                saved += 1
            # 模糊帧静默跳过

        frame_idx += 1

    cap.release()
    print(f"已从视频抽取 {saved} 帧清晰图像 → {output_dir}")
    if saved < 6:
        print("[WARN] 抽取帧数较少, 建议降低 --interval 或 --blur_threshold")
    print()
    return saved


# ============================================================
# ChArUco 相关
# ============================================================
ARUCO_DICT_MAP = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
}


def create_charuco_board(rows, cols, square_size, marker_size, dict_name):
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[dict_name])
    board = cv2.aruco.CharucoBoard((cols, rows), square_size / 1000.0, marker_size / 1000.0, aruco_dict)
    return board, aruco_dict


def generate_charuco_board_image(board, cols, rows, output_path="charuco_board.png",
                                  px_per_mm=10, margin=20):
    """生成 ChArUco 标定板图像"""
    img_w = cols * px_per_mm * 35 + 2 * margin  # 近似
    img_h = rows * px_per_mm * 35 + 2 * margin
    img = board.generateImage((img_w, img_h), marginSize=margin)
    cv2.imwrite(output_path, img)
    print(f"ChArUco 标定板已保存: {output_path}")
    print(f"打印后请测量实际格子尺寸，确保与 --square_size 一致")
    return output_path


# ============================================================
# 标定核心
# ============================================================
def calibrate_chessboard(image_dir, rows, cols, square_size_mm):
    """棋盘格标定"""
    pattern_size = (cols, rows)  # OpenCV 用 (宽,高) = (cols, rows)
    square_size = square_size_mm / 1000.0  # 转米

    # 3D 物点
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

    obj_points = []
    img_points = []
    image_size = None

    images = sorted(glob.glob(os.path.join(image_dir, "*")))
    images = [f for f in images if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]

    if not images:
        print(f"[ERROR] {image_dir} 中未找到图像")
        sys.exit(1)

    print(f"找到 {len(images)} 张图像, 棋盘 {cols}x{rows} 角点, 格子 {square_size_mm}mm")
    print()

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(
            gray, pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
        )
        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners2)
            print(f"  ✓ {os.path.basename(img_path)}")
        else:
            print(f"  ✗ {os.path.basename(img_path)} (未检测到)")

    print(f"\n有效图像: {len(obj_points)} / {len(images)}")
    if len(obj_points) < 6:
        print("[ERROR] 有效图像不足 (最少需要 6 张), 请补充标定图像")
        sys.exit(1)

    print("标定中...")
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )
    return ret, K, dist, image_size, len(obj_points)


def calibrate_charuco(image_dir, rows, cols, square_size_mm, marker_size_mm, dict_name):
    """ChArUco 标定"""
    board, aruco_dict = create_charuco_board(rows, cols, square_size_mm, marker_size_mm, dict_name)
    detector_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)

    all_charuco_corners = []
    all_charuco_ids = []
    image_size = None

    images = sorted(glob.glob(os.path.join(image_dir, "*")))
    images = [f for f in images if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]

    if not images:
        print(f"[ERROR] {image_dir} 中未找到图像")
        sys.exit(1)

    print(f"找到 {len(images)} 张图像, ChArUco {cols}x{rows}, 格子 {square_size_mm}mm, 标记 {marker_size_mm}mm")
    print()

    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])

        # 检测 ArUco 标记
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 3:
            # 插值 ChArUco 角点
            ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                corners, ids, gray, board
            )
            if ret >= 4:
                all_charuco_corners.append(charuco_corners)
                all_charuco_ids.append(charuco_ids)
                print(f"  ✓ {os.path.basename(img_path)} ({ret} 角点)")
            else:
                print(f"  ✗ {os.path.basename(img_path)} (角点不足: {ret})")
        else:
            n = 0 if ids is None else len(ids)
            print(f"  ✗ {os.path.basename(img_path)} (标记不足: {n})")

    print(f"\n有效图像: {len(all_charuco_corners)} / {len(images)}")
    if len(all_charuco_corners) < 6:
        print("[ERROR] 有效图像不足 (最少需要 6 张), 请补充标定图像")
        sys.exit(1)

    print("标定中...")
    ret, K, dist, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_charuco_corners, all_charuco_ids, board, image_size, None, None
    )
    return ret, K, dist, image_size, len(all_charuco_corners)


# ============================================================
# 保存结果
# ============================================================
def save_results(K, dist, image_size, rms, n_images, script_dir):
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    w, h = image_size

    print()
    print("=" * 50)
    print("标定结果")
    print("=" * 50)
    print(f"图像尺寸: {w} x {h}")
    print(f"重投影误差 (RMS): {rms:.4f} px")
    print(f"使用 {n_images} 张图像")
    print(f"fx = {fx:.4f}")
    print(f"fy = {fy:.4f}")
    print(f"cx = {cx:.4f}")
    print(f"cy = {cy:.4f}")
    print(f"畸变系数: {dist.ravel().tolist()}")
    print()

    if rms > 1.0:
        print("[WARN] 重投影误差 > 1.0px, 标定质量较差, 建议补充图像或调整标定板覆盖")

    # 保存到 calibration/pinhole_intrinsics.yaml
    calib_dir = os.path.join(script_dir, "calibration")
    os.makedirs(calib_dir, exist_ok=True)

    intrinsics = {
        "camera_model": "pinhole",
        "image_width": w,
        "image_height": h,
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "distortion": dist.ravel().tolist(),
        "rms_reprojection_error": float(rms),
        "n_calibration_images": n_images,
    }
    intrinsics_path = os.path.join(calib_dir, "pinhole_intrinsics.yaml")
    with open(intrinsics_path, "w", encoding="utf-8") as f:
        yaml.dump(intrinsics, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    print(f"内参已保存: {intrinsics_path}")

    # 更新 config.yaml
    config_path = os.path.join(script_dir, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        cfg["pinhole"]["image_width"] = w
        cfg["pinhole"]["image_height"] = h
        cfg["pinhole"]["fx"] = round(float(fx), 4)
        cfg["pinhole"]["fy"] = round(float(fy), 4)
        cfg["pinhole"]["cx"] = round(float(cx), 4)
        cfg["pinhole"]["cy"] = round(float(cy), 4)

        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        print(f"config.yaml 已更新")


def main():
    parser = argparse.ArgumentParser(description="针孔相机内参标定")
    parser.add_argument("--image_dir", type=str, default="./calib_images",
                        help="标定图像目录")
    parser.add_argument("--board", type=str, choices=["chessboard", "charuco"],
                        default="charuco", help="标定板类型")
    parser.add_argument("--rows", type=int, default=7, help="标定板行数 (角点数或格子数)")
    parser.add_argument("--cols", type=int, default=5, help="标定板列数")
    parser.add_argument("--square_size", type=float, default=35.0,
                        help="格子边长 (mm)")
    parser.add_argument("--marker_size", type=float, default=26.0,
                        help="ArUco 标记边长 (mm, 仅 charuco)")
    parser.add_argument("--dict", type=str, default="DICT_4X4_50",
                        choices=list(ARUCO_DICT_MAP.keys()),
                        help="ArUco 字典 (仅 charuco)")
    parser.add_argument("--generate_board", action="store_true",
                        help="生成标定板图像并退出")
    parser.add_argument("--video", type=str, default=None,
                        help="从视频抽帧标定 (替代 --image_dir)")
    parser.add_argument("--interval", type=int, default=15,
                        help="视频抽帧间隔 (帧数, 默认15)")
    parser.add_argument("--max_frames", type=int, default=80,
                        help="最大抽帧数 (默认80)")
    parser.add_argument("--blur_threshold", type=float, default=80.0,
                        help="模糊检测阈值, 低于此值跳过 (默认80)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 生成标定板
    if args.generate_board:
        if args.board == "charuco":
            board, _ = create_charuco_board(
                args.rows, args.cols, args.square_size, args.marker_size, args.dict
            )
            generate_charuco_board_image(board, args.cols, args.rows)
        else:
            # 棋盘格直接用已有的即可
            print("棋盘格无需生成, 直接打印标准棋盘格图案即可")
        return

    # 从视频抽帧
    if args.video:
        extract_frames_from_video(
            args.video, args.image_dir,
            interval=args.interval,
            max_frames=args.max_frames,
            blur_threshold=args.blur_threshold,
        )

    # 标定
    if args.board == "charuco":
        rms, K, dist, image_size, n = calibrate_charuco(
            args.image_dir, args.rows, args.cols,
            args.square_size, args.marker_size, args.dict
        )
    else:
        rms, K, dist, image_size, n = calibrate_chessboard(
            args.image_dir, args.rows, args.cols, args.square_size
        )

    save_results(K, dist, image_size, rms, n, script_dir)


if __name__ == "__main__":
    main()
