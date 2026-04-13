#!/usr/bin/env python3
"""
鱼眼→针孔 离线转换脚本 (图像 + 视频)

功能:
  1. 直接使用 SEUCM (Enhanced Unified Camera Model) 投影模型
  2. 自建 remap 查找表（无需转换为 KB 模型，零精度损失）
  3. 批量转换数据集中所有 episode 的图像
  4. 支持可选的旋转补偿 (R_rel from hand-eye calibration)
  5. 支持深度感知的完整 3D 重投影 (旋转+平移补偿)
  6. 支持 mp4 视频转换 (单个/批量)

原理:
  【仅旋转模式 (无深度)】
  对输出针孔图每个像素 (u,v) → 反投射为 3D 射线 → R_rel 旋转 →
  SEUCM 投影到鱼眼图像坐标 → 构建 remap 表 → cv2.remap

  【深度感知模式 (有深度)】
  对鱼眼图像每个像素 → SEUCM 反投射为 3D 射线 → 乘以深度得 3D 点 →
  完整 T_rel 变换 (R+t) → 针孔投影 → 前向 warp + z-buffer → 空洞修补

用法:
    python convert.py                                            # 批量转换图像数据集
    python convert.py --preview                                  # 预览模式，每个 episode 仅第一张
    python convert.py --single image.png                         # 单张图像测试
    python convert.py --single video.mp4                         # 单个视频转换 (自动检测)
    python convert.py --single image.png --depth depth.png       # 带深度的单张测试
    python convert.py --video                                    # 批量转换视频数据集
    python convert.py --video --input-dir /path/to/videos        # 指定输入目录
    python convert.py --pinhole-intrinsics calibration/pinhole_intrinsics.yaml
"""

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_pinhole_intrinsics(cfg: dict, config_dir: str = ".") -> None:
    """
    从 OpenCV 格式或普通 YAML 标定文件加载针孔内参到 cfg["pinhole"]。
    
    支持两种格式:
    1. OpenCV YAML (%YAML:1.0): 含 camera_matrix, image_width, image_height
    2. 普通 YAML: 含 fx, fy, cx, cy, image_width, image_height
    """
    pinhole_cfg = cfg.get("pinhole", {})
    intrinsics_file = pinhole_cfg.get("intrinsics_file")
    if not intrinsics_file:
        return  # 没配文件，用 config.yaml 里的直接值
    
    path = Path(config_dir) / intrinsics_file if not Path(intrinsics_file).is_absolute() else Path(intrinsics_file)
    if not path.exists():
        raise FileNotFoundError(f"针孔内参文件不存在: {path}")

    # 尝试 OpenCV FileStorage 格式
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if fs.isOpened():
        w = int(fs.getNode("image_width").real())
        h = int(fs.getNode("image_height").real())
        K = fs.getNode("camera_matrix").mat()
        fs.release()
        if K is not None:
            cfg["pinhole"] = {
                "intrinsics_file": intrinsics_file,
                "image_width": w,
                "image_height": h,
                "fx": float(K[0, 0]),
                "fy": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
            }
            print(f"针孔内参: {w}x{h}, fx={K[0,0]:.2f}, fy={K[1,1]:.2f} (从 {intrinsics_file})")
            return
    
    # fallback: 普通 YAML
    with open(path, "r", encoding="utf-8") as f:
        intr = yaml.safe_load(f)
    required = ["image_width", "image_height", "fx", "fy", "cx", "cy"]
    missing = [k for k in required if k not in intr]
    if missing:
        raise ValueError(f"标定文件缺少字段: {missing}")
    cfg["pinhole"] = {
        "intrinsics_file": intrinsics_file,
        "image_width": int(intr["image_width"]),
        "image_height": int(intr["image_height"]),
        "fx": float(intr["fx"]),
        "fy": float(intr["fy"]),
        "cx": float(intr["cx"]),
        "cy": float(intr["cy"]),
    }
    print(f"针孔内参: {intr['image_width']}x{intr['image_height']} (从 {intrinsics_file})")


def compute_extrinsics(cfg: dict, config_dir: str = "."):
    """
    从 hand-eye 标定文件自动计算 R_rel, t_rel 并写入 cfg。
    
    T_cam_tcp: TCP 在相机坐标系下的位姿 (TCP→cam)
    P_cam = R @ P_tcp + t
    
    fisheye→pinhole 变换链:
      R_rel = R_B @ R_A^T
      t_rel = t_B - R_B @ R_A^T @ t_A
    """
    ext = cfg.get("extrinsics", {})
    path_A = ext.get("T_cam_tcp_A")
    path_B = ext.get("T_cam_tcp_B")

    if not path_A or not path_B:
        return  # 没配标定文件，跳过

    # 支持相对路径（相对于 config.yaml 所在目录）
    path_A = Path(config_dir) / path_A if not Path(path_A).is_absolute() else Path(path_A)
    path_B = Path(config_dir) / path_B if not Path(path_B).is_absolute() else Path(path_B)

    if not path_A.exists() or not path_B.exists():
        print(f"[WARN] 标定文件不存在: {path_A} / {path_B}, 跳过外参计算")
        return

    with open(path_A, "r") as f:
        T_A = np.array(yaml.safe_load(f)["T_cam_tcp_A"], dtype=np.float64)
    with open(path_B, "r") as f:
        T_B = np.array(yaml.safe_load(f)["T_cam_tcp_B"], dtype=np.float64)

    R_A, t_A = T_A[:3, :3], T_A[:3, 3]
    R_B, t_B = T_B[:3, :3], T_B[:3, 3]

    R_rel = R_B @ R_A.T
    t_rel = t_B - R_B @ R_A.T @ t_A

    cfg["R_rel"] = R_rel.flatten().tolist()
    cfg["t_rel"] = t_rel.tolist()

    angle = np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1)))
    baseline = np.linalg.norm(t_rel) * 1000
    print(f"外参: 旋转 {angle:.1f}°, 基线 {baseline:.1f}mm (自动计算)")


def build_camera_params(cfg: dict):
    """从配置构建相机参数"""
    pin = cfg["pinhole"]

    K_pinhole = np.array([
        [pin["fx"], 0, pin["cx"]],
        [0, pin["fy"], pin["cy"]],
        [0, 0, 1],
    ], dtype=np.float64)

    if cfg.get("R_rel") is not None:
        R_rel = np.array(cfg["R_rel"], dtype=np.float64).reshape(3, 3)
    else:
        R_rel = np.eye(3, dtype=np.float64)

    return K_pinhole, R_rel


def is_depth_enabled(cfg: dict) -> bool:
    """检查深度感知模式是否启用"""
    depth_cfg = cfg.get("depth", {})
    return depth_cfg.get("enabled", False)


def seucm_project(pts_3d, fx, fy, cx, cy, alpha, beta):
    """
    SEUCM (Enhanced Unified Camera Model) 投影
    pts_3d: (N, 3) — 相机坐标系下的 3D 点
    返回: (N, 2) — 像素坐标 (u, v), 无效点为 NaN
    """
    X = pts_3d[:, 0]
    Y = pts_3d[:, 1]
    Z = pts_3d[:, 2]

    rho2 = X**2 + Y**2
    d = np.sqrt(beta * rho2 + Z**2)
    denom = alpha * d + (1 - alpha) * Z

    # 有效性检查: denom > 0 才能正常投影
    valid = denom > 1e-10

    u = np.full_like(X, np.nan)
    v = np.full_like(Y, np.nan)
    u[valid] = fx * X[valid] / denom[valid] + cx
    v[valid] = fy * Y[valid] / denom[valid] + cy

    return u, v, valid


def seucm_unproject(u, v, fx, fy, cx, cy, alpha, beta):
    """
    SEUCM 反投影: 像素坐标 → 3D 射线方向
    u, v: (N,) 像素坐标
    返回: mx, my, mz (N,) — 3D 射线方向 (非归一化), valid (N,) 布尔数组
    """
    mx = (u - cx) / fx
    my = (v - cy) / fy
    r2 = mx**2 + my**2

    # 判别式: 需要 >= 0 才有解
    disc = 1.0 - (2.0 * alpha - 1.0) * beta * r2
    valid = disc >= 0

    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))

    # alpha != 0.5 时的通用公式
    denom_alpha = 2.0 * alpha - 1.0
    if abs(denom_alpha) < 1e-10:
        # alpha ≈ 0.5 的特殊情况: 退化为线性
        mz = (1.0 - beta * r2 / 4.0) * np.ones_like(mx)
    else:
        mz = (alpha * sqrt_disc - (1.0 - alpha)) / denom_alpha

    return mx, my, mz, valid


def load_depth(depth_path, depth_cfg, img_h, img_w):
    """
    加载深度图并转换为米制浮点数组
    支持: 16-bit PNG, NPY, EXR
    或使用默认常数深度（如果文件不存在或加载失败）
    """
    # 如果指定的深度路径不存在，尝试用默认深度
    if depth_path is None or not depth_path.exists():
        default_depth = depth_cfg.get("default_depth", None)
        if default_depth is not None:
            print(f"  [INFO] 深度图不存在，使用默认深度 {default_depth} m")
            depth = np.full((img_h, img_w), default_depth, dtype=np.float64)
            return depth
        else:
            return None
    
    ext = depth_path.suffix.lower()
    if ext == ".npy":
        depth = np.load(str(depth_path)).astype(np.float64)
    elif ext == ".exr":
        depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if depth is not None and depth.ndim == 3:
            depth = depth[:, :, 0]  # 取第一通道
        depth = depth.astype(np.float64) if depth is not None else None
    else:
        # PNG / TIFF 等, 以原始位深读取
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is not None:
            depth = depth.astype(np.float64)

    if depth is None:
        # 加载失败，尝试用默认深度
        default_depth = depth_cfg.get("default_depth", None)
        if default_depth is not None:
            print(f"  [INFO] 深度图读取失败，使用默认深度 {default_depth} m")
            depth = np.full((img_h, img_w), default_depth, dtype=np.float64)
            return depth
        return None

    # 应用缩放因子 (例如 0.001 将 mm 转为 m)
    scale = depth_cfg.get("scale", 0.001)
    depth *= scale

    return depth


def forward_warp_with_depth(img, depth, cfg):
    """
    深度感知的前向 warp: 鱼眼图像+深度 → 针孔图像

    流程:
      1. SEUCM 反投影所有鱼眼像素 → 3D 射线
      2. 射线 × 深度 → 3D 点云
      3. T_rel 变换 (R_rel + t_rel) → 针孔相机坐标系
      4. 针孔投影 → 输出像素坐标
      5. Z-buffer splatting → 输出图像
      6. 空洞修补

    返回: 转换后的针孔图像
    """
    fish = cfg["fisheye"]
    pin = cfg["pinhole"]
    depth_cfg = cfg.get("depth", {})
    K_pinhole, R_rel = build_camera_params(cfg)

    # 获取平移向量
    t_rel = np.array(cfg.get("t_rel", [0, 0, 0]), dtype=np.float64)

    out_h, out_w = pin["image_height"], pin["image_width"]
    fish_h, fish_w = fish["image_height"], fish["image_width"]

    # 1. 生成鱼眼图像所有像素坐标
    u_f, v_f = np.meshgrid(np.arange(fish_w), np.arange(fish_h))
    u_f = u_f.astype(np.float64).ravel()
    v_f = v_f.astype(np.float64).ravel()

    # 2. SEUCM 反投影 → 3D 射线方向
    mx, my, mz, valid = seucm_unproject(
        u_f, v_f,
        fish["fx"], fish["fy"], fish["cx"], fish["cy"],
        fish["alpha"], fish["beta"]
    )

    # 3. 获取深度并生成 3D 点云
    d = depth.ravel().astype(np.float64)
    valid = valid & (d > 0.01)  # 过滤无效深度 (< 1cm)

    # 射线归一化后乘以深度
    ray_dirs = np.vstack([mx, my, mz])  # (3, N)
    ray_norm = np.linalg.norm(ray_dirs, axis=0, keepdims=True)
    ray_norm = np.maximum(ray_norm, 1e-10)

    depth_type = depth_cfg.get("type", "z_depth")
    if depth_type == "euclidean":
        # 欧氏距离: 直接沿射线方向缩放
        pts_3d = (ray_dirs / ray_norm) * d[np.newaxis, :]  # (3, N)
    else:
        # z_depth: 深度是沿 Z 轴的距离, 需要按 mz 缩放
        scale_z = d / np.maximum(mz, 1e-10)
        pts_3d = ray_dirs * scale_z[np.newaxis, :]  # (3, N)

    # 4. 完整 T_rel 变换
    pts_pinhole = R_rel @ pts_3d + t_rel[:, np.newaxis]  # (3, N)

    # 5. 针孔投影
    Z_p = pts_pinhole[2, :]
    valid = valid & (Z_p > 0.01)  # 必须在相机前方

    u_p = K_pinhole[0, 0] * pts_pinhole[0, :] / Z_p + K_pinhole[0, 2]
    v_p = K_pinhole[1, 1] * pts_pinhole[1, :] / Z_p + K_pinhole[1, 2]

    # 边界检查
    valid = valid & (u_p >= 0) & (u_p < out_w - 1) & (v_p >= 0) & (v_p < out_h - 1)

    # 6. Z-buffer splatting
    output = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    z_buffer = np.full((out_h, out_w), np.inf, dtype=np.float64)

    # 只处理有效像素
    idx_valid = np.where(valid)[0]
    u_int = np.round(u_p[idx_valid]).astype(np.int32)
    v_int = np.round(v_p[idx_valid]).astype(np.int32)
    z_vals = Z_p[idx_valid]

    # 获取源像素坐标
    u_src = (u_f[idx_valid]).astype(np.int32)
    v_src = (v_f[idx_valid]).astype(np.int32)

    # 按 Z 从远到近排序, 近处覆盖远处 (painter's algorithm 反向)
    sort_idx = np.argsort(-z_vals)  # 远→近
    u_int = u_int[sort_idx]
    v_int = v_int[sort_idx]
    z_vals = z_vals[sort_idx]
    u_src = u_src[sort_idx]
    v_src = v_src[sort_idx]

    # 写入输出图像 (近处自然覆盖远处)
    for i in range(len(u_int)):
        uo, vo = u_int[i], v_int[i]
        if z_vals[i] < z_buffer[vo, uo]:
            z_buffer[vo, uo] = z_vals[i]
            output[vo, uo] = img[v_src[i], u_src[i]]

    # 7. 空洞修补
    mask = (z_buffer == np.inf).astype(np.uint8)
    if mask.any():
        inpaint_radius = depth_cfg.get("inpaint_radius", 3)
        output = cv2.inpaint(output, mask, inpaint_radius, cv2.INPAINT_TELEA)

    return output


def forward_warp_with_depth_fast(img, depth, cfg):
    """
    深度感知前向 warp 的向量化版本 (避免 Python for 循环)
    利用 numpy 高级索引实现 z-buffer splatting
    """
    fish = cfg["fisheye"]
    pin = cfg["pinhole"]
    depth_cfg = cfg.get("depth", {})
    K_pinhole, R_rel = build_camera_params(cfg)
    t_rel = np.array(cfg.get("t_rel", [0, 0, 0]), dtype=np.float64)

    out_h, out_w = pin["image_height"], pin["image_width"]
    fish_h, fish_w = fish["image_height"], fish["image_width"]

    # 1. 鱼眼像素坐标网格
    u_f, v_f = np.meshgrid(np.arange(fish_w), np.arange(fish_h))
    u_f = u_f.astype(np.float64).ravel()
    v_f = v_f.astype(np.float64).ravel()

    # 2. SEUCM 反投影
    mx, my, mz, valid = seucm_unproject(
        u_f, v_f, fish["fx"], fish["fy"], fish["cx"], fish["cy"],
        fish["alpha"], fish["beta"]
    )

    # 3. 深度 → 3D 点云
    d = depth.ravel().astype(np.float64)
    valid = valid & (d > 0.01)
    ray_dirs = np.vstack([mx, my, mz])

    depth_type = depth_cfg.get("type", "z_depth")
    if depth_type == "euclidean":
        ray_norm = np.linalg.norm(ray_dirs, axis=0, keepdims=True)
        pts_3d = (ray_dirs / np.maximum(ray_norm, 1e-10)) * d[np.newaxis, :]
    else:
        scale_z = d / np.maximum(mz, 1e-10)
        pts_3d = ray_dirs * scale_z[np.newaxis, :]

    # 4. T_rel 变换 + 针孔投影
    pts_pinhole = R_rel @ pts_3d + t_rel[:, np.newaxis]
    Z_p = pts_pinhole[2, :]
    valid = valid & (Z_p > 0.01)

    u_p = K_pinhole[0, 0] * pts_pinhole[0, :] / Z_p + K_pinhole[0, 2]
    v_p = K_pinhole[1, 1] * pts_pinhole[1, :] / Z_p + K_pinhole[1, 2]
    valid = valid & (u_p >= 0) & (u_p < out_w - 1) & (v_p >= 0) & (v_p < out_h - 1)

    # 5. 向量化 z-buffer splatting
    idx = np.where(valid)[0]
    u_int = np.round(u_p[idx]).astype(np.int32)
    v_int = np.round(v_p[idx]).astype(np.int32)
    z_vals = Z_p[idx]
    u_src = u_f[idx].astype(np.int32)
    v_src = v_f[idx].astype(np.int32)

    # 按 Z 从远到近排序 → 近处最后写入自然覆盖远处
    order = np.argsort(-z_vals)
    u_int, v_int = u_int[order], v_int[order]
    u_src, v_src = u_src[order], v_src[order]

    # 利用 numpy 高级索引批量写入 (最后一次写入的值保留)
    output = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    written = np.zeros((out_h, out_w), dtype=bool)

    output[v_int, u_int] = img[v_src, u_src]
    written[v_int, u_int] = True

    # 6. 空洞修补
    mask = (~written).astype(np.uint8)
    if mask.any():
        inpaint_radius = depth_cfg.get("inpaint_radius", 3)
        output = cv2.inpaint(output, mask, inpaint_radius, cv2.INPAINT_TELEA)

    return output


def build_remap_table(cfg):
    """
    直接用 SEUCM 模型构建 remap 查找表 (零精度损失)

    流程: 输出针孔像素 → 3D 射线 → R_rel 旋转到鱼眼帧 → SEUCM 投影 → 鱼眼像素
    """
    fish = cfg["fisheye"]
    pin = cfg["pinhole"]
    K_pinhole, R_rel = build_camera_params(cfg)

    out_w, out_h = pin["image_width"], pin["image_height"]

    # 1. 生成输出图像所有像素坐标网格
    u_out, v_out = np.meshgrid(np.arange(out_w), np.arange(out_h))
    u_out = u_out.astype(np.float64).ravel()
    v_out = v_out.astype(np.float64).ravel()
    ones = np.ones_like(u_out)

    # 2. 针孔反投影: 像素 → 归一化 3D 射线
    K_inv = np.linalg.inv(K_pinhole)
    pts_norm = K_inv @ np.vstack([u_out, v_out, ones])  # (3, N)

    # 3. 旋转到鱼眼相机坐标系 (R_rel 的逆)
    #    R_rel 定义: 从鱼眼帧到针孔帧, 所以反向是 R_rel.T
    pts_fish = R_rel.T @ pts_norm  # (3, N)
    pts_fish = pts_fish.T  # (N, 3)

    # 4. SEUCM 投影到鱼眼图像
    u_fish, v_fish, valid = seucm_project(
        pts_fish,
        fish["fx"], fish["fy"], fish["cx"], fish["cy"],
        fish["alpha"], fish["beta"]
    )

    # 5. 边界检查
    in_bounds = (
        valid &
        (u_fish >= 0) & (u_fish < fish["image_width"]) &
        (v_fish >= 0) & (v_fish < fish["image_height"])
    )
    u_fish[~in_bounds] = -1.0
    v_fish[~in_bounds] = -1.0

    # 6. 构建 cv2.remap 使用的 map
    map_x = u_fish.reshape(out_h, out_w).astype(np.float32)
    map_y = v_fish.reshape(out_h, out_w).astype(np.float32)

    return map_x, map_y


def get_interp_flag(name: str) -> int:
    flags = {
        "NEAREST": cv2.INTER_NEAREST,
        "LINEAR": cv2.INTER_LINEAR,
        "CUBIC": cv2.INTER_CUBIC,
        "LANCZOS4": cv2.INTER_LANCZOS4,
    }
    return flags.get(name.upper(), cv2.INTER_LINEAR)


def get_border_flag(name: str) -> int:
    flags = {
        "CONSTANT": cv2.BORDER_CONSTANT,
        "REPLICATE": cv2.BORDER_REPLICATE,
        "REFLECT": cv2.BORDER_REFLECT,
    }
    return flags.get(name.upper(), cv2.BORDER_CONSTANT)


def remap_image(img, map1, map2, interp, border_mode, border_value):
    return cv2.remap(
        img, map1, map2, interp,
        borderMode=border_mode,
        borderValue=(border_value, border_value, border_value),
    )


def convert_single_image(src_path, dst_path, map1, map2, interp, border_mode, border_value, ext, quality,
                         cfg=None, depth_path=None):
    """转换单张图像并保存 (支持深度感知模式)"""
    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  [WARN] 无法读取: {src_path}")
        return False

    if cfg is not None and is_depth_enabled(cfg):
        depth_cfg = cfg.get("depth", {})
        img_h, img_w = img.shape[:2]
        depth_path_obj = depth_path if depth_path is not None else None
        depth = load_depth(depth_path_obj, depth_cfg, img_h, img_w)
        if depth is not None:
            result = forward_warp_with_depth_fast(img, depth, cfg)
        else:
            print(f"  [WARN] 深度不可用, 回退到仅旋转模式")
            result = remap_image(img, map1, map2, interp, border_mode, border_value)
    else:
        result = remap_image(img, map1, map2, interp, border_mode, border_value)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if ext.lower() in (".jpg", ".jpeg"):
        cv2.imwrite(str(dst_path), result, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(str(dst_path), result)
    return True


def find_episodes(input_dir: Path, image_subdir: str):
    """查找所有包含图像子目录的 episode"""
    episodes = []
    if not input_dir.exists():
        return episodes
    for ep_dir in sorted(input_dir.iterdir()):
        if ep_dir.is_dir() and (ep_dir / image_subdir).is_dir():
            episodes.append(ep_dir)
    return episodes


def process_episode(ep_dir, output_root, image_subdir, image_ext,
                    map1, map2, interp, border_mode, border_value,
                    quality, preview_only, cfg=None):
    """处理单个 episode 的所有图像"""
    img_dir = ep_dir / image_subdir
    ep_name = ep_dir.name
    out_ep_dir = output_root / ep_name
    out_img_dir = out_ep_dir / image_subdir

    # 深度相关
    use_depth = cfg is not None and is_depth_enabled(cfg)
    depth_cfg = cfg.get("depth", {}) if cfg else {}
    depth_subdir = depth_cfg.get("subdir", "depth")
    depth_ext = depth_cfg.get("ext", ".png")
    default_depth = depth_cfg.get("default_depth", None)
    depth_dir = ep_dir / depth_subdir if use_depth else None

    # 检查深度目录是否存在
    has_depth_dir = use_depth and depth_dir is not None and depth_dir.is_dir()
    has_default_depth = use_depth and default_depth is not None
    
    if use_depth and not has_depth_dir and not has_default_depth:
        print(f"  [{ep_name}] 深度模式已启用但未找到深度目录且无默认深度值, 回退到仅旋转模式")
        use_depth = False
    elif use_depth and not has_depth_dir and has_default_depth:
        print(f"  [{ep_name}] 使用默认深度 {default_depth} m (未找到深度目录)")

    # 查找图像
    image_files = sorted(img_dir.glob(f"*{image_ext}"))
    if not image_files:
        # 尝试其他常见扩展名
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            image_files = sorted(img_dir.glob(f"*{ext}"))
            if image_files:
                image_ext = ext
                break

    if not image_files:
        print(f"  [{ep_name}] 未找到图像，跳过")
        return 0

    if preview_only:
        image_files = image_files[:1]

    converted = 0
    for img_path in image_files:
        dst_path = out_img_dir / img_path.name

        # 查找对应深度图
        depth_path = None
        if use_depth and depth_dir is not None:
            depth_path = depth_dir / (img_path.stem + depth_ext)
            if not depth_path.exists():
                # 尝试直接同名
                depth_path = depth_dir / img_path.name
                if not depth_path.exists():
                    depth_path = None

        if convert_single_image(img_path, dst_path, map1, map2,
                                interp, border_mode, border_value,
                                image_ext, quality,
                                cfg=cfg, depth_path=depth_path):
            converted += 1

    # 复制非图像文件 (actions.npy, tcp_poses.npy 等)
    if not preview_only:
        for f in ep_dir.iterdir():
            if f.is_file() and f.name != image_subdir:
                dst = out_ep_dir / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(str(f), str(dst))
        # 复制子目录中的非图像文件
        for f in ep_dir.iterdir():
            if f.is_dir() and f.name != image_subdir:
                dst = out_ep_dir / f.name
                if not dst.exists():
                    shutil.copytree(str(f), str(dst))

    return converted


def save_camera_info(output_root, K_pinhole, cfg):
    """保存转换后的相机信息"""
    pin = cfg["pinhole"]
    info = {
        "camera_model": "pinhole",
        "image_width": pin["image_width"],
        "image_height": pin["image_height"],
        "fx": float(K_pinhole[0, 0]),
        "fy": float(K_pinhole[1, 1]),
        "cx": float(K_pinhole[0, 2]),
        "cy": float(K_pinhole[1, 2]),
    }
    out_path = output_root / "camera_info.yaml"
    with open(str(out_path), "w", encoding="utf-8") as f:
        yaml.dump(info, f, default_flow_style=False, allow_unicode=True)
    print(f"相机参数已保存: {out_path}")


def convert_dataset(cfg, preview_only=False):
    """批量转换整个数据集"""
    ds = cfg["dataset"]
    proc = cfg["processing"]

    input_dir = Path(ds["input_dir"])
    output_dir = Path(ds["output_dir"])
    image_subdir = ds["image_subdir"]
    image_ext = ds["image_ext"]
    quality = proc.get("save_quality", 95)

    K_pinhole, R_rel = build_camera_params(cfg)

    print("=" * 60)
    print("鱼眼→针孔 离线图像转换 (SEUCM 直接投影)")
    print("=" * 60)
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"鱼眼分辨率: {cfg['fisheye']['image_width']}x{cfg['fisheye']['image_height']}")
    print(f"鱼眼模型: SEUCM (alpha={cfg['fisheye']['alpha']}, beta={cfg['fisheye']['beta']})")
    print(f"输出分辨率: {cfg['pinhole']['image_width']}x{cfg['pinhole']['image_height']}")
    print(f"旋转补偿: {'有 (R_rel)' if cfg.get('R_rel') is not None else '无 (仅去畸变)'}")

    use_depth = is_depth_enabled(cfg)
    if use_depth:
        depth_cfg = cfg.get("depth", {})
        t_rel = cfg.get("t_rel", [0, 0, 0])
        baseline = np.linalg.norm(t_rel)
        default_depth = depth_cfg.get("default_depth", None)
        print(f"深度感知模式: 启用 (完整 R+t 3D 重投影)")
        print(f"  深度格式: {depth_cfg.get('ext', '.png')}, 缩放: {depth_cfg.get('scale', 0.001)}, 类型: {depth_cfg.get('type', 'z_depth')}")
        if default_depth is not None:
            print(f"  默认深度: {default_depth} m")
        print(f"  平移补偿: |t_rel| = {baseline*1000:.1f} mm")
    else:
        print(f"平移补偿: 无 (仅旋转模式, 如需启用请设置 depth.enabled=true)")

    if preview_only:
        print("*** 预览模式: 每个 episode 仅处理第1张 ***")
    print()

    print("计算 remap 查找表 (SEUCM 直接投影)...")
    map1, map2 = build_remap_table(cfg)

    interp = get_interp_flag(proc.get("interpolation", "LINEAR"))
    border_mode = get_border_flag(proc.get("border_mode", "CONSTANT"))
    border_value = proc.get("border_value", 0)

    # 查找 episodes
    episodes = find_episodes(input_dir, image_subdir)
    if not episodes:
        # 如果没有 episode 子目录结构, 尝试直接处理 input_dir 下的图像
        if (input_dir / image_subdir).is_dir():
            episodes = [input_dir]
        else:
            print(f"[ERROR] 未找到任何 episode (在 {input_dir} 中)")
            print(f"  期望结构: {input_dir}/episode_XXX/{image_subdir}/")
            return

    output_dir.mkdir(parents=True, exist_ok=True)

    total_converted = 0
    for ep_dir in episodes:
        ep_name = ep_dir.name if ep_dir != input_dir else "."
        n = process_episode(
            ep_dir, output_dir, image_subdir, image_ext,
            map1, map2, interp, border_mode, border_value,
            quality, preview_only, cfg=cfg,
        )
        total_converted += n
        print(f"  [{ep_name}] 转换 {n} 张图像")

    # 保存相机参数
    K_pinhole, _ = build_camera_params(cfg)
    save_camera_info(output_dir, K_pinhole, cfg)

    print()
    print(f"完成! 共转换 {total_converted} 张图像 → {output_dir}")


# ================================================================
# 视频转换
# ================================================================

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def is_video_file(path: str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def convert_single_video(src_path, dst_path, map_x, map_y, cfg):
    """转换单个视频文件 (仅旋转模式 remap)"""
    proc = cfg.get("processing", {})
    interp = get_interp_flag(proc.get("interpolation", "LINEAR"))
    border_value = proc.get("border_value", 0)
    pin = cfg["pinhole"]
    out_w, out_h = pin["image_width"], pin["image_height"]

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        print(f"  [ERROR] 无法打开: {src_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        print(f"  [ERROR] 无法创建输出视频: {dst_path}")
        cap.release()
        return False

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        converted = cv2.remap(
            frame, map_x, map_y, interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(border_value, border_value, border_value),
        )
        writer.write(converted)
        frame_idx += 1
        if frame_idx % 50 == 0 or frame_idx == total_frames:
            print(f"    {frame_idx}/{total_frames} 帧", end="\r")

    cap.release()
    writer.release()
    src_name = Path(src_path).name
    dst_name = Path(dst_path).name
    print(f"  {src_name}: {frame_idx} 帧, {fps:.1f}fps → {dst_name}")
    return True


def convert_video_single_mode(cfg, video_path: str):
    """单个视频转换 (用于 --single 模式)"""
    map_x, map_y = build_remap_table(cfg)

    src = Path(video_path)
    dst = src.parent / f"{src.stem}_converted{src.suffix}"

    print(f"视频转换: {src}")
    print(f"  鱼眼: {cfg['fisheye']['image_width']}x{cfg['fisheye']['image_height']} SEUCM")
    print(f"  针孔: {cfg['pinhole']['image_width']}x{cfg['pinhole']['image_height']}")
    print(f"  旋转补偿: {'有' if cfg.get('R_rel') is not None else '无'}")

    ok = convert_single_video(src, dst, map_x, map_y, cfg)
    if ok:
        print(f"转换结果: {dst}")


def convert_video_dataset(cfg, input_dir=None, output_dir=None, preview_only=False):
    """批量转换视频数据集"""
    ds = cfg["dataset"]
    if input_dir is None:
        input_dir = Path(ds["input_dir"])
    else:
        input_dir = Path(input_dir)
    if output_dir is None:
        output_dir = Path(ds["output_dir"])
    else:
        output_dir = Path(output_dir)

    print("=" * 60)
    print("鱼眼→针孔 视频批量转换 (SEUCM)")
    print("=" * 60)
    print(f"输入: {input_dir}")
    print(f"输出: {output_dir}")
    print(f"鱼眼: {cfg['fisheye']['image_width']}x{cfg['fisheye']['image_height']} SEUCM")
    print(f"针孔: {cfg['pinhole']['image_width']}x{cfg['pinhole']['image_height']} "
          f"(fx={cfg['pinhole']['fx']}, fy={cfg['pinhole']['fy']})")
    print(f"旋转补偿: {'有' if cfg.get('R_rel') is not None else '无'}")
    if preview_only:
        print("*** 预览模式: 仅处理第1个视频 ***")
    print()

    print("构建 remap 查找表...")
    map_x, map_y = build_remap_table(cfg)
    print("完成\n")

    # 查找所有视频文件
    mp4_files = []
    for ext in VIDEO_EXTS:
        mp4_files.extend(sorted(input_dir.glob(f"*{ext}")))
    mp4_files.sort(key=lambda p: p.name)

    if preview_only:
        mp4_files = mp4_files[:1]

    if not mp4_files:
        print(f"[ERROR] 未找到视频文件: {input_dir}")
        return

    print(f"待转换: {len(mp4_files)} 个视频\n")
    output_dir.mkdir(parents=True, exist_ok=True)

    total_ok = 0
    for mp4_path in mp4_files:
        dst_path = output_dir / mp4_path.name
        if dst_path.exists():
            print(f"  {mp4_path.name}: 已存在，跳过")
            total_ok += 1
            continue

        ok = convert_single_video(mp4_path, dst_path, map_x, map_y, cfg)
        if ok:
            total_ok += 1

        # 复制对应的 json/states.png/alignment.png 等附属文件
        for suffix in [".json", "_states.png", "_alignment.png"]:
            aux_src = mp4_path.with_suffix(suffix)
            if not aux_src.exists():
                # 尝试 stem + suffix 模式 (e.g., episode_000001_left.json)
                aux_src = mp4_path.parent / (mp4_path.stem + suffix.replace(mp4_path.suffix, ""))
            if aux_src.exists():
                aux_dst = output_dir / aux_src.name
                if not aux_dst.exists():
                    shutil.copy2(str(aux_src), str(aux_dst))

    print(f"\n完成! {total_ok}/{len(mp4_files)} 个视频转换成功 → {output_dir}")

    # 保存相机参数
    K_pinhole, _ = build_camera_params(cfg)
    save_camera_info(output_dir, K_pinhole, cfg)


def convert_single(cfg, image_path: str, depth_path: str = None):
    """转换单张图像用于测试 (支持可选深度图)"""
    proc = cfg["processing"]

    map1, map2 = build_remap_table(cfg)

    interp = get_interp_flag(proc.get("interpolation", "LINEAR"))
    border_mode = get_border_flag(proc.get("border_mode", "CONSTANT"))
    border_value = proc.get("border_value", 0)

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] 无法读取: {image_path}")
        sys.exit(1)

    # 深度感知模式
    use_depth = is_depth_enabled(cfg)
    if use_depth:
        depth_cfg = cfg.get("depth", {})
        img_h, img_w = img.shape[:2]
        depth_path_obj = Path(depth_path) if depth_path is not None else None
        depth = load_depth(depth_path_obj, depth_cfg, img_h, img_w)
        if depth is not None:
            if depth_path is not None:
                print(f"深度感知模式: 使用深度图 {depth_path}")
                print(f"  深度范围: {depth[depth > 0].min():.3f} ~ {depth.max():.3f} m")
            else:
                print(f"深度感知模式: 使用默认深度 {depth_cfg.get('default_depth', 'N/A')} m")
            result = forward_warp_with_depth_fast(img, depth, cfg)
        else:
            print(f"[WARN] 深度图/默认深度均不可用, 回退到仅旋转模式")
            result = remap_image(img, map1, map2, interp, border_mode, border_value)
    else:
        result = remap_image(img, map1, map2, interp, border_mode, border_value)

    # 保存到同目录
    src = Path(image_path)
    suffix = "_depth_converted" if use_depth else "_converted"
    dst = src.parent / f"{src.stem}{suffix}{src.suffix}"
    cv2.imwrite(str(dst), result)
    print(f"转换结果: {dst}")

    # 拼接对比图
    h_orig, w_orig = img.shape[:2]
    h_out, w_out = result.shape[:2]
    # resize 鱼眼图到输出大小
    img_resized = cv2.resize(img, (w_out, h_out))
    comparison = np.hstack([img_resized, result])
    comp_path = src.parent / f"{src.stem}_comparison{src.suffix}"
    cv2.imwrite(str(comp_path), comparison)
    print(f"对比图: {comp_path}  (左: 鱼眼原图 resize, 右: 转换结果)")


def main():
    parser = argparse.ArgumentParser(description="鱼眼→针孔 离线转换 (图像/视频)")
    parser.add_argument("--preview", action="store_true", help="预览模式，每个 episode 仅处理第1张/第1个视频")
    parser.add_argument("--single", type=str, default=None, help="单张图像或单个视频测试 (自动检测格式)")
    parser.add_argument("--depth", type=str, default=None, help="单张测试时的深度图路径")
    parser.add_argument("--video", action="store_true", help="视频批量转换模式")
    parser.add_argument("--input-dir", type=str, default=None, help="视频输入目录 (默认用 config.yaml 中的 dataset.input_dir)")
    parser.add_argument("--output-dir", type=str, default=None, help="视频输出目录 (默认用 config.yaml 中的 dataset.output_dir)")
    parser.add_argument("--pinhole-intrinsics", type=str, default=None,
                        help="针孔标定结果 YAML 路径（如 calibration/pinhole_intrinsics.yaml），用于覆盖 config.yaml 内参")
    depth_group = parser.add_mutually_exclusive_group()
    depth_group.add_argument("--use-depth", action="store_true", help="强制启用深度模式（覆盖配置文件）")
    depth_group.add_argument("--no-depth", action="store_true", help="强制关闭深度模式（覆盖配置文件）")
    args = parser.parse_args()

    cfg = load_config("config.yaml")

    # 从标定文件自动加载针孔内参
    config_dir = str(Path("config.yaml").parent.resolve())
    load_pinhole_intrinsics(cfg, config_dir)

    # 从标定文件自动计算外参
    compute_extrinsics(cfg, config_dir)

    if args.pinhole_intrinsics:
        # 命令行指定的标定文件覆盖 config.yaml
        cfg["pinhole"]["intrinsics_file"] = args.pinhole_intrinsics
        load_pinhole_intrinsics(cfg, ".")
        print(f"  (命令行覆盖)")

    # 命令行可覆盖配置文件中的 depth.enabled
    if args.use_depth:
        cfg.setdefault("depth", {})
        cfg["depth"]["enabled"] = True
    elif args.no_depth:
        cfg.setdefault("depth", {})
        cfg["depth"]["enabled"] = False

    if args.single:
        if is_video_file(args.single):
            convert_video_single_mode(cfg, args.single)
        else:
            convert_single(cfg, args.single, depth_path=args.depth)
    elif args.video:
        convert_video_dataset(cfg, input_dir=args.input_dir, output_dir=args.output_dir,
                              preview_only=args.preview)
    else:
        convert_dataset(cfg, preview_only=args.preview)


if __name__ == "__main__":
    main()
