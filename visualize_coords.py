#!/usr/bin/env python3
"""
可视化两个相机坐标系与 TCP 坐标系之间的关系
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import yaml
import os

def draw_frame(ax, R, t, label, length=0.04, colors=None):
    """画一个坐标系的三个轴 (x=红, y=绿, z=蓝)"""
    if colors is None:
        colors = ['r', 'g', 'b']
    axis_labels = ['x', 'y', 'z']
    for i in range(3):
        direction = R[:, i] * length
        ax.quiver(t[0], t[1], t[2],
                  direction[0], direction[1], direction[2],
                  color=colors[i], arrow_length_ratio=0.15, linewidth=2.0)
    ax.text(t[0], t[1], t[2] - 0.012, label, fontsize=10, fontweight='bold',
            ha='center', va='top')

def draw_camera_fov(ax, R, t, color, fov_deg=60, depth=0.06, alpha=0.15):
    """画一个简单的相机视锥 (FOV cone)"""
    half = np.tan(np.radians(fov_deg / 2)) * depth
    corners_local = np.array([
        [-half, -half, depth],
        [ half, -half, depth],
        [ half,  half, depth],
        [-half,  half, depth],
    ])
    corners_world = (R @ corners_local.T).T + t
    # 画从原点到四个角的线
    for c in corners_world:
        ax.plot([t[0], c[0]], [t[1], c[1]], [t[2], c[2]],
                color=color, alpha=0.5, linewidth=1)
    # 画四条边框
    for i in range(4):
        j = (i + 1) % 4
        ax.plot([corners_world[i, 0], corners_world[j, 0]],
                [corners_world[i, 1], corners_world[j, 1]],
                [corners_world[i, 2], corners_world[j, 2]],
                color=color, alpha=0.5, linewidth=1)

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 读取标定数据
    with open(os.path.join(script_dir, "calibration", "T_cam_tcp_A.yaml")) as f:
        T_A = np.array(yaml.safe_load(f)["T_cam_tcp_A"], dtype=np.float64)
    with open(os.path.join(script_dir, "calibration", "T_cam_tcp_B.yaml")) as f:
        T_B = np.array(yaml.safe_load(f)["T_cam_tcp_B"], dtype=np.float64)

    R_A, t_A = T_A[:3, :3], T_A[:3, 3]
    R_B, t_B = T_B[:3, :3], T_B[:3, 3]

    # 相对变换: fisheye → pinhole
    # T_cam_tcp: TCP→cam, 即 P_cam = R @ P_tcp + t
    # fisheye→pinhole: R_rel = R_B @ R_A^T, t_rel = t_B - R_B @ R_A^T @ t_A
    R_rel = R_B @ R_A.T
    t_rel = t_B - R_B @ R_A.T @ t_A

    # 旋转角度
    angle_deg = np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1)))
    baseline_mm = np.linalg.norm(t_rel) * 1000

    # ================================================================
    # 在 TCP 坐标系下表示各坐标系
    # T_cam_tcp: TCP→cam, 所以相机在 TCP 下的位姿 = T_cam_tcp 本身
    # (即 cam 的原点在 TCP 下 = cam 坐标系将 TCP 原点映射到 t,
    #  所以 cam 原点在 TCP 下 = -R^T @ t)
    # ================================================================
    # TCP 在自身坐标系下: 原点, 单位阵
    R_tcp = np.eye(3)
    t_tcp = np.zeros(3)

    # T_cam_tcp 是 TCP→cam, 所以 cam→TCP = inv(T_cam_tcp)
    # 相机在 TCP 坐标系下的位姿: R_cam_in_tcp = R^T, t_cam_in_tcp = -R^T @ t
    R_A_in_tcp = R_A.T
    t_A_in_tcp = -R_A.T @ t_A

    R_B_in_tcp = R_B.T
    t_B_in_tcp = -R_B.T @ t_B

    # ================================================================
    # 图1: 全局视图 (TCP坐标系下看所有坐标系)
    # ================================================================
    fig = plt.figure(figsize=(18, 8))
    fig.suptitle('Fisheye -> Pinhole: Coordinate Systems & Transform\n'
                 f'(OpenCV convention: x-right, y-down, z-forward | '
                 f'Rotation {angle_deg:.1f} deg | Baseline {baseline_mm:.1f} mm)',
                 fontsize=13, fontweight='bold')

    # --- subplot 1: global view in TCP frame ---
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.set_title('Camera Poses in TCP Frame', fontsize=11, pad=10)

    draw_frame(ax1, R_tcp, t_tcp, 'TCP', length=0.05)
    draw_frame(ax1, R_A_in_tcp, t_A_in_tcp, 'Fisheye (A)', length=0.04)
    draw_frame(ax1, R_B_in_tcp, t_B_in_tcp, 'Pinhole (B)', length=0.04)

    draw_camera_fov(ax1, R_A_in_tcp, t_A_in_tcp, 'orange', fov_deg=160, depth=0.04)
    draw_camera_fov(ax1, R_B_in_tcp, t_B_in_tcp, 'purple', fov_deg=70, depth=0.04)

    # 连线表示基线
    ax1.plot([t_A_in_tcp[0], t_B_in_tcp[0]],
             [t_A_in_tcp[1], t_B_in_tcp[1]],
             [t_A_in_tcp[2], t_B_in_tcp[2]],
             'k--', linewidth=1, alpha=0.5)

    ax1.set_xlabel('X (right)')
    ax1.set_ylabel('Y (down)')
    ax1.set_zlabel('Z (forward)')
    ax1.set_box_aspect([1, 1, 1])

    # --- subplot 2: relative transform in fisheye frame ---
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.set_title('Relative Transform (R_rel, t_rel) in Fisheye Frame', fontsize=11, pad=10)

    # fisheye at origin in its own frame
    draw_frame(ax2, np.eye(3), np.zeros(3), 'Fisheye (A)\norigin', length=0.04)
    draw_camera_fov(ax2, np.eye(3), np.zeros(3), 'orange', fov_deg=160, depth=0.04)

    # Pinhole pose in fisheye frame:
    # R_rel, t_rel transforms points FROM fisheye TO pinhole
    # so pinhole frame in fisheye coords = inv(T_rel)
    R_pin_in_fish = R_rel.T
    t_pin_in_fish = -R_rel.T @ t_rel

    draw_frame(ax2, R_pin_in_fish, t_pin_in_fish, 'Pinhole (B)', length=0.04)
    draw_camera_fov(ax2, R_pin_in_fish, t_pin_in_fish, 'purple', fov_deg=70, depth=0.04)

    ax2.plot([0, t_pin_in_fish[0]],
             [0, t_pin_in_fish[1]],
             [0, t_pin_in_fish[2]],
             'k--', linewidth=1, alpha=0.5)
    mid = t_pin_in_fish / 2
    ax2.text(mid[0], mid[1], mid[2] + 0.008,
             f'{baseline_mm:.1f}mm', fontsize=9, ha='center', color='gray')

    ax2.set_xlabel('X (right)')
    ax2.set_ylabel('Y (down)')
    ax2.set_zlabel('Z (forward)')
    ax2.set_box_aspect([1, 1, 1])

    plt.tight_layout()
    out_path = os.path.join(script_dir, "coordinate_systems.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"已保存: {out_path}")

    # ================================================================
    # 图2: 2D 侧视图 (更直观地展示俯仰角差异)
    # ================================================================
    fig2, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig2.suptitle('Transform Chain Detail (Side View, YZ Plane)', fontsize=13, fontweight='bold')

    # --- left: in TCP frame ---
    ax_l = axes[0]
    ax_l.set_title('Side View in TCP Frame', fontsize=11)
    ax_l.set_aspect('equal')
    ax_l.grid(True, alpha=0.3)

    # TCP 原点
    ax_l.plot(0, 0, 'ks', markersize=8)
    ax_l.annotate('TCP', (0, 0), textcoords="offset points", xytext=(8, 5), fontsize=10, fontweight='bold')

    # draw axes in YZ plane (horizontal=Z-forward, vertical=-Y=up)
    def draw_2d_frame(ax, R, t, label, color, length=0.04):
        # Y axis (down)
        ay = R[:, 1] * length
        ax.annotate('', xy=(t[2] + ay[2], -(t[1] + ay[1])),
                     xytext=(t[2], -t[1]),
                     arrowprops=dict(arrowstyle='->', color='green', lw=2))
        # Z axis (forward)
        az = R[:, 2] * length
        ax.annotate('', xy=(t[2] + az[2], -(t[1] + az[1])),
                     xytext=(t[2], -t[1]),
                     arrowprops=dict(arrowstyle='->', color='blue', lw=2))
        ax.plot(t[2], -t[1], 'o', color=color, markersize=8)
        ax.annotate(label, (t[2], -t[1]), textcoords="offset points",
                    xytext=(8, -12), fontsize=9, color=color, fontweight='bold')

    draw_2d_frame(ax_l, R_tcp, t_tcp, 'TCP', 'black')
    draw_2d_frame(ax_l, R_A_in_tcp, t_A_in_tcp, 'Fisheye(A)', 'orange')
    draw_2d_frame(ax_l, R_B_in_tcp, t_B_in_tcp, 'Pinhole(B)', 'purple')

    ax_l.set_xlabel('Z (forward) [m]')
    ax_l.set_ylabel('-Y (up) [m]')

    # --- right: transform chain explanation ---
    ax_r = axes[1]
    ax_r.axis('off')
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(0, 1)

    info_text = (
        "======= Transform Chain =======\n\n"
        "Convention: OpenCV (x-right, y-down, z-fwd)\n"
        "T_cam_tcp = TCP pose in cam frame\n"
        "  P_cam = R @ P_tcp + t\n\n"
        "T_cam_tcp_A (TCP in Fisheye):\n"
        f"  R_A = I (no rotation)\n"
        f"  t_A = [0, -79mm, -76mm]\n"
        f"  -> TCP is at y=-79mm(up), z=-76mm\n"
        f"     (behind) in fisheye frame\n"
        f"  -> Cam is 79mm ABOVE, 76mm FWD of TCP\n\n"
        "T_cam_tcp_B (TCP in Pinhole):\n"
        f"  R_B = Rot_x(+25.2 deg)\n"
        f"  t_B = [0, -54mm, -52mm]\n"
        f"  -> Pinhole is tilted 25.2 deg down\n"
        f"     relative to TCP\n\n"
        "======= Relative Transform =======\n\n"
        "R_rel = R_B @ R_A^T = Rot_x(+25.2 deg)\n"
        f"  Meaning: fisheye 3D points rotate\n"
        f"  +25.2 deg around X to reach pinhole\n\n"
        f"t_rel = t_B - R_B @ R_A^T @ t_A\n"
        f"  = [0, -14.9mm, +50.7mm]\n"
        f"  Baseline: {baseline_mm:.1f}mm\n\n"
        "==== Usage in convert.py ====\n\n"
        "Rotation-only mode (remap):\n"
        "  pinhole px -> K_inv -> 3D ray\n"
        "  -> R_rel^T rotate to fisheye\n"
        "  -> SEUCM project -> fisheye px\n\n"
        "Depth-aware mode (fwd warp):\n"
        "  fisheye px -> SEUCM unproject\n"
        "  -> x depth -> 3D point\n"
        "  -> R_rel@P + t_rel -> pinhole\n"
        "  -> pinhole project -> pinhole px"
    )
    ax_r.text(0.05, 0.95, info_text, fontsize=9.5, fontfamily='monospace',
              verticalalignment='top', transform=ax_r.transAxes,
              bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    out_path2 = os.path.join(script_dir, "coordinate_systems_detail.png")
    plt.savefig(out_path2, dpi=150, bbox_inches='tight')
    print(f"已保存: {out_path2}")

    # 打印总结
    print("\n" + "=" * 60)
    print("坐标系与变换总结")
    print("=" * 60)
    print(f"坐标系约定: OpenCV 相机坐标系 (x右, y下, z前)")
    print(f"T_cam_tcp 含义: TCP 在相机坐标系下的位姿 (TCP→cam)")
    print()
    print(f"Fisheye (A):")
    print(f"  R_A = I, t_A = {(t_A*1000).tolist()} mm")
    print(f"  → 相机在 TCP 上方 79mm、前方 76mm，朝向一致")
    print()
    print(f"Pinhole (B):")
    print(f"  R_B = Rot_x(+25.2°), t_B = {(np.round(t_B*1000, 1)).tolist()} mm")
    print(f"  → 相机相对 TCP 绕 X 轴向下俯仰 25.2°")
    print()
    print(f"相对变换 Fisheye → Pinhole:")
    print(f"  R_rel = R_B @ R_A^T = Rot_x(+25.2°)")
    print(f"  t_rel = {(np.round(t_rel*1000, 1)).tolist()} mm")
    print(f"  含义: 鱼眼帧的3D点, 绕X轴旋转+25.2°并平移后, 到达针孔帧")
    print(f"  旋转角度: {angle_deg:.2f}°")
    print(f"  基线长度: {baseline_mm:.1f} mm")
    print()

if __name__ == "__main__":
    main()
