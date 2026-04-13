# Fisheye → Pinhole 离线转换工具

将 SEUCM（Enhanced Unified Camera Model）鱼眼相机图像/视频转换为等效的针孔相机视角，支持纯旋转补偿和深度感知前向投影两种模式。

## 原理

采集端（fisheye）和部署端（pinhole）各有一套手眼标定 `T_cam_tcp`（TCP 在相机坐标系下的位姿）。通过以下公式计算两相机之间的相对变换：

```
R_rel = R_B @ R_A^T
t_rel = t_B - R_B @ R_A^T @ t_A
```

- **仅旋转模式（remap）**：只补偿 `R_rel`（相机朝向差异），生成查找表后用 `cv2.remap` 转换，速度快、无伪影
- **深度感知模式（forward warp）**：同时补偿 `R_rel` 和 `t_rel`（平移基线），需要逐像素深度，可能出现遮挡空洞

## 快速开始

### 依赖

```bash
pip install opencv-python numpy pyyaml
```

### 单张图像测试

```bash
# 仅旋转补偿
python convert.py --single path/to/fisheye.png --no-depth

# 深度感知（使用默认深度 0.1m）
python convert.py --single path/to/fisheye.png --use-depth

# 指定深度图
python convert.py --single path/to/fisheye.png --depth path/to/depth.png
```

### 单个视频转换

```bash
python convert.py --single path/to/video.mp4 --no-depth
```

### 批量转换

```bash
# 图像数据集（按 config.yaml 中 dataset 配置）
python convert.py
python convert.py --preview  # 预览模式，每个 episode 只处理第1张

# 视频数据集
python convert.py --video --input-dir /path/to/videos --output-dir /path/to/output
```

## 配置

所有参数在 `config.yaml` 中配置：

```yaml
fisheye:              # 鱼眼 SEUCM 内参
  alpha: 0.67481
  beta: 0.755646
  fx: 387.197
  ...

pinhole:              # 针孔内参（指向 OpenCV 标定文件）
  intrinsics_file: calibration/camera3_intrinsics.yaml

extrinsics:           # 手眼标定文件路径（自动计算 R_rel / t_rel）
  T_cam_tcp_A: calibration/T_cam_tcp_A.yaml   # 采集端 (fisheye)
  T_cam_tcp_B: calibration/T_cam_tcp_B.yaml   # 部署端 (pinhole)

depth:                # 深度模式配置
  enabled: true
  default_depth: 0.1  # 无深度图时的默认深度 (m)
```

命令行参数可覆盖配置文件：

| 参数 | 说明 |
|------|------|
| `--no-depth` | 强制仅旋转模式 |
| `--use-depth` | 强制深度感知模式 |
| `--pinhole-intrinsics FILE` | 用指定标定文件覆盖针孔内参 |

## 坐标系约定

- OpenCV 相机坐标系：X 右、Y 下、Z 前
- `T_cam_tcp` 含义：TCP 在相机坐标系下的位姿（即 `P_cam = R @ P_tcp + t`）
- 运行 `python visualize_coords.py` 可生成坐标系示意图

## 文件结构

```
├── convert.py                  # 主转换脚本
├── config.yaml                 # 配置文件
├── calibration/
│   ├── T_cam_tcp_A.yaml        # 鱼眼端手眼标定
│   ├── T_cam_tcp_B.yaml        # 针孔端手眼标定
│   └── camera3_intrinsics.yaml # 针孔相机内参 (OpenCV 格式)
├── calibrate_charuco.py        # ChArUco 板标定脚本
├── calibrate_pinhole.py        # 针孔相机标定脚本
├── visualize_coords.py         # 坐标系可视化
└── README.md
```
