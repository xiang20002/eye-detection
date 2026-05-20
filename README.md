# DualEyeTracker - 双眼追踪系统

基于EllSeg框架重构，支持双眼检测和低质量视频增强。

## 主要特性

1. **双眼检测**: 使用Google MediaPipe自动检测人脸并提取双眼区域
2. **低质量视频增强**: 针对几乎全黑的眼球视频进行图像增强，区分虹膜和瞳孔
3. **椭圆分割**: 采用EllSeg的神经网络进行瞳孔和虹膜的椭圆拟合
4. **多输入支持**: 支持图像、视频和摄像头实时流输入
5. **叠加显示模式**: 将分割结果直接叠加到原图的眼睛位置上

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### ui使用
```bash
python ui.py
```

### 处理单张图像
```bash
python main.py --input image.jpg --output results/
```

### 批量处理图像目录
```bash
python main.py --input images_folder/ --output results/
```

### 处理视频文件
```bash
python main.py --input video.mp4 --output results/
```

### 处理摄像头实时流
```bash
python main.py --camera 0 --output results/
```

### 眼睛检测模式

支持四种眼睛检测模式：

1. **双眼模式（默认）**: 同时检测和处理左右眼
```bash
python main.py --input video.mp4 --output results/
# 或明确指定
python main.py --input video.mp4 --dual-eye --output results/
```

2. **仅左眼模式**: 只检测和处理左眼
```bash
python main.py --input video.mp4 --left-eye --output results/
```

3. **仅右眼模式**: 只检测和处理右眼
```bash
python main.py --input video.mp4 --right-eye --output results/
```

4. **单眼近景模式**: 输入已是眼睛近景图像，整个图像作为眼睛区域处理
```bash
python main.py --input eye_closeup.jpg --single-eye --output results/
```

### 显示模式

默认使用**叠加模式**，将分割结果（虹膜和瞳孔的分割区域及椭圆）直接叠加到原图的眼睛位置上。

使用**仪表板模式**（分割结果显示在原图下方）：
```bash
python main.py --input video.mp4 --dashboard --output results/
```

### 参数说明

**输入选项：**
- `--input, -i`: 输入文件路径（图像、视频或图像目录）
- `--camera, -c`: 摄像头ID（与--input二选一）

**眼睛检测模式选项：**
- `--dual-eye`: 双眼检测模式（默认）
- `--left-eye`: 仅检测左眼
- `--right-eye`: 仅检测右眼
- `--single-eye`: 单眼近景模式（输入已是眼睛近景）

**输出选项：**
- `--output, -o`: 输出目录（默认: ./output）
- `--save-video`: 保存输出视频
- `--save-data`: 保存追踪数据
- `--no-save-video`: 不保存输出视频
- `--no-save-data`: 不保存追踪数据
- `--show-preview`: 显示实时预览

**模型选项：**
- `--weights, -w`: 模型权重文件路径

**处理选项：**
- `--enhance-mode`: 图像增强模式 (clahe/adaptive/gamma/combined/ir_optimized)
- `--smooth`: 启用椭圆平滑
- `--smooth-alpha`: 平滑系数 (0-1)，越大响应越快

**显示模式选项：**
- `--overlay`: 使用叠加模式（默认开启）- 分割结果直接叠加到原图眼睛位置
- `--dashboard`: 使用仪表板模式 - 分割结果显示在原图下方

**调试选项：**
- `--debug`: 启用调试模式

### 摄像头模式快捷键

- `q`: 退出
- `d`: 切换调试模式
- `o`: 切换叠加/仪表板模式
- `e`: 切换眼睛检测模式（双眼 → 仅左眼 → 仅右眼 → 双眼）

## 输出说明

### 叠加模式显示效果
- **绿色半透明区域**: 虹膜分割区域
- **黄色半透明区域**: 瞳孔分割区域
- **蓝色椭圆**: 虹膜椭圆拟合
- **红色椭圆**: 瞳孔椭圆拟合
- **红色圆点**: 瞳孔中心
- **绿色/蓝色边框**: 左眼/右眼检测框

### 输出文件
- `*_output.jpg`: 处理后的图像（图像模式）
- `output.mp4`: 处理后的视频（视频模式）
- `*_tracking_data.json`: 追踪数据（JSON格式）
- `tracking_data.npy`: 追踪数据（NumPy格式）
- `iris_crops/*_iris_crop.jpg`: 单眼模式下保存的虹膜裁取图
- `iris_crops/*_left_iris_crop.jpg`: 双眼/左眼模式下的左眼虹膜裁取图
- `iris_crops/*_right_iris_crop.jpg`: 双眼/右眼模式下的右眼虹膜裁取图

## 项目结构

```
DualEyeTracker/
├── main.py              # 主程序入口
├── config.py            # 配置文件
├── eye_detector.py      # MediaPipe双眼检测模块
├── ui.py                 #ui模块
├── image_enhancer.py    # 图像增强处理模块
├── ellipse_segmentor.py # 椭圆分割网络
├── utils.py             # 辅助函数
├── models/              # 网络模型定义
│   └── densenet.py
└── weights/             # 预训练权重
```

## 支持的图像格式

- JPG/JPEG
- PNG
- BMP
- TIFF/TIF
- WebP

## 许可证

本项目基于EllSeg开源项目修改，遵循原项目许可证。