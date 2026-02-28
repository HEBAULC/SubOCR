# SubOCR

[English](#english) | [中文](#中文)

---

## English

### What is SubOCR?

SubOCR is a hardcoded subtitle extraction engine derived from SubtitleOCR (望言OCR). It extracts burned-in subtitles from video files and outputs them in SRT format. **macOS only** — relies on Apple CoreML and Neural Engine for high-performance inference.

### Features

- **Multi-language Support**: Chinese (zh), English (en), Japanese (ja), Korean (ko)
- **Automatic Language Detection**: Pre-detection automatically identifies the actual language for each subtitle region
- **High Performance**: Utilizes Apple Neural Engine for fast inference on Apple Silicon Macs
- **Simple API**: Supports both command-line interface and Python API
- **SRT Output**: Standard SRT subtitle format for broad compatibility

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/SubOCR.git
cd SubOCR

# Run directly (Python 3 required)
python subocr.py -v video.mp4 -o output.srt -l zh
```

### Usage

#### Command Line

```bash
python subocr.py -v video.mp4 -o output.srt -l zh -f 10 -d 300
```

**Parameters:**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `-v` | Path to input video file | Required |
| `-o` | Path to output SRT file | Required |
| `-l` | Default language (zh/en/ja/ko) | `zh` |
| `-f` | Sampling FPS (frames per second) | `10` |
| `-d` | Minimum subtitle duration (milliseconds) | `300` |
| `-r` | Resources directory path | `alg-resources` |
| `--lib` | Dynamic library path | `libsubocr_full.dylib` |

#### Python API

```python
from subocr import SubOCR

with SubOCR("alg-resources") as engine:
    srt = engine.extract("video.mp4", lang="zh")
    print(srt)
```

### Project Structure

```
SubOCR/
├── subocr.py                 # Main Python entry point (ctypes wrapper, SRT formatter, CLI)
├── libsubocr_full.dylib      # Pre-built dynamic library (all dependencies statically linked)
├── alg-resources/            # Runtime resources
│   ├── models/               # CoreML models
│   │   ├── det_v3_960.mlmodelc    # Text region detection (960×768)
│   │   ├── lang_cls.mlmodelc      # Language classification (512×48)
│   │   └── rec_v3_*.mlmodelc      # Per-language recognition (960×48)
│   └── keys/                 # Language dictionary files
│       ├── keys_zh.txt
│       ├── keys_en.txt
│       ├── keys_ja.txt
│       └── keys_ko.txt
├── cxx-libs/                 # C++ source code and libraries
│   ├── subocr-alg/           # Core OCR algorithm
│   │   ├── libsubocr.a       # Core OCR pipeline (C/C++)
│   │   ├── infer.mm          # CoreML inference layer (Objective-C++)
│   │   ├── interface.h       # C API header
│   │   └── keys/             # Source dictionary files
│   ├── ffmpeg/               # FFmpeg static libraries
│   └── opencv/               # OpenCV static libraries
└── models/                   # Additional CoreML models
```

### Advantages

1. **Native Apple Performance**: Leverages CoreML and Apple Neural Engine for GPU-accelerated inference
2. **All-in-One Package**: Pre-compiled dylib with all dependencies bundled — no complex build process
3. **Flexible Sampling**: Configurable frame sampling rate to balance speed and accuracy
4. **Automatic Language Detection**: Smart pre-detection identifies subtitle languages automatically
5. **Incremental Results**: C API provides incremental subtitle results for real-time processing

### Open Source Projects Used

SubOCR is built upon the following open source projects:

- **[SubtitleOCR](https://github.com/YaoFANGUK/SubtitleOCR)**: Original project from which SubOCR is derived
- **[OpenCV](https://opencv.org/)**: Image processing and computer vision library
- **[FFmpeg](https://ffmpeg.org/)**: Video decoding and multimedia framework
- **[Apple CoreML](https://developer.apple.com/documentation/coreml)**: Machine learning framework for Apple platforms

### License

This project is licensed under **AGPLv3** (GNU Affero General Public License v3.0).

#### Commercial Use and Secondary Development

- ✅ **Commercial use**: Allowed
- ✅ **Modification**: Allowed
- ✅ **Distribution**: Allowed
- ✅ **Private use**: Allowed
- ❌ **No warranty**: Provided as-is
- ⚠️ **Copyleft**: If you distribute modified versions, you must also distribute the source code under AGPLv3

For detailed license terms, please see [LICENSE](LICENSE) or visit: https://www.gnu.org/licenses/agpl-3.0.html

---

## 中文

### 什么是 SubOCR？

SubOCR 是从 SubtitleOCR（望言OCR）中提取的硬字幕提取引擎，用于从视频文件中识别烧录字幕并输出 SRT 格式。**仅支持 macOS** — 依赖 Apple CoreML 和 Neural Engine 进行高性能推理。

### 功能特性

- **多语言支持**：中文 (zh)、英文 (en)、日文 (ja)、韩文 (ko)
- **自动语言检测**：预检测自动识别每个字幕区域的实际语言
- **高性能**：利用 Apple Neural Engine 在 Apple Silicon Mac 上实现快速推理
- **简单易用**：同时支持命令行界面和 Python API
- **标准输出**：输出标准 SRT 字幕格式，兼容性广泛

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/SubOCR.git
cd SubOCR

# 直接运行（需要 Python 3）
python subocr.py -v video.mp4 -o output.srt -l zh
```

### 使用方法

#### 命令行

```bash
python subocr.py -v video.mp4 -o output.srt -l zh -f 10 -d 300
```

**参数说明：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-v` | 输入视频文件路径 | 必填 |
| `-o` | 输出 SRT 文件路径 | 必填 |
| `-l` | 默认语言 (zh/en/ja/ko) | `zh` |
| `-f` | 采样帧率（每秒帧数） | `10` |
| `-d` | 最小字幕持续时间（毫秒） | `300` |
| `-r` | 资源目录路径 | `alg-resources` |
| `--lib` | 动态库路径 | `libsubocr_full.dylib` |

#### Python API

```python
from subocr import SubOCR

with SubOCR("alg-resources") as engine:
    srt = engine.extract("video.mp4", lang="zh")
    print(srt)
```

### 项目结构

```
SubOCR/
├── subocr.py                 # Python 主入口（ctypes 封装、SRT 格式化、CLI）
├── libsubocr_full.dylib      # 预编译动态库（所有依赖静态链接）
├── alg-resources/            # 运行时资源
│   ├── models/               # CoreML 模型
│   │   ├── det_v3_960.mlmodelc    # 文本区域检测（960×768）
│   │   ├── lang_cls.mlmodelc      # 语言分类（512×48）
│   │   └── rec_v3_*.mlmodelc      # 按语言识别（960×48）
│   └── keys/                 # 语言字典文件
│       ├── keys_zh.txt
│       ├── keys_en.txt
│       ├── keys_ja.txt
│       └── keys_ko.txt
├── cxx-libs/                 # C++ 源代码和库
│   ├── subocr-alg/           # 核心 OCR 算法
│   │   ├── libsubocr.a       # 核心 OCR 流水线（C/C++）
│   │   ├── infer.mm          # CoreML 推理层（Objective-C++）
│   │   ├── interface.h       # C API 头文件
│   │   └── keys/             # 源字典文件
│   ├── ffmpeg/               # FFmpeg 静态库
│   └── opencv/               # OpenCV 静态库
└── models/                   # 额外的 CoreML 模型
```

### 项目优势

1. **原生 Apple 性能**：利用 CoreML 和 Apple Neural Engine 实现 GPU 加速推理
2. **一体化打包**：预编译的 dylib 包含所有依赖，无需复杂的构建过程
3. **灵活采样**：可配置帧采样率，平衡速度和精度
4. **自动语言检测**：智能预检测自动识别字幕语言
5. **增量结果**：C API 提供增量字幕结果，支持实时处理

### 使用的开源项目

SubOCR 基于以下开源项目构建：

- **[SubtitleOCR](https://github.com/YaoFANGUK/SubtitleOCR)**: SubOCR 的原始项目
- **[OpenCV](https://opencv.org/)**: 图像处理和计算机视觉库
- **[FFmpeg](https://ffmpeg.org/)**: 视频解码和多媒体框架
- **[Apple CoreML](https://developer.apple.com/documentation/coreml)**: Apple 平台机器学习框架

### 开源许可证

本项目采用 **AGPLv3**（GNU Affero General Public License v3.0）许可证。

#### 商业使用与二次开发

- ✅ **商业使用**：允许
- ✅ **修改**：允许
- ✅ **分发**：允许
- ✅ **私用**：允许
- ❌ **无担保**：按原样提供
- ⚠️ **Copyleft**：如果您分发修改后的版本，必须同样以 AGPLv3 许可证开源源代码

详细许可证条款请参见 [LICENSE](LICENSE) 文件或访问：https://www.gnu.org/licenses/agpl-3.0.html
