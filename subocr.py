"""
SubOCR Python Binding - 通过 ctypes 调用 libsubocr_full.dylib
用于从视频中提取硬编码字幕，输出 SRT 格式。

用法:
    import subocr
    engine = subocr.SubOCR("/path/to/alg-resources")
    srt = engine.extract("video.mp4", lang="zh")
    print(srt)

命令行:
    python subocr.py -v video.mp4 -o output.srt -l zh
    python subocr.py -v /path/to/folder -l zh          # 批量处理文件夹
"""

import ctypes
import ctypes.util
import os
import sys
import time
import argparse
from pathlib import Path

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm",
    ".m4v", ".mpg", ".mpeg", ".ts", ".rmvb", ".rm", ".3gp",
}

# ============================================================
# C 结构体定义 (对应 interface.h)
# ============================================================

class SubtitleAnchor(ctypes.Structure):
    _fields_ = [
        ("center_x", ctypes.c_int),
        ("center_y", ctypes.c_int),
        ("height", ctypes.c_int),
        ("lang", ctypes.c_uint),
        ("is_primary", ctypes.c_int),
        ("avg_width", ctypes.c_int),
        ("min_width", ctypes.c_int),
        ("mid_width", ctypes.c_int),
        ("max_width", ctypes.c_int),
    ]

class SubtitleAnchorArray(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("data", ctypes.POINTER(SubtitleAnchor)),
    ]

class CharArray(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("data", ctypes.POINTER(ctypes.c_char)),
    ]

CString = CharArray

class CStringArray(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("data", ctypes.POINTER(CString)),
    ]

class Subtitle(ctypes.Structure):
    _fields_ = [
        ("start_us", ctypes.c_int64),
        ("end_us", ctypes.c_int64),
        ("cstringArray", CStringArray),
    ]

class SubtitleArray(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("data", ctypes.POINTER(Subtitle)),
    ]

class SubocrProgress(ctypes.Structure):
    _fields_ = [
        ("is_finished", ctypes.c_int),
        ("start_us", ctypes.c_int64),
        ("current_us", ctypes.c_int64),
        ("duration_us", ctypes.c_int64),
        ("speed_up", ctypes.c_double),
    ]

# 语言常量
LANG_ZH = 0
LANG_EN = 1
LANG_JA = 2
LANG_KO = 3

LANG_MAP = {
    "zh": LANG_ZH, "chinese": LANG_ZH,
    "en": LANG_EN, "english": LANG_EN,
    "ja": LANG_JA, "japanese": LANG_JA,
    "ko": LANG_KO, "korean": LANG_KO,
}

# ============================================================
# SRT 格式化 (移植自 srt.rs)
# ============================================================

def _format_srt_time(ms: int) -> str:
    if ms < 0:
        return "00:00:00,000"
    hours = ms // 3600000
    minutes = (ms % 3600000) // 60000
    seconds = (ms % 60000) // 1000
    millis = ms % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"

def format_srt(subtitles: list) -> str:
    output = []
    idx = 0
    for start_ms, end_ms, text_lines in subtitles:
        if not text_lines or end_ms < start_ms:
            continue
        idx += 1
        output.append(str(idx))
        output.append(f"{_format_srt_time(start_ms)} --> {_format_srt_time(end_ms)}")
        for line in text_lines:
            output.append(line)
        output.append("")
    return "\n".join(output) + "\n" if output else ""

# ============================================================
# 核心封装类
# ============================================================

class SubOCR:
    def __init__(self, resources_path: str, lib_path: str = None):
        """
        初始化 SubOCR 引擎。

        Args:
            resources_path: alg-resources 目录路径（包含 models/ 和 keys/）
            lib_path: libsubocr_full.dylib 路径，默认在同目录下查找
        """
        if lib_path is None:
            lib_path = os.path.join(os.path.dirname(__file__), "libsubocr_full.dylib")

        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"找不到动态库: {lib_path}")

        self._lib = ctypes.cdll.LoadLibrary(lib_path)
        self._setup_functions()
        self._ctx = None
        self._resources_path = os.path.abspath(resources_path)

    def _setup_functions(self):
        lib = self._lib

        # subocr_init(pathResources) -> SubocrContext*
        lib.subocr_init.argtypes = [ctypes.c_char_p]
        lib.subocr_init.restype = ctypes.c_void_p

        # subocr_deinit(ctx)
        lib.subocr_deinit.argtypes = [ctypes.c_void_p]
        lib.subocr_deinit.restype = None

        # subocr_start_predet(ctx, videoPath, maxSec, defaultLang) -> int
        lib.subocr_start_predet.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64, ctypes.c_uint
        ]
        lib.subocr_start_predet.restype = ctypes.c_int

        # subocr_query_progress(ctx) -> SubocrProgress
        lib.subocr_query_progress.argtypes = [ctypes.c_void_p]
        lib.subocr_query_progress.restype = SubocrProgress

        # subocr_query_anchors(ctx) -> SubtitleAnchorArray
        lib.subocr_query_anchors.argtypes = [ctypes.c_void_p]
        lib.subocr_query_anchors.restype = SubtitleAnchorArray

        # subocr_start_pipeline(ctx, videoPath, fps, anchors, minSubtitleUs) -> int
        lib.subocr_start_pipeline.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
            SubtitleAnchorArray, ctypes.c_int64
        ]
        lib.subocr_start_pipeline.restype = ctypes.c_int

        # subocr_query_new_subtitles(ctx) -> SubtitleArray
        lib.subocr_query_new_subtitles.argtypes = [ctypes.c_void_p]
        lib.subocr_query_new_subtitles.restype = SubtitleArray

        # subocr_stop_all(ctx)
        lib.subocr_stop_all.argtypes = [ctypes.c_void_p]
        lib.subocr_stop_all.restype = None

        # SubtitleAnchorArrayFree
        lib.SubtitleAnchorArrayFree.argtypes = [SubtitleAnchorArray]
        lib.SubtitleAnchorArrayFree.restype = None

        # SubtitleArrayFree
        lib.SubtitleArrayFree.argtypes = [SubtitleArray]
        lib.SubtitleArrayFree.restype = None

        # CStringArrayFree
        lib.CStringArrayFree.argtypes = [CStringArray]
        lib.CStringArrayFree.restype = None

    def init(self):
        """初始化 OCR 上下文"""
        if self._ctx is not None:
            self.deinit()
        path_bytes = self._resources_path.encode("utf-8")
        self._ctx = self._lib.subocr_init(path_bytes)
        if not self._ctx:
            raise RuntimeError("SubOCR 初始化失败，请检查 resources 路径")

    def deinit(self):
        """释放 OCR 上下文"""
        if self._ctx:
            self._lib.subocr_deinit(self._ctx)
            self._ctx = None

    def _ensure_ctx(self):
        if not self._ctx:
            self.init()

    def extract_raw(
        self,
        video_path: str,
        lang: str = "zh",
        fps: int = 10,
        min_duration_ms: int = 300,
        predet_sec: int = 30,
        progress_callback=None,
    ) -> tuple:
        """
        从视频提取字幕，返回 (subtitles, num_anchors)。

        subtitles: [(start_ms, end_ms, [line1, line2, ...]), ...]
        num_anchors: 检测到的字幕锚点数量（>1 表示双语）
        """
        self._ensure_ctx()

        video_path = os.path.abspath(video_path)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        video_bytes = video_path.encode("utf-8")
        lang_code = LANG_MAP.get(lang.lower(), LANG_EN)

        # 1. 预检测
        ret = self._lib.subocr_start_predet(
            self._ctx, video_bytes, predet_sec, lang_code
        )
        self._wait_finished(progress_callback, "预检测")

        # 2. 获取锚点
        anchors = self._lib.subocr_query_anchors(self._ctx)
        if anchors.size == 0:
            raise RuntimeError("未检测到字幕区域")
        num_anchors = anchors.size

        # 3. 启动 pipeline
        min_subtitle_us = min_duration_ms * 1000
        ret = self._lib.subocr_start_pipeline(
            self._ctx, video_bytes, fps, anchors, min_subtitle_us
        )
        # 4. 轮询等待完成，同时持续收集字幕
        subtitles = []
        while True:
            subtitle_array = self._lib.subocr_query_new_subtitles(self._ctx)
            if subtitle_array.size > 0:
                subtitles.extend(self._parse_subtitles(subtitle_array))
            self._lib.SubtitleArrayFree(subtitle_array)

            progress = self._lib.subocr_query_progress(self._ctx)
            if progress.is_finished != 0:
                subtitle_array = self._lib.subocr_query_new_subtitles(self._ctx)
                if subtitle_array.size > 0:
                    subtitles.extend(self._parse_subtitles(subtitle_array))
                self._lib.SubtitleArrayFree(subtitle_array)
                break
            if progress_callback:
                progress_callback(
                    progress.current_us,
                    progress.duration_us,
                    progress.speed_up,
                )
            time.sleep(0.1)

        return subtitles, num_anchors

    def extract(
        self,
        video_path: str,
        lang: str = "zh",
        fps: int = 10,
        min_duration_ms: int = 300,
        predet_sec: int = 30,
        progress_callback=None,
    ) -> str:
        """从视频提取字幕，返回 SRT 格式字符串。"""
        subtitles, _ = self.extract_raw(
            video_path, lang, fps, min_duration_ms, predet_sec, progress_callback
        )
        return format_srt(subtitles)

    def _wait_finished(self, callback, stage: str):
        """轮询等待任务完成"""
        while True:
            progress = self._lib.subocr_query_progress(self._ctx)
            if progress.is_finished != 0:
                break
            if callback:
                callback(
                    progress.current_us,
                    progress.duration_us,
                    progress.speed_up,
                )
            time.sleep(0.1)

    def _parse_subtitles(self, arr: SubtitleArray) -> list:
        """将 C SubtitleArray 转为 Python list"""
        result = []
        for i in range(arr.size):
            sub = arr.data[i]
            text_lines = []
            cstr_arr = sub.cstringArray
            for j in range(cstr_arr.size):
                cstr = cstr_arr.data[j]
                if cstr.data and cstr.size > 0:
                    raw = ctypes.string_at(cstr.data, cstr.size)
                    # 去掉末尾 \0
                    text = raw.rstrip(b"\x00").decode("utf-8", errors="replace")
                    if text:
                        text_lines.append(text)
            if text_lines:
                start_ms = sub.start_us // 1000
                end_ms = sub.end_us // 1000
                result.append((start_ms, end_ms, text_lines))
        return result

    def stop(self):
        """停止当前处理"""
        if self._ctx:
            self._lib.subocr_stop_all(self._ctx)

    def __enter__(self):
        self.init()
        return self

    def __exit__(self, *args):
        self.deinit()

    def __del__(self):
        self.deinit()


# ============================================================
# 命令行入口
# ============================================================

def _find_videos(path: str) -> list:
    """如果 path 是文件夹，递归扫描所有视频文件（按路径排序）；否则返回 [path]。"""
    if os.path.isdir(path):
        videos = []
        for root, _dirs, files in os.walk(path):
            for f in files:
                if os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS:
                    videos.append(os.path.join(root, f))
        videos.sort()
        return videos
    return [path]


def main():
    parser = argparse.ArgumentParser(description="SubOCR - 视频硬字幕提取")
    parser.add_argument("-v", "--video", required=True,
                        help="视频文件路径，或包含视频的文件夹路径")
    parser.add_argument("-o", "--output", default=None,
                        help="输出 SRT 文件路径（单文件模式）或输出目录（文件夹模式，默认与视频同目录）")
    parser.add_argument("-l", "--lang", default="zh", choices=["zh", "en", "ja", "ko"],
                        help="字幕语言 (默认: zh)")
    parser.add_argument("-f", "--fps", type=int, default=10, help="采样帧率 (默认: 10)")
    parser.add_argument("-d", "--min-duration", type=int, default=300,
                        help="最小字幕持续时间ms (默认: 300)")
    parser.add_argument("-r", "--resources", default=None,
                        help="alg-resources 路径 (默认: 同目录下 alg-resources)")
    parser.add_argument("--lib", default=None, help="libsubocr_full.dylib 路径")
    args = parser.parse_args()

    resources = args.resources
    if resources is None:
        resources = os.path.join(os.path.dirname(__file__), "alg-resources")

    videos = _find_videos(args.video)
    if not videos:
        print("未找到视频文件", file=sys.stderr)
        sys.exit(1)

    is_batch = os.path.isdir(args.video)

    def on_progress(current_us, duration_us, speed_up):
        if duration_us > 0:
            pct = current_us / duration_us * 100
            print(f"\r  进度: {pct:.1f}%  速度: {speed_up:.1f}x", end="", flush=True)

    try:
        with SubOCR(resources, lib_path=args.lib) as engine:
            succeeded = 0
            failed = []

            for idx, video_path in enumerate(videos, 1):
                # 确定输出路径
                if is_batch:
                    srt_name = os.path.splitext(os.path.basename(video_path))[0] + ".srt"
                    if args.output:
                        # 保持相对目录结构
                        rel = os.path.relpath(os.path.dirname(video_path), args.video)
                        out_dir = os.path.join(args.output, rel)
                        os.makedirs(out_dir, exist_ok=True)
                    else:
                        out_dir = os.path.dirname(video_path)
                    out_path = os.path.join(out_dir, srt_name)
                else:
                    out_path = args.output if args.output else "output.srt"

                prefix = f"[{idx}/{len(videos)}] " if is_batch else ""
                print(f"{prefix}正在处理: {os.path.basename(video_path)}")
                print(f"  语言: {args.lang}, 帧率: {args.fps}fps")

                try:
                    subtitles, num_anchors = engine.extract_raw(
                        video_path,
                        lang=args.lang,
                        fps=args.fps,
                        min_duration_ms=args.min_duration,
                        progress_callback=on_progress,
                    )
                    print()

                    # 写入完整 SRT（双语或单语）
                    srt = format_srt(subtitles)
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write(srt)
                    print(f"  已保存: {out_path}")

                    # 双语字幕：按行拆分，输出单语 SRT
                    if num_anchors >= 2:
                        base, ext = os.path.splitext(out_path)
                        lang1 = [(s, e, [lines[0]]) for s, e, lines in subtitles if len(lines) >= 2]
                        lang2 = [(s, e, [lines[1]]) for s, e, lines in subtitles if len(lines) >= 2]

                        # 检测每组的语言（取前几条判断是否含中文）
                        def _has_cjk(text):
                            return any('\u4e00' <= c <= '\u9fff' for c in text)

                        sample1 = "".join(lines[0] for _, _, lines in lang1[:5])
                        sample2 = "".join(lines[0] for _, _, lines in lang2[:5])

                        if _has_cjk(sample1):
                            zh_subs, other_subs = lang1, lang2
                        else:
                            zh_subs, other_subs = lang2, lang1

                        # 另一语言的后缀用 -l 参数或自动检测
                        other_suffix = args.lang if not _has_cjk(sample1 if lang1 == other_subs else sample2) else "en"

                        zh_path = f"{base}_zh{ext}"
                        other_path = f"{base}_{other_suffix}{ext}"

                        with open(zh_path, "w", encoding="utf-8") as f:
                            f.write(format_srt(zh_subs))
                        print(f"  已保存: {zh_path}")

                        with open(other_path, "w", encoding="utf-8") as f:
                            f.write(format_srt(other_subs))
                        print(f"  已保存: {other_path}")

                    succeeded += 1

                except Exception as e:
                    print(f"\n  失败: {e}", file=sys.stderr)
                    failed.append((os.path.basename(video_path), str(e)))

            if is_batch:
                print(f"\n完成: {succeeded}/{len(videos)} 个视频处理成功")
                if failed:
                    print("失败列表:")
                    for name, err in failed:
                        print(f"  {name}: {err}")

    except Exception as e:
        print(f"\n错误: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
