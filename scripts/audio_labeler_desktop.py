import csv
import os
import sys
import time
import wave
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Dict, List, Optional

import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

try:
    import simpleaudio as sa
except ImportError:  # pragma: no cover
    sa = None


LABELS: List[Dict[str, str]] = [
    {"key": "nasal_vowel_error", "title": "1.1 鼻化元音错误", "group": "accuracy"},
    {"key": "r_error", "title": "1.2 小舌音替代 / r error", "group": "accuracy"},
    {"key": "devoicing_of_voiced_consonants", "title": "1.3 浊辅音清化", "group": "accuracy"},
    {"key": "mispronunciation", "title": "1.4 发音错误", "group": "accuracy"},
    {"key": "liaison_enchainement_error", "title": "2.1 联诵与连音错误", "group": "fluency_order"},
    {"key": "final_consonant_omission", "title": "2.2 词尾辅音弱化/脱落", "group": "fluency_order"},
    {"key": "omission", "title": "2.3 漏读", "group": "fluency_order"},
    {"key": "substitution", "title": "2.4 替换成别的词", "group": "fluency_order"},
    {"key": "long_pause", "title": "3.1 明显长停顿", "group": "smoothness"},
    {"key": "repetition", "title": "3.2 自我修正与重复", "group": "smoothness"},
]

GROUPS: List[Dict[str, str]] = [
    {"key": "accuracy", "title": "1 读的准不准", "score_key": "accuracy_score"},
    {"key": "fluency_order", "title": "2 读的顺不顺", "score_key": "fluency_order_score"},
    {"key": "smoothness", "title": "3 读的流畅程度", "score_key": "smoothness_score"},
]


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_DIR = get_app_dir()
DEFAULT_DATA_ROOT = APP_DIR / "data"
DEFAULT_OUTPUT_STEM = "annotations"
SAMPLE_GROUP_1 = APP_DIR / "sample_group_1.csv"
SAMPLE_GROUP_2 = APP_DIR / "sample_group_2.csv"


def read_text_if_exists(path: Path) -> str:
    if not path.exists():
        return ""
    for encoding in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return path.read_text(encoding=encoding).strip()
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def load_reference_text(audio_path: Path) -> str:
    same_name_txt = audio_path.with_suffix(".txt")
    if same_name_txt.exists():
        return read_text_if_exists(same_name_txt)

    folder_name_txt = audio_path.parent / f"{audio_path.parent.name}.txt"
    if folder_name_txt.exists():
        return read_text_if_exists(folder_name_txt)

    reference_candidates = sorted(audio_path.parent.glob("*_reference.txt"))
    if reference_candidates:
        return read_text_if_exists(reference_candidates[0])

    txt_files = sorted(audio_path.parent.glob("*.txt"))
    if len(txt_files) == 1:
        return read_text_if_exists(txt_files[0])
    return ""


def build_record_from_audio_path(audio_path: Path) -> Dict[str, str]:
    rel_audio_path = str(audio_path.relative_to(APP_DIR))
    record = {
        "audio_path": rel_audio_path,
        "audio_abspath": str(audio_path),
        "score": "",
        "segment_text": read_text_if_exists(audio_path.with_suffix(".txt")),
        "reference_text": load_reference_text(audio_path),
    }
    return record


def read_dataset(data_root: Path) -> List[Dict[str, str]]:
    if not data_root.exists():
        raise ValueError(f"未找到数据目录: {data_root}")
    records = [build_record_from_audio_path(audio_path) for audio_path in sorted(data_root.rglob("*.wav"))]
    return records


def resolve_audio_path(audio_path_value: str, data_root: Path) -> Optional[Path]:
    candidate = APP_DIR / Path(audio_path_value)
    if candidate.exists():
        return candidate

    candidate = data_root / Path(audio_path_value)
    if candidate.exists():
        return candidate

    basename_matches = list(data_root.rglob(Path(audio_path_value).name))
    if basename_matches:
        return sorted(basename_matches, key=lambda p: str(p))[0]
    return None


def read_manifest(manifest_path: Path, data_root: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "audio_path" not in (reader.fieldnames or []):
            raise ValueError("清单文件必须包含 audio_path 列。")
        for row in reader:
            audio_path_value = str(row.get("audio_path", "")).strip()
            if not audio_path_value:
                continue
            audio_path = resolve_audio_path(audio_path_value, data_root)
            if audio_path is None:
                continue
            record = build_record_from_audio_path(audio_path)
            for key, value in row.items():
                if key not in record:
                    record[key] = "" if value is None else str(value)
            records.append(record)
    return records


def annotation_fieldnames() -> List[str]:
    fieldnames = ["audio_path"]
    fieldnames.extend(group["score_key"] for group in GROUPS)
    fieldnames.extend(label["key"] for label in LABELS)
    fieldnames.append("updated_at")
    return fieldnames


def load_annotations(output_path: Path) -> Dict[str, Dict[str, str]]:
    if not output_path.exists():
        return {}

    with output_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        annotations = {}
        for row in reader:
            audio_path = str(row.get("audio_path", "")).strip()
            if audio_path:
                annotations[audio_path] = row
        return annotations


def write_annotations(output_path: Path, rows_by_audio: Dict[str, Dict[str, str]]) -> None:
    fieldnames = annotation_fieldnames()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for audio_path in sorted(rows_by_audio.keys()):
            row = rows_by_audio[audio_path]
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_annotations_excel_compatible(output_path: Path, rows_by_audio: Dict[str, Dict[str, str]]) -> None:
    fieldnames = annotation_fieldnames()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "<html>",
        "<head>",
        '<meta http-equiv="Content-Type" content="text/html; charset=utf-8" />',
        "</head>",
        "<body>",
        '<table border="1">',
        "<tr>",
    ]
    for name in fieldnames:
        lines.append(f"<th>{escape(name)}</th>")
    lines.append("</tr>")

    for audio_path in sorted(rows_by_audio.keys()):
        row = rows_by_audio[audio_path]
        lines.append("<tr>")
        for key in fieldnames:
            lines.append(f"<td>{escape(str(row.get(key, '')))}</td>")
        lines.append("</tr>")

    lines.extend(["</table>", "</body>", "</html>"])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(seconds)
    minutes = total // 60
    remain = total % 60
    return f"{minutes:02d}:{remain:02d}"


class SimpleWavePlayer:
    def __init__(self) -> None:
        self.play_obj = None
        self.audio_path: Optional[Path] = None
        self.raw_bytes: bytes = b""
        self.channels = 1
        self.sample_width = 2
        self.sample_rate = 16000
        self.frame_count = 0
        self.frame_size = 2
        self.duration = 0.0
        self.start_offset_sec = 0.0
        self.start_wall_time = 0.0
        self.last_position_sec = 0.0

    def available(self) -> bool:
        return sa is not None

    def load(self, audio_path: Path) -> None:
        if self.audio_path == audio_path:
            return
        self.stop()
        with wave.open(str(audio_path), "rb") as wf:
            self.channels = wf.getnchannels()
            self.sample_width = wf.getsampwidth()
            self.sample_rate = wf.getframerate()
            self.frame_count = wf.getnframes()
            self.raw_bytes = wf.readframes(self.frame_count)
        self.frame_size = self.channels * self.sample_width
        self.duration = self.frame_count / float(self.sample_rate) if self.sample_rate else 0.0
        self.audio_path = audio_path
        self.start_offset_sec = 0.0
        self.start_wall_time = 0.0
        self.last_position_sec = 0.0

    def play(self, audio_path: Path, start_sec: float = 0.0) -> None:
        if sa is None:
            raise RuntimeError("simpleaudio 不可用，无法播放或拖动音频。")
        self.load(audio_path)
        start_sec = max(0.0, min(float(start_sec), self.duration))
        self.stop(keep_position=False)
        start_frame = int(start_sec * self.sample_rate)
        start_byte = start_frame * self.frame_size
        chunk = self.raw_bytes[start_byte:]
        self.play_obj = sa.play_buffer(chunk, self.channels, self.sample_width, self.sample_rate)
        self.start_offset_sec = start_sec
        self.start_wall_time = time.time()
        self.last_position_sec = start_sec

    def current_position(self) -> float:
        if self.play_obj is not None and self.play_obj.is_playing():
            pos = self.start_offset_sec + (time.time() - self.start_wall_time)
            self.last_position_sec = min(pos, self.duration)
        return min(self.last_position_sec, self.duration)

    def is_playing(self) -> bool:
        return self.play_obj is not None and self.play_obj.is_playing()

    def stop(self, keep_position: bool = True) -> None:
        if keep_position:
            self.last_position_sec = self.current_position()
        else:
            self.last_position_sec = 0.0
        if self.play_obj is not None:
            self.play_obj.stop()
            self.play_obj = None


class LabelerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("法语音频标注工具")
        self.root.geometry("1450x920")

        self.data_root = DEFAULT_DATA_ROOT
        self.current_manifest_path: Optional[Path] = SAMPLE_GROUP_1
        self.output_csv_path = APP_DIR / "sample_group_1_annotations.csv"
        self.output_xls_path = APP_DIR / "sample_group_1_annotations.xls"
        self.records = self.load_fixed_group(SAMPLE_GROUP_1)
        self.annotations = load_annotations(self.output_csv_path)
        self.current_index = 0

        if not self.records:
            raise RuntimeError("没有读取到可标注音频，请确认 sample_group_1.csv、sample_group_2.csv 和 data 文件夹都在同一目录。")

        self.player = SimpleWavePlayer()
        self.dragging_progress = False

        self.audio_path_var = tk.StringVar()
        self.score_var = tk.StringVar()
        self.progress_var = tk.StringVar()
        self.status_var = tk.StringVar()
        self.dataset_var = tk.StringVar(value="当前清单: sample_group_1.csv")
        self.time_var = tk.StringVar(value="00:00 / 00:00")
        self.score_vars = {group["score_key"]: tk.StringVar(value="0") for group in GROUPS}
        self.checkbox_vars = {label["key"]: tk.IntVar(value=0) for label in LABELS}
        self.progress_scale_var = tk.DoubleVar(value=0.0)

        self.build_ui()
        self.refresh_view()
        self.update_progress_ui()

    def build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        top = ttk.Frame(self.root, padding=12)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(2, weight=1)

        ttk.Label(top, textvariable=self.dataset_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Button(top, text="抽样清单 1", command=lambda: self.switch_group(SAMPLE_GROUP_1)).grid(row=0, column=2, sticky="e", padx=(8, 0))
        ttk.Button(top, text="抽样清单 2", command=lambda: self.switch_group(SAMPLE_GROUP_2)).grid(row=0, column=3, sticky="e", padx=(8, 0))

        ttk.Label(top, text="音频路径:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(top, textvariable=self.audio_path_var, width=120, state="readonly").grid(
            row=1, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=(8, 0)
        )

        ttk.Label(top, text="旧 score:").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(top, textvariable=self.score_var, width=12, state="readonly").grid(
            row=2, column=1, sticky="w", padx=(8, 0), pady=(8, 0)
        )
        ttk.Label(top, textvariable=self.progress_var).grid(row=2, column=2, sticky="w", padx=(16, 0), pady=(8, 0))
        ttk.Label(top, textvariable=self.status_var, foreground="#0a6").grid(row=2, column=3, sticky="e", pady=(8, 0))

        body = ttk.Frame(self.root, padding=(12, 0, 12, 12))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(body, text="音频与文本", padding=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(4, weight=1)
        left.rowconfigure(6, weight=1)

        audio_buttons = ttk.Frame(left)
        audio_buttons.grid(row=0, column=0, sticky="ew")
        ttk.Button(audio_buttons, text="播放", command=self.play_audio).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(audio_buttons, text="停止", command=self.stop_audio).grid(row=0, column=1)
        ttk.Label(audio_buttons, textvariable=self.time_var).grid(row=0, column=2, padx=(12, 0))

        self.progress_scale = tk.Scale(
            left,
            from_=0,
            to=100,
            orient="horizontal",
            resolution=0.1,
            variable=self.progress_scale_var,
            showvalue=False,
            command=self.on_progress_drag,
        )
        self.progress_scale.grid(row=1, column=0, sticky="ew", pady=(8, 8))
        self.progress_scale.bind("<ButtonPress-1>", self.on_progress_press)
        self.progress_scale.bind("<ButtonRelease-1>", self.on_progress_release)

        ttk.Label(left, text="分段参考文本").grid(row=2, column=0, sticky="w", pady=(8, 4))
        self.segment_text = ScrolledText(left, wrap="word", height=10, font=("Microsoft YaHei UI", 10))
        self.segment_text.grid(row=3, column=0, sticky="nsew")

        ttk.Label(left, text="整段参考文本").grid(row=4, column=0, sticky="w", pady=(12, 4))
        self.reference_text = ScrolledText(left, wrap="word", height=12, font=("Microsoft YaHei UI", 10))
        self.reference_text.grid(row=5, column=0, sticky="nsew")

        right = ttk.LabelFrame(body, text="错误标签与备注", padding=12)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)

        header = tk.Label(
            right,
            text="标签错误与备注",
            font=("Microsoft YaHei UI", 15, "bold"),
            anchor="w",
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        labels_frame = ttk.Frame(right)
        labels_frame.grid(row=1, column=0, sticky="nsew")
        labels_frame.columnconfigure(0, weight=1)

        for idx, group in enumerate(GROUPS):
            group_frame = ttk.LabelFrame(labels_frame, text=group["title"], padding=10)
            group_frame.grid(row=idx, column=0, sticky="ew", pady=(0, 10))
            group_frame.columnconfigure(0, weight=1)
            group_frame.columnconfigure(1, weight=1)

            ttk.Label(group_frame, text="评分").grid(row=0, column=0, sticky="w")
            ttk.Combobox(
                group_frame,
                textvariable=self.score_vars[group["score_key"]],
                values=["0", "1", "2", "3", "4", "5"],
                width=8,
                state="readonly",
            ).grid(row=0, column=1, sticky="w", pady=(0, 8))

            group_labels = [label for label in LABELS if label["group"] == group["key"]]
            for label_idx, label in enumerate(group_labels, start=1):
                checkbox = tk.Checkbutton(
                    group_frame,
                    text=label["title"],
                    variable=self.checkbox_vars[label["key"]],
                    font=("Microsoft YaHei UI", 12),
                    anchor="w",
                )
                checkbox.grid(row=label_idx, column=0, columnspan=2, sticky="w", pady=3)

        ttk.Label(
            right,
            text="当前界面仅保存评分与错误标签，不再记录备注。",
            foreground="#666666",
        ).grid(row=2, column=0, sticky="w", pady=(6, 4))

        bottom = ttk.Frame(self.root, padding=(12, 0, 12, 12))
        bottom.grid(row=2, column=0, sticky="ew")
        for idx in range(6):
            bottom.columnconfigure(idx, weight=1 if idx in (2, 3) else 0)

        ttk.Button(bottom, text="上一条", command=self.prev_record).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(bottom, text="保存", command=self.save_current).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(bottom, text="保存并下一条", command=self.save_and_next).grid(row=0, column=2, sticky="ew", padx=(0, 8))
        ttk.Button(bottom, text="下一条", command=self.next_record).grid(row=0, column=3, sticky="ew", padx=(0, 8))
        ttk.Button(bottom, text="跳到下一条未标注", command=self.jump_to_unlabeled).grid(row=0, column=4, sticky="ew", padx=(0, 8))
        ttk.Button(bottom, text="打开结果目录", command=self.open_output_dir).grid(row=0, column=5, sticky="ew")

    def set_output_stem(self, stem: str) -> None:
        safe_stem = stem or DEFAULT_OUTPUT_STEM
        self.output_csv_path = APP_DIR / f"{safe_stem}.csv"
        self.output_xls_path = APP_DIR / f"{safe_stem}.xls"
        self.annotations = load_annotations(self.output_csv_path)

    def load_fixed_group(self, manifest_path: Path) -> List[Dict[str, str]]:
        records = read_manifest(manifest_path, self.data_root)
        if not records:
            raise RuntimeError(f"清单没有可用音频: {manifest_path.name}")
        return records

    def current_record(self) -> Dict[str, str]:
        return self.records[self.current_index]

    def switch_group(self, manifest_path: Path) -> None:
        self.stop_audio()
        self.records = self.load_fixed_group(manifest_path)
        self.current_manifest_path = manifest_path
        self.current_index = 0
        self.dataset_var.set(f"当前清单: {manifest_path.name}")
        self.set_output_stem(f"{manifest_path.stem}_annotations")
        self.refresh_view()

    def refresh_view(self) -> None:
        record = self.current_record()
        self.audio_path_var.set(record["audio_path"])
        self.score_var.set(str(record.get("score", "")))

        annotated_count = sum(1 for item in self.records if item["audio_path"] in self.annotations)
        self.progress_var.set(f"进度: {self.current_index + 1} / {len(self.records)}    已标注: {annotated_count}")
        self.status_var.set("")

        self._set_text(self.segment_text, record.get("segment_text", ""))
        self._set_text(self.reference_text, record.get("reference_text", ""))

        existing = self.annotations.get(record["audio_path"], {})
        for group in GROUPS:
            self.score_vars[group["score_key"]].set(str(existing.get(group["score_key"], "0") or "0"))
        for label in LABELS:
            value = str(existing.get(label["key"], "0")).strip()
            self.checkbox_vars[label["key"]].set(1 if value in {"1", "true", "True"} else 0)

        self.load_current_audio_metadata()

    def load_current_audio_metadata(self) -> None:
        record = self.current_record()
        audio_path = Path(record["audio_abspath"])
        try:
            self.player.load(audio_path)
            self.progress_scale.configure(to=max(self.player.duration, 0.1))
            self.progress_scale_var.set(0.0)
            self.time_var.set(f"00:00 / {format_seconds(self.player.duration)}")
        except Exception as exc:
            self.progress_scale.configure(to=100)
            self.progress_scale_var.set(0.0)
            self.time_var.set("00:00 / 00:00")
            self.status_var.set(f"音频读取失败: {exc}")

    def _set_text(self, widget: ScrolledText, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, value or "")
        widget.configure(state="normal")

    def play_audio(self) -> None:
        if not self.player.available():
            messagebox.showerror("无法播放", "当前环境缺少 simpleaudio，无法使用播放和拖动。")
            return
        record = self.current_record()
        self.player.play(Path(record["audio_abspath"]), start_sec=self.progress_scale_var.get())
        self.status_var.set("正在播放")

    def stop_audio(self) -> None:
        self.player.stop()
        self.status_var.set("已停止")

    def on_progress_press(self, _event) -> None:
        self.dragging_progress = True

    def on_progress_drag(self, value: str) -> None:
        if self.dragging_progress:
            self.time_var.set(f"{format_seconds(float(value))} / {format_seconds(self.player.duration)}")

    def on_progress_release(self, _event) -> None:
        if not self.dragging_progress:
            return
        self.dragging_progress = False
        seek_pos = self.progress_scale_var.get()
        if self.player.available() and self.player.audio_path is not None:
            if self.player.is_playing():
                self.player.play(self.player.audio_path, start_sec=seek_pos)
            else:
                self.player.last_position_sec = seek_pos
        self.time_var.set(f"{format_seconds(seek_pos)} / {format_seconds(self.player.duration)}")

    def update_progress_ui(self) -> None:
        if not self.dragging_progress:
            current_pos = self.player.current_position()
            self.progress_scale_var.set(current_pos)
            self.time_var.set(f"{format_seconds(current_pos)} / {format_seconds(self.player.duration)}")
            if not self.player.is_playing() and current_pos >= self.player.duration and self.player.duration > 0:
                self.status_var.set("播放结束")
        self.root.after(200, self.update_progress_ui)

    def build_annotation_row(self) -> Dict[str, str]:
        record = self.current_record()
        row = {
            "audio_path": record["audio_path"],
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        for group in GROUPS:
            row[group["score_key"]] = self.score_vars[group["score_key"]].get().strip()
        for label in LABELS:
            row[label["key"]] = str(self.checkbox_vars[label["key"]].get())
        return row

    def save_current(self) -> None:
        row = self.build_annotation_row()
        self.annotations[row["audio_path"]] = row
        write_annotations(self.output_csv_path, self.annotations)
        write_annotations_excel_compatible(self.output_xls_path, self.annotations)
        self.status_var.set(f"已保存: {self.output_xls_path.name}")
        self.refresh_view()

    def save_and_next(self) -> None:
        self.save_current()
        if self.current_index < len(self.records) - 1:
            self.current_index += 1
            self.refresh_view()

    def prev_record(self) -> None:
        self.stop_audio()
        if self.current_index > 0:
            self.current_index -= 1
            self.refresh_view()

    def next_record(self) -> None:
        self.stop_audio()
        if self.current_index < len(self.records) - 1:
            self.current_index += 1
            self.refresh_view()

    def jump_to_unlabeled(self) -> None:
        self.stop_audio()
        for idx, record in enumerate(self.records):
            if record["audio_path"] not in self.annotations:
                self.current_index = idx
                self.refresh_view()
                return
        messagebox.showinfo("提示", "当前所有样本都已经有标注记录。")

    def open_output_dir(self) -> None:
        self.output_xls_path.parent.mkdir(parents=True, exist_ok=True)
        os.startfile(str(self.output_xls_path.parent))


def main() -> None:
    root = tk.Tk()
    try:
        LabelerApp(root)
    except Exception as exc:
        messagebox.showerror("启动失败", str(exc))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
