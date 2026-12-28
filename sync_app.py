import os
import sys
import shutil
import subprocess
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve
from tkinterdnd2 import DND_FILES, TkinterDnD

def get_ffmpeg_path():
    if getattr(sys, "frozen", False):
        base_dir = sys._MEIPASS
        bundled = os.path.join(base_dir, "ffmpeg.exe")
        if os.path.exists(bundled):
            return bundled
    sys_ffmpeg = shutil.which("ffmpeg")
    return sys_ffmpeg if sys_ffmpeg else "ffmpeg"

FFMPEG_EXE = get_ffmpeg_path()
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

def extract_audio_envelope(media_path, sr=4000):
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    cmd = [
        FFMPEG_EXE, "-y", "-i", os.path.normpath(media_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", tmp_wav
    ]
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=NO_WINDOW
    )
    if res.returncode != 0 or not os.path.exists(tmp_wav):
        err_msg = res.stderr.decode("utf-8", errors="ignore")[-300:]
        raise RuntimeError(f"FFmpeg xatosi ({os.path.basename(media_path)}):\n{err_msg}")
    rate, data = wavfile.read(tmp_wav)
    try:
        os.remove(tmp_wav)
    except OSError:
        pass
    data = data.astype(np.float32)
    peak = np.max(np.abs(data))
    if peak > 0:
        data /= peak
    return data, rate

def get_media_info(media_path, default_fps=25):
    cmd = [FFMPEG_EXE, "-i", os.path.normpath(media_path)]
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=NO_WINDOW
    )
    stderr_text = res.stderr.decode("utf-8", errors="ignore")
    sec = 10.0
    for line in stderr_text.splitlines():
        if "Duration:" in line:
            t_str = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t_str.split(":")
            sec = int(h) * 3600 + int(m) * 60 + float(s)
            break
    return max(1, int(round(sec * default_fps))), sec

def find_best_offset(ref_audio, target_audio, sr=4000):
    if len(ref_audio) == 0 or len(target_audio) == 0:
        return 0.0, 0.0
    corr = fftconvolve(ref_audio, target_audio[::-1], mode="full")
    abs_corr = np.abs(corr)
    best_idx = int(np.argmax(abs_corr))
    peak_val = float(abs_corr[best_idx])
    mean_val = float(np.mean(abs_corr)) + 1e-9
    confidence = peak_val / mean_val
    shift_samples = best_idx - (len(target_audio) - 1)
    return shift_samples / float(sr), confidence

def parse_dnd_paths(raw_data):
    raw_data = raw_data.strip()
    paths = []
    i = 0
    n = len(raw_data)
    while i < n:
        if raw_data[i] == "{":
            end = raw_data.find("}", i)
            if end == -1:
                break
            paths.append(raw_data[i+1:end])
            i = end + 2
        else:
            end = raw_data.find(" ", i)
            if end == -1:
                paths.append(raw_data[i:])
                break
            paths.append(raw_data[i:end])
            i = end + 1
    return [p for p in paths if os.path.isfile(p)]

def build_multicam_xml(tracks_dict, output_xml, fps=25):
    xmeml = ET.Element("xmeml", version="4")
    seq = ET.SubElement(xmeml, "sequence")
    ET.SubElement(seq, "name").text = "AutoSync_MultiCam"
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(fps)
    ET.SubElement(rate, "ntsc").text = "FALSE"

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    audio = ET.SubElement(media, "audio")

    all_clips = []
    for t_name, clips in tracks_dict.items():
        for c in clips:
            all_clips.append(c)

    min_offset = min(c["offset"] for c in all_clips)
    for c in all_clips:
        c["start_frame"] = int(round((c["offset"] - min_offset) * fps))

    max_end = max(c["start_frame"] + c["duration"] for c in all_clips)
    ET.SubElement(seq, "duration").text = str(max_end)

    file_counter = 1
    track_order = ["Kamera 1", "Kamera 2", "Kamera 3", "Kamera 4", "Audio (Diktofon)"]

    for t_name in track_order:
        clips = tracks_dict.get(t_name, [])
        if not clips:
            continue
        clips.sort(key=lambda x: x["start_frame"])

        last_end = 0
        for c in clips:
            if c["start_frame"] < last_end:
                c["start_frame"] = last_end
            last_end = c["start_frame"] + c["duration"]

        is_audio_track = (t_name == "Audio (Diktofon)")
        vtrack = None if is_audio_track else ET.SubElement(video, "track")
        atrack = ET.SubElement(audio, "track")

        for c in clips:
            fid = f"file-{file_counter}"
            file_counter += 1
            file_url = "file://localhost/" + os.path.abspath(c["path"]).replace("\\", "/")
            fname = os.path.basename(c["path"])
            ext = os.path.splitext(fname)[1].lower()
            is_audio_file = ext in [".wav", ".mp3", ".aac", ".m4a", ".flac"]

            if vtrack is not None and not is_audio_file:
                vclip = ET.SubElement(vtrack, "clipitem", id=f"vclip-{file_counter}")
                ET.SubElement(vclip, "name").text = fname
                ET.SubElement(vclip, "duration").text = str(c["duration"])
                ET.SubElement(vclip, "start").text = str(c["start_frame"])
                ET.SubElement(vclip, "end").text = str(c["start_frame"] + c["duration"])
                ET.SubElement(vclip, "in").text = "0"
                ET.SubElement(vclip, "out").text = str(c["duration"])
                f_el = ET.SubElement(vclip, "file", id=fid)
                ET.SubElement(f_el, "name").text = fname
                ET.SubElement(f_el, "pathurl").text = file_url
                ET.SubElement(f_el, "duration").text = str(c["duration"])

                aclip = ET.SubElement(atrack, "clipitem", id=f"aclip-{file_counter}")
                ET.SubElement(aclip, "name").text = fname
                ET.SubElement(aclip, "duration").text = str(c["duration"])
                ET.SubElement(aclip, "start").text = str(c["start_frame"])
                ET.SubElement(aclip, "end").text = str(c["start_frame"] + c["duration"])
                ET.SubElement(aclip, "in").text = "0"
                ET.SubElement(aclip, "out").text = str(c["duration"])
                ET.SubElement(aclip, "file", id=fid)
            else:
                aclip = ET.SubElement(atrack, "clipitem", id=f"aclip-{file_counter}")
                ET.SubElement(aclip, "name").text = fname
                ET.SubElement(aclip, "duration").text = str(c["duration"])
                ET.SubElement(aclip, "start").text = str(c["start_frame"])
                ET.SubElement(aclip, "end").text = str(c["start_frame"] + c["duration"])
                ET.SubElement(aclip, "in").text = "0"
                ET.SubElement(aclip, "out").text = str(c["duration"])
                f_el = ET.SubElement(aclip, "file", id=fid)
                ET.SubElement(f_el, "name").text = fname
                ET.SubElement(f_el, "pathurl").text = file_url
                ET.SubElement(f_el, "duration").text = str(c["duration"])

    xml_str = minidom.parseString(ET.tostring(xmeml)).toprettyxml(indent="  ")
    with open(output_xml, "w", encoding="utf-8") as f:
        f.write(xml_str)

class TrackBox(tk.Frame):
    def __init__(self, parent, title, accent_color):
        super().__init__(parent, bg="#181825", highlightbackground=accent_color, highlightthickness=1)
        self.title = title
        self.files = []

        header = tk.Frame(self, bg="#181825")
        header.pack(fill=tk.X, padx=6, pady=4)

        tk.Label(header, text=title, font=("Segoe UI", 10, "bold"), bg="#181825", fg=accent_color).pack(side=tk.LEFT)
        tk.Button(header, text="Tozalash", command=self.clear, bg="#313244", fg="#f38ba8", font=("Segoe UI", 8), relief=tk.FLAT, padx=6).pack(side=tk.RIGHT)
        tk.Button(header, text="+ Qo'shish", command=self.browse, bg="#313244", fg="#cdd6f4", font=("Segoe UI", 8), relief=tk.FLAT, padx=6).pack(side=tk.RIGHT, padx=4)

        self.listbox = tk.Listbox(self, bg="#1e1e2e", fg="#cdd6f4", font=("Consolas", 9), height=7, relief=tk.FLAT, selectbackground="#45475a")
        self.listbox.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))
        self.listbox.insert(tk.END, "  [Fayllarni shu yerga surib tashlang]")

        self.listbox.drop_target_register(DND_FILES)
        self.listbox.dnd_bind("<<Drop>>", self.on_drop)

    def on_drop(self, event):
        paths = parse_dnd_paths(event.data)
        self.add_paths(paths)

    def browse(self):
        paths = filedialog.askopenfilenames(title=f"{self.title} uchun fayllar", filetypes=[("Media", "*.mp4 *.mov *.mkv *.avi *.mts *.mxf *.wav *.mp3 *.m4a *.aac"), ("Barchasi", "*.*")])
        self.add_paths(paths)

    def add_paths(self, paths):
        if not paths:
            return
        if not self.files:
            self.listbox.delete(0, tk.END)
        for p in sorted(paths):
            if p not in self.files:
                self.files.append(p)
                self.listbox.insert(tk.END, os.path.basename(p))

    def clear(self):
        self.files.clear()
        self.listbox.delete(0, tk.END)
        self.listbox.insert(tk.END, "  [Fayllarni shu yerga surib tashlang]")

class AutoSyncMultiCamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AutoSync Pro — Multi-Cam (PluralEyes Alternative)")
        self.root.geometry("960x640")
        self.root.configure(bg="#11111b")

        style = ttk.Style()
        style.theme_use("clam")

        top = tk.Frame(root, bg="#11111b")
        top.pack(fill=tk.X, padx=16, pady=10)
