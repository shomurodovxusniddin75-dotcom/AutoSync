import urllib.parse
import datetime
import re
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

def natural_sort_key(path):
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]

def extract_audio_envelope(media_path, sr=4000):
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    cmd = [
        FFMPEG_EXE, "-y", "-i", os.path.normpath(media_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", tmp_wav
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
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
    norm_p = os.path.normpath(media_path)
    cmd = [FFMPEG_EXE, "-i", norm_p]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    stderr_text = res.stderr.decode("utf-8", errors="ignore")
    sec = 10.0
    creation_ts = os.path.getmtime(norm_p)
    for line in stderr_text.splitlines():
        if "Duration:" in line:
            t_str = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t_str.split(":")
            sec = int(h) * 3600 + int(m) * 60 + float(s)
        elif "creation_time" in line:
            try:
                raw_dt = line.split(":", 1)[1].strip().replace("Z", "+00:00")
                creation_ts = datetime.datetime.fromisoformat(raw_dt).timestamp()
            except Exception:
                pass
    return max(1, int(round(sec * default_fps))), sec, creation_ts

def find_best_offset_after(ref_audio, target_audio, min_start_sec=0.0, sr=4000):
    if len(ref_audio) == 0 or len(target_audio) == 0:
        return min_start_sec, 0.0
    # Klip boshlanishidan biroz oldingi (5 soniya) qismdan ham qidirishga ruxsat beramiz
    search_start_sec = max(0.0, min_start_sec - 5.0)
    start_sample = int(search_start_sec * sr)
    if start_sample >= len(ref_audio):
        return min_start_sec, 0.0
    sub_ref = ref_audio[start_sample:]
    corr = fftconvolve(sub_ref, target_audio[::-1], mode="full")
    abs_corr = np.abs(corr)
    best_idx = int(np.argmax(abs_corr))
    peak_val = float(abs_corr[best_idx])
    mean_val = float(np.mean(abs_corr)) + 1e-9
    confidence = peak_val / mean_val

    margin = sr * 2
    temp_corr = abs_corr.copy()
    s_m = max(0, best_idx - margin)
    e_m = min(len(temp_corr), best_idx + margin)
    temp_corr[s_m:e_m] = 0.0
    second_peak = float(np.max(temp_corr)) + 1e-9
    uniqueness = peak_val / second_peak
    if uniqueness < 1.20:
        confidence *= 0.45

    shift_samples = best_idx - (len(target_audio) - 1)
    found_sec = (start_sample + shift_samples) / float(sr)
    return max(min_start_sec, found_sec), confidence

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
def add_premiere_label(clip_el, is_synced, is_external_audio=False):
    if not is_synced:
        label_name = "Rose"      # Qip-qizil (topilmagan sync)
    elif is_external_audio:
        label_name = "Forest"    # Yashil (alohida audio / diktofon fayli)
    else:
        label_name = "Cerulean"  # Moviy osmon ko'k (topilgan video va shu videoning ovozi)
    lbl = ET.SubElement(clip_el, "labels")
    ET.SubElement(lbl, "label2").text = label_name

def build_multicam_xml(tracks_dict, output_xml, fps=25):
    xmeml = ET.Element("xmeml", version="4")
    seq = ET.SubElement(xmeml, "sequence", id="sequence-1")
    ET.SubElement(seq, "name").text = "AutoSync_MultiCam"
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(fps)
    ET.SubElement(rate, "ntsc").text = "FALSE"
    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    v_format = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_format, "samplecharacteristics")
    v_rate = ET.SubElement(v_sc, "rate")
    ET.SubElement(v_rate, "timebase").text = str(fps)
    ET.SubElement(v_rate, "ntsc").text = "FALSE"
    ET.SubElement(v_sc, "width").text = "1920"
    ET.SubElement(v_sc, "height").text = "1080"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    audio = ET.SubElement(media, "audio")

    track_order = ["Kamera 1", "Kamera 2", "Kamera 3", "Kamera 4", "Audio (Diktofon)"]

    all_clips = [c for clips in tracks_dict.values() for c in clips]
    min_offset = min(c["offset"] for c in all_clips)
    for c in all_clips:
        c["start_frame"] = int(round((c["offset"] - min_offset) * fps))

    # Har bir trek ichida raqam tartibini qat'iy saqlash (003 hech qachon 001 dan oldin kelmaydi)
    for t_name in track_order:
        clips = tracks_dict.get(t_name, [])
        if not clips:
            continue
        cursor = 0
        for c in clips:
            if c.get("synced", True):
                if c["start_frame"] < cursor:
                    c["start_frame"] = cursor
            else:
                c["start_frame"] = cursor
            cursor = c["start_frame"] + c["duration"]

    # Hech bir kamerada yozuv bo'lmagan bo'sh oraliqlarni Ripple Delete kabi yopish
    intervals = sorted((c["start_frame"], c["start_frame"] + c["duration"]) for c in all_clips)
    merged = []
    for st, en in intervals:
        if not merged or st > merged[-1][1]:
            merged.append([st, en])
        else:
            merged[-1][1] = max(merged[-1][1], en)

    def compress_frame(f):
        removed = 0
        prev_end = 0
        for st, en in merged:
            if st > prev_end:
                gap = st - prev_end
                if f >= st:
                    removed += gap
                elif f > prev_end:
                    removed += (f - prev_end)
            prev_end = en
        return max(0, f - removed)

    for c in all_clips:
        c["start_frame"] = compress_frame(c["start_frame"])

    max_end = max(c["start_frame"] + c["duration"] for c in all_clips)
    ET.SubElement(seq, "duration").text = str(max_end)

    file_counter = 1
    for t_name in track_order:
        clips = tracks_dict.get(t_name, [])
        if not clips:
            continue
        is_audio_track = (t_name == "Audio (Diktofon)")
        vtrack = None if is_audio_track else ET.SubElement(video, "track")
        atrack = ET.SubElement(audio, "track")
        for c in clips:
            fid = f"file-{file_counter}"
            file_counter += 1
            abs_p = os.path.abspath(c["path"]).replace("\\", "/")
            file_url = "file://localhost/" + urllib.parse.quote(abs_p, safe="/:")
            fname = os.path.basename(c["path"])
            is_audio_file = os.path.splitext(fname)[1].lower() in [".wav", ".mp3", ".aac", ".m4a", ".flac"]
            is_synced = c.get("synced", True)
            if vtrack is not None and not is_audio_file:
                vclip = ET.SubElement(vtrack, "clipitem", id=f"vclip-{file_counter}")
                ET.SubElement(vclip, "name").text = fname
                ET.SubElement(vclip, "duration").text = str(c["duration"])
                c_rate = ET.SubElement(vclip, "rate")
                ET.SubElement(c_rate, "timebase").text = str(fps)
                ET.SubElement(c_rate, "ntsc").text = "FALSE"
                ET.SubElement(vclip, "start").text = str(c["start_frame"])
                ET.SubElement(vclip, "end").text = str(c["start_frame"] + c["duration"])
                ET.SubElement(vclip, "in").text = "0"
                ET.SubElement(vclip, "out").text = str(c["duration"])
                add_premiere_label(vclip, is_synced, is_external_audio=False)
                f_el = ET.SubElement(vclip, "file", id=fid)
                ET.SubElement(f_el, "name").text = fname
                ET.SubElement(f_el, "pathurl").text = file_url
                ET.SubElement(f_el, "duration").text = str(c["duration"])
                f_rate = ET.SubElement(f_el, "rate")
                ET.SubElement(f_rate, "timebase").text = str(fps)
                ET.SubElement(f_rate, "ntsc").text = "FALSE"
                f_media = ET.SubElement(f_el, "media")
                ET.SubElement(f_media, "video")
                f_aud = ET.SubElement(f_media, "audio")
                ET.SubElement(f_aud, "channelcount").text = "2"

                # Videoning o'z ovozi ham xuddi video kabi moviy ko'k (Cerulean) yoki qizil (Rose) bo'ladi
                aclip = ET.SubElement(atrack, "clipitem", id=f"aclip-{file_counter}")
                ET.SubElement(aclip, "name").text = fname
                ET.SubElement(aclip, "duration").text = str(c["duration"])
                ac_rate = ET.SubElement(aclip, "rate")
                ET.SubElement(ac_rate, "timebase").text = str(fps)
                ET.SubElement(ac_rate, "ntsc").text = "FALSE"
                ET.SubElement(aclip, "start").text = str(c["start_frame"])
                ET.SubElement(aclip, "end").text = str(c["start_frame"] + c["duration"])
                ET.SubElement(aclip, "in").text = "0"
                ET.SubElement(aclip, "out").text = str(c["duration"])
                add_premiere_label(aclip, is_synced, is_external_audio=False)
                ET.SubElement(aclip, "file", id=fid)
            else:
                # Alohida Audio (Diktofon) fayli — yashil (Forest) yoki qizil (Rose)
                aclip = ET.SubElement(atrack, "clipitem", id=f"aclip-{file_counter}")
                ET.SubElement(aclip, "name").text = fname
                ET.SubElement(aclip, "duration").text = str(c["duration"])
                ac_rate = ET.SubElement(aclip, "rate")
                ET.SubElement(ac_rate, "timebase").text = str(fps)
                ET.SubElement(ac_rate, "ntsc").text = "FALSE"
                ET.SubElement(aclip, "start").text = str(c["start_frame"])
                ET.SubElement(aclip, "end").text = str(c["start_frame"] + c["duration"])
                ET.SubElement(aclip, "in").text = "0"
                ET.SubElement(aclip, "out").text = str(c["duration"])
                add_premiere_label(aclip, is_synced, is_external_audio=True)
                f_el = ET.SubElement(aclip, "file", id=fid)
                ET.SubElement(f_el, "name").text = fname
                ET.SubElement(f_el, "pathurl").text = file_url
                ET.SubElement(f_el, "duration").text = str(c["duration"])
                f_rate = ET.SubElement(f_el, "rate")
                ET.SubElement(f_rate, "timebase").text = str(fps)
                ET.SubElement(f_rate, "ntsc").text = "FALSE"
                f_media = ET.SubElement(f_el, "media")
                f_aud = ET.SubElement(f_media, "audio")
                ET.SubElement(f_aud, "channelcount").text = "2"

    raw_xml = ET.tostring(xmeml, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ")
    pretty_xml = pretty_xml.replace('<?xml version="1.0" ?>', '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>')
    with open(output_xml, "w", encoding="utf-8") as f:
        f.write(pretty_xml)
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
        self.add_paths(parse_dnd_paths(event.data))

    def browse(self):
        paths = filedialog.askopenfilenames(title=f"{self.title} uchun fayllar", filetypes=[("Media", "*.mp4 *.mov *.mkv *.avi *.mts *.mxf *.wav *.mp3 *.m4a *.aac"), ("Barchasi", "*.*")])
        self.add_paths(paths)

    def add_paths(self, paths):
        if not paths:
            return
        if not self.files:
            self.listbox.delete(0, tk.END)
        for p in sorted(paths, key=natural_sort_key):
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
        ttk.Style().theme_use("clam")
        top = tk.Frame(root, bg="#11111b")
        top.pack(fill=tk.X, padx=16, pady=10)
        tk.Label(top, text="AutoSync Pro — 4 Kamerali Sinxronizator", font=("Segoe UI", 15, "bold"), bg="#11111b", fg="#cdd6f4").pack(side=tk.LEFT)
        fps_box = tk.Frame(top, bg="#11111b")
        fps_box.pack(side=tk.RIGHT)
        tk.Label(fps_box, text="FPS:", bg="#11111b", fg="#cdd6f4", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=5)
        self.fps_var = tk.StringVar(value="25")
        ttk.Combobox(fps_box, textvariable=self.fps_var, values=["24", "25", "30", "50", "60"], width=5, state="readonly").pack(side=tk.LEFT)
        grid = tk.Frame(root, bg="#11111b")
        grid.pack(fill=tk.BOTH, expand=True, padx=16, pady=4)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        grid.rowconfigure(0, weight=1)
        grid.rowconfigure(1, weight=1)
        self.tracks = {}
        for idx, (name, color, r, c) in enumerate([("Kamera 1", "#89b4fa", 0, 0), ("Kamera 2", "#a6e3a1", 0, 1), ("Kamera 3", "#f9e2af", 1, 0), ("Kamera 4", "#cba6f7", 1, 1)]):
            self.tracks[name] = TrackBox(grid, name, color)
            self.tracks[name].grid(row=r, column=c, sticky="nsew", padx=5, pady=5)
        self.tracks["Audio (Diktofon)"] = TrackBox(root, "Audio (Diktofon)", "#fab387")
        self.tracks["Audio (Diktofon)"].pack(fill=tk.X, padx=21, pady=5)
        bottom = tk.Frame(root, bg="#11111b")
        bottom.pack(fill=tk.X, padx=21, pady=10)
        self.sync_btn = tk.Button(bottom, text="SINXRONLASH VA PREMIERE XML SAQLASH", command=self.start_sync, bg="#a6e3a1", fg="#11111b", font=("Segoe UI", 11, "bold"), padx=20, pady=10, relief=tk.FLAT)
        self.sync_btn.pack(side=tk.RIGHT)
        self.status = tk.Label(bottom, text="Provodnikdan fayllarni kerakli oyna ichiga surib tashlang.", bg="#11111b", fg="#a6adc8", font=("Segoe UI", 10))
        self.status.pack(side=tk.LEFT)

    def start_sync(self):
        active_tracks = {k: v.files for k, v in self.tracks.items() if len(v.files) > 0}
        if sum(len(f) for f in active_tracks.values()) < 2 or len(active_tracks) < 2:
            messagebox.showwarning("Diqqat", "Kamida 2 ta kamera (yoki 1 kamera + Audio) bo'limiga fayl tashlang!")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".xml", filetypes=[("Premiere / Resolve XML", "*.xml")], initialfile="AutoSync_MultiCam.xml")
        if not save_path:
            return
        self.sync_btn.config(state=tk.DISABLED)
        threading.Thread(target=self.run_sync, args=(active_tracks, save_path), daemon=True).start()

    def run_sync(self, active_tracks, save_path):
        try:
            fps = int(self.fps_var.get())
            sr = 4000
            parsed = {}
            total = sum(len(v) for v in active_tracks.values())
            done = 0
            for t_name, paths in active_tracks.items():
                parsed[t_name] = []
                sorted_paths = sorted(paths, key=lambda p: (natural_sort_key(p), os.path.getmtime(p)))
                for p in sorted_paths:
                    done += 1
                    self.status.config(text=f"O'qilmoqda ({done}/{total}): {os.path.basename(p)}")
                    arr, _ = extract_audio_envelope(p, sr=sr)
                    dur_frames, dur_sec, c_ts = get_media_info(p, default_fps=fps)
                    parsed[t_name].append({
                        "path": p, "audio": arr, "duration": dur_frames,
                        "dur_sec": dur_sec, "creation_ts": c_ts,
                        "offset": 0.0, "synced": True
                    })

            # Eng uzun davomiylikka ega video kamera trekini tayanch (Master) qilib olamiz
            video_tracks = [k for k in parsed.keys() if k != "Audio (Diktofon)"]
            if video_tracks:
                ref_track = max(video_tracks, key=lambda k: sum(x["dur_sec"] for x in parsed[k]))
            else:
                ref_track = list(parsed.keys())[0]

            ref_clips = parsed[ref_track]
            gap_sec = 2.0
            ref_timeline = []
            cursor_sec = 0.0
            for rc in ref_clips:
                rc["offset"] = cursor_sec
                rc["synced"] = True
                if len(ref_timeline) > 0:
                    ref_timeline.append(np.zeros(int(gap_sec * sr), dtype=np.float32))
                ref_timeline.append(rc["audio"])
                cursor_sec += rc["dur_sec"] + gap_sec
            master_audio = np.concatenate(ref_timeline) if ref_timeline else np.array([], dtype=np.float32)

            self.status.config(text=f"Tayanch ({ref_track}) bo'yicha ovozlar va Audio sinxronlanmoqda...")
            unsynced_count = 0
            for t_name, clips in parsed.items():
                if t_name == ref_track:
                    continue
                min_allowed_sec = 0.0
                for c in clips:
                    offset_sec, conf = find_best_offset_after(master_audio, c["audio"], min_start_sec=min_allowed_sec, sr=sr)
                    if conf > 7.5:
                        c["offset"] = offset_sec
                        c["synced"] = True
                        min_allowed_sec = offset_sec + c["dur_sec"]
                    else:
                        c["offset"] = min_allowed_sec
                        c["synced"] = False
                        unsynced_count += 1
                        min_allowed_sec += c["dur_sec"]

            self.status.config(text="Premiere Pro Multi-cam XML yaratilmoqda...")
            build_multicam_xml(parsed, save_path, fps=fps)
            self.status.config(text=f"Tayyor! Topilmagan kliplar (qizil): {unsynced_count} ta.")
            messagebox.showinfo(
                "Muvaffaqiyatli",
                f"Multi-cam XML tayyor!\nTopilgan video va ovozi: Moviy ko'k | Audio fayl: Yashil\nTopilmagan kliplar: Qip-qizil ({unsynced_count} ta)\nSaqlandi: {save_path}"
            )
        except Exception as e:
            self.status.config(text="Xatolik yuz berdi.")
            messagebox.showerror("Xato", str(e))
        finally:
            self.sync_btn.config(state=tk.NORMAL)

if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = AutoSyncMultiCamApp(root)
    root.mainloop()

