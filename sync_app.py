import os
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
import imageio_ffmpeg

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

def extract_audio_array(media_path, sr=8000):
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    cmd = [
        FFMPEG_EXE, "-y", "-i", media_path,
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", tmp_wav
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    rate, data = wavfile.read(tmp_wav)
    os.remove(tmp_wav)
    data = data.astype(np.float32)
    if np.max(np.abs(data)) > 0:
        data /= np.max(np.abs(data))
    return data, rate

def get_duration_frames(media_path, fps=25):
    cmd = [FFMPEG_EXE, "-i", media_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in res.stderr.splitlines():
        if "Duration:" in line:
            t_str = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t_str.split(":")
            sec = int(h) * 3600 + int(m) * 60 + float(s)
            return max(1, int(round(sec * fps)))
    return 250

def find_offset_seconds(ref_audio, target_audio, sr=8000):
    corr = fftconvolve(ref_audio, target_audio[::-1], mode="full")
    shift_samples = np.argmax(corr) - (len(target_audio) - 1)
    return shift_samples / float(sr)

def build_premiere_xml(clips_data, output_xml, fps=25):
    xmeml = ET.Element("xmeml", version="4")
    seq = ET.SubElement(xmeml, "sequence")
    ET.SubElement(seq, "name").text = "AutoSync_Sequence"
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(fps)
    ET.SubElement(rate, "ntsc").text = "FALSE"

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    audio = ET.SubElement(media, "audio")

    min_offset = min(c["offset"] for c in clips_data)
    for c in clips_data:
        c["start_frame"] = int(round((c["offset"] - min_offset) * fps))

    max_end = max(c["start_frame"] + c["duration"] for c in clips_data)
    ET.SubElement(seq, "duration").text = str(max_end)

    for idx, c in enumerate(clips_data, start=1):
        file_url = "file://localhost/" + os.path.abspath(c["path"]).replace("\\", "/")
        fname = os.path.basename(c["path"])
        ext = os.path.splitext(fname)[1].lower()
        is_audio_only = ext in [".wav", ".mp3", ".aac", ".m4a", ".flac"]

        if not is_audio_only:
            vtrack = ET.SubElement(video, "track")
            vclip = ET.SubElement(vtrack, "clipitem", id=f"vclip-{idx}")
            ET.SubElement(vclip, "name").text = fname
            ET.SubElement(vclip, "duration").text = str(c["duration"])
            ET.SubElement(vclip, "start").text = str(c["start_frame"])
            ET.SubElement(vclip, "end").text = str(c["start_frame"] + c["duration"])
            ET.SubElement(vclip, "in").text = "0"
            ET.SubElement(vclip, "out").text = str(c["duration"])
            f_el = ET.SubElement(vclip, "file", id=f"file-{idx}")
            ET.SubElement(f_el, "name").text = fname
            ET.SubElement(f_el, "pathurl").text = file_url
            ET.SubElement(f_el, "duration").text = str(c["duration"])

        atrack = ET.SubElement(audio, "track")
        aclip = ET.SubElement(atrack, "clipitem", id=f"aclip-{idx}")
        ET.SubElement(aclip, "name").text = fname
        ET.SubElement(aclip, "duration").text = str(c["duration"])
        ET.SubElement(aclip, "start").text = str(c["start_frame"])
        ET.SubElement(aclip, "end").text = str(c["start_frame"] + c["duration"])
        ET.SubElement(aclip, "in").text = "0"
        ET.SubElement(aclip, "out").text = str(c["duration"])
        if is_audio_only:
            f_el = ET.SubElement(aclip, "file", id=f"file-{idx}")
            ET.SubElement(f_el, "name").text = fname
            ET.SubElement(f_el, "pathurl").text = file_url
            ET.SubElement(f_el, "duration").text = str(c["duration"])
        else:
            ET.SubElement(aclip, "file", id=f"file-{idx}")

    xml_str = minidom.parseString(ET.tostring(xmeml)).toprettyxml(indent="  ")
    with open(output_xml, "w", encoding="utf-8") as f:
        f.write(xml_str)

class AutoSyncApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AutoSync Pro (PluralEyes Alternative)")
        self.root.geometry("680x460")
        self.root.configure(bg="#1e1e2e")
        self.files = []

        style = ttk.Style()
        style.theme_use("clam")

        title = tk.Label(root, text="AutoSync Pro — Audio/Video Sinxronizator", font=("Segoe UI", 15, "bold"), bg="#1e1e2e", fg="#cdd6f4")
        title.pack(pady=12)

        btn_frame = tk.Frame(root, bg="#1e1e2e")
        btn_frame.pack(pady=5)

        tk.Button(btn_frame, text="+ Video / Audio qo'shish", command=self.add_files, bg="#89b4fa", fg="#11111b", font=("Segoe UI", 10, "bold"), padx=12, pady=6).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="Ro'yxatni tozalash", command=self.clear_files, bg="#f38ba8", fg="#11111b", font=("Segoe UI", 10, "bold"), padx=12, pady=6).pack(side=tk.LEFT, padx=6)

        self.listbox = tk.Listbox(root, width=85, height=12, bg="#313244", fg="#cdd6f4", font=("Consolas", 10), selectbackground="#45475a")
        self.listbox.pack(pady=10, padx=20)

        fps_frame = tk.Frame(root, bg="#1e1e2e")
        fps_frame.pack(pady=5)
        tk.Label(fps_frame, text="Kadr tezligi (FPS):", bg="#1e1e2e", fg="#cdd6f4", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=5)
        self.fps_var = tk.StringVar(value="25")
        ttk.Combobox(fps_frame, textvariable=self.fps_var, values=["24", "25", "30", "50", "60"], width=6, state="readonly").pack(side=tk.LEFT)

        self.sync_btn = tk.Button(root, text="SINXRONLASH VA XML SAQLASH", command=self.start_sync, bg="#a6e3a1", fg="#11111b", font=("Segoe UI", 11, "bold"), padx=20, pady=10)
        self.sync_btn.pack(pady=12)

        self.status = tk.Label(root, text="Tayyor. Kamida 2 ta video yoki audio fayl qo'shing.", bg="#1e1e2e", fg="#a6adc8", font=("Segoe UI", 10))
        self.status.pack(pady=5)

    def add_files(self):
        paths = filedialog.askopenfilenames(title="Video va Audio fayllarni tanlang", filetypes=[("Media fayllar", "*.mp4 *.mov *.mkv *.avi *.wav *.mp3 *.m4a *.aac"), ("Barcha fayllar", "*.*")])
        for p in paths:
            if p not in self.files:
                self.files.append(p)
                self.listbox.insert(tk.END, os.path.basename(p))

    def clear_files(self):
        self.files.clear()
        self.listbox.delete(0, tk.END)
        self.status.config(text="Ro'yxat tozalandi.")

    def start_sync(self):
        if len(self.files) < 2:
            messagebox.showwarning("Diqqat", "Sinxronlash uchun kamida 2 ta fayl tanlang!")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".xml", filetypes=[("Premiere / Resolve XML", "*.xml")], initialfile="AutoSync_Timeline.xml")
        if not save_path:
            return
        self.sync_btn.config(state=tk.DISABLED)
        threading.Thread(target=self.run_sync, args=(save_path,), daemon=True).start()

    def run_sync(self, save_path):
        try:
            fps = int(self.fps_var.get())
            self.status.config(text="1/3: Fayllardan ovoz to'lqinlari ajratilmoqda...")
            audios = []
            for idx, f in enumerate(self.files):
                self.status.config(text=f"O'qilmoqda ({idx+1}/{len(self.files)}): {os.path.basename(f)}")
                arr, sr = extract_audio_array(f)
                dur = get_duration_frames(f, fps=fps)
                audios.append({"path": f, "audio": arr, "sr": sr, "duration": dur, "offset": 0.0})

            self.status.config(text="2/3: Ovoz to'lqinlari solishtirilmoqda...")
            ref = audios[0]["audio"]
            for i in range(1, len(audios)):
                audios[i]["offset"] = find_offset_seconds(ref, audios[i]["audio"], sr=audios[0]["sr"])

            self.status.config(text="3/3: Premiere Pro XML fayli yaratilmoqda...")
            build_premiere_xml(audios, save_path, fps=fps)
            self.status.config(text="Tayyor! XML fayl muvaffaqiyatli saqlandi.")
            messagebox.showinfo("Muvaffaqiyatli", f"Barcha fayllar sinxronlandi!\nSaqlandi: {save_path}")
        except Exception as e:
            self.status.config(text="Xatolik yuz berdi.")
            messagebox.showerror("Xato", str(e))
        finally:
            self.sync_btn.config(state=tk.NORMAL)

if __name__ == "__main__":
    root = tk.Tk()
    app = AutoSyncApp(root)
    root.mainloop()
