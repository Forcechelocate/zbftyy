# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import os
import sys
import csv
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np

import cv2

from final_sobel_otsu import (
    DEFAULT_THRESH, bgr_to_gray_bt601, classify, gradients_from_median, otsu_hw,
)

STILL_NOISE_SEED = 42


def degrade(img: np.ndarray, density: float, contrast: float = 1.0, seed=None) -> np.ndarray:
    """Test-input degradation only (never part of the Sobel-Otsu algorithm).

    Mirrors the report's add_noise_and_dim(): dim first, then salt-and-pepper from
    rng.random(shape): r < d/2 -> 0 (pepper), r > 1 - d/2 -> 255 (salt). With the same
    seed, density and contrast the corrupted pixel positions are the notebook's.
    seed=None draws fresh noise (used for live streams)."""
    out = img
    if contrast < 0.9999:
        out = np.clip(img.astype(np.float32) * contrast, 0, 255).astype(np.uint8)
    if density <= 0.0001:
        return out
    out = out.copy()
    r = np.random.default_rng(seed).random(out.shape[:2])
    out[r < density / 2.0] = 0
    out[r > 1.0 - density / 2.0] = 255
    return out

def process_frame_pipeline(gray, applied=None):
    median = cv2.medianBlur(gray, 3)
    thin, _ = gradients_from_median(median)
    cutoff = otsu_hw(thin)
    return median, classify(thin, cutoff if applied is None else applied), cutoff

class EdgeDetectorApp:
    def __init__(self, root, *, embedded=False):
        self.root = root
        self.embedded = embedded
        self.pending_frame = None
        if not embedded:
            root.title("Cyclone III Edge Detection — Golden Model Studio")
            root.geometry("1220x720")
            root.configure(bg="#18181b")

        self.cap = None
        self.running = False
        self.mode_source = None  # "image", "video", "camera"
        self.current_bgr = None
        self.last_med = None
        self.last_edges = None
        self.applied_thresh = DEFAULT_THRESH
        self.frame_idx = 0
        self.log_rows = []
        self.video_writer = None
        self.stream_vga = False

        self.out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Results", "gui_golden_results")
        os.makedirs(self.out_dir, exist_ok=True)

        if embedded:
            self._build_tab()
        else:
            self._build_ui()
            self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_tab(self):
        toolbar = ttk.Frame(self.root)
        toolbar.pack(fill="x")
        for text, action in (("Open image", self.load_image), ("Open video", self.load_video),
                             ("Laptop camera", self.start_camera), ("Stop", self.stop_stream),
                             ("Save snapshot & CSV", self.save_snapshot)):
            ttk.Button(toolbar, text=text, command=action).pack(side="left", padx=(0, 4))

        options = ttk.Frame(self.root)
        options.pack(fill="x", pady=8)
        self.still_size = tk.StringVar(value="Native")
        self.var_vga = tk.BooleanVar(value=False)
        ttk.Label(options, text="Still image size").grid(row=0, column=0, sticky="w")
        size = ttk.Combobox(options, textvariable=self.still_size, state="readonly", width=8,
                            values=("Native", "480 px", "320 px", "200 px", "64 px", "VGA"))
        size.grid(row=0, column=1, sticky="w", padx=6)
        size.bind("<<ComboboxSelected>>", lambda event: self.refresh_static_image())
        ttk.Checkbutton(options, text="Video VGA", variable=self.var_vga).grid(row=0, column=2, sticky="w")
        self.var_noise = tk.DoubleVar(value=0.0)
        self.var_contrast = tk.DoubleVar(value=1.0)
        for col, label, var, low, high, step in (
                (0, "Salt & pepper noise", self.var_noise, 0, 0.10, 0.01),
                (2, "Contrast", self.var_contrast, 0.3, 1.0, 0.05)):
            ttk.Label(options, text=label).grid(row=1, column=col, sticky="sw")
            tk.Scale(options, from_=low, to=high, resolution=step, variable=var,
                     orient="horizontal", highlightthickness=0, length=120,
                     command=lambda value: self.refresh_static_image()).grid(row=1, column=col+1, sticky="ew")
            options.columnconfigure(col+1, weight=1)

        previews = ttk.Frame(self.root)
        previews.pack(fill="both", expand=True)
        previews.rowconfigure(0, weight=1)
        labels = []
        for col, title in enumerate(("Grayscale input", "Sobel + Otsu output")):
            previews.columnconfigure(col, weight=1, uniform="preview")
            panel = ttk.LabelFrame(previews, text=title, padding=4)
            panel.grid(row=0, column=col, sticky="nsew", padx=(0, 4) if col == 0 else (4, 0))
            label = ttk.Label(panel, anchor="center")
            label.place(relwidth=1, relheight=1)
            labels.append(label)
        self.lbl_input, self.lbl_output = labels
        self.preview_frames = None
        previews.bind("<Configure>", self._resize_previews)
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self.status_var, wraplength=560).pack(fill="x", pady=(6, 0))

    def _resize_previews(self, event):
        if self.preview_frames is not None and event.width > 1 and event.height > 1:
            self.root.after_idle(lambda: self._update_canvases(*self.preview_frames))

    def _build_ui(self):
        # Top Control Bar
        top_bar = tk.Frame(self.root, bg="#27272a", pady=10, padx=12)
        top_bar.pack(fill=tk.X)

        btn_style = {"font": ("Segoe UI", 10, "bold"), "bd": 0, "padx": 14, "pady": 6, "cursor": "hand2"}
        tk.Button(top_bar, text="📁 Open Image", bg="#2563eb", fg="white", command=self.load_image, **btn_style).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="🎬 Open Video", bg="#7c3aed", fg="white", command=self.load_video, **btn_style).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="📷 Laptop Camera (Live)", bg="#059669", fg="white", command=self.start_camera, **btn_style).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="⏹ Stop", bg="#dc2626", fg="white", command=self.stop_stream, **btn_style).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="💾 Save Snapshot & CSV", bg="#d97706", fg="white", command=self.save_snapshot, **btn_style).pack(side=tk.RIGHT, padx=4)

        # Parameters Bar
        param_bar = tk.Frame(self.root, bg="#1f1f23", pady=8, padx=12)
        param_bar.pack(fill=tk.X)

        tk.Label(param_bar, text="Median 3x3 | Sobel L1 | NMS | Exact Otsu",
                 bg="#1f1f23", fg="white").pack(side=tk.LEFT, padx=10)

        tk.Label(param_bar, text="Still image", bg="#1f1f23", fg="white").pack(side=tk.LEFT)
        self.still_size = tk.StringVar(value="Native")
        size_box = ttk.Combobox(param_bar, textvariable=self.still_size, state="readonly",
                                values=("Native", "480 px", "320 px", "200 px", "64 px", "VGA"), width=8)
        size_box.pack(side=tk.LEFT)
        size_box.bind("<<ComboboxSelected>>", lambda event: self.refresh_static_image())

        self.var_vga = tk.BooleanVar(value=False)
        tk.Checkbutton(param_bar, text="Video VGA", variable=self.var_vga,
                       bg="#1f1f23", fg="#e4e4e7", selectcolor="#27272a", activebackground="#1f1f23",
                       font=("Segoe UI", 10), command=self.refresh_static_image).pack(side=tk.LEFT, padx=12)

        tk.Label(param_bar, text="Salt & Pepper Noise:", bg="#1f1f23", fg="#a1a1aa", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(12, 4))
        self.var_noise = tk.DoubleVar(value=0.0)
        noise_scale = tk.Scale(param_bar, from_=0.0, to=0.10, resolution=0.01, orient=tk.HORIZONTAL,
                               variable=self.var_noise, bg="#1f1f23", fg="white", highlightthickness=0,
                               length=160, command=lambda v: self.refresh_static_image())
        noise_scale.pack(side=tk.LEFT, padx=4)

        tk.Label(param_bar, text="Contrast (1.0 = off):", bg="#1f1f23", fg="#a1a1aa", font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(12, 4))
        self.var_contrast = tk.DoubleVar(value=1.0)
        contrast_scale = tk.Scale(param_bar, from_=0.3, to=1.0, resolution=0.05, orient=tk.HORIZONTAL,
                                  variable=self.var_contrast, bg="#1f1f23", fg="white", highlightthickness=0,
                                  length=130, command=lambda v: self.refresh_static_image())
        contrast_scale.pack(side=tk.LEFT, padx=4)

        # Dual Display Area
        view_frame = tk.Frame(self.root, bg="#18181b", padx=12, pady=10)
        view_frame.pack(fill=tk.BOTH, expand=True)
        view_frame.columnconfigure(0, weight=1)
        view_frame.columnconfigure(1, weight=1)
        view_frame.rowconfigure(1, weight=1)

        tk.Label(view_frame, text="INPUT / NOISY GRAYSCALE", bg="#18181b", fg="#a1a1aa", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, pady=(0, 6))
        tk.Label(view_frame, text="PYTHON MODEL OUTPUT (SOBEL + OTSU)", bg="#18181b", fg="#38bdf8", font=("Segoe UI", 10, "bold")).grid(row=0, column=1, pady=(0, 6))

        self.lbl_input = tk.Label(view_frame, bg="#09090b", text="Select Image, Video, or Laptop Camera", fg="#52525b", font=("Segoe UI", 12))
        self.lbl_input.grid(row=1, column=0, sticky="nsew", padx=(0, 6))

        self.lbl_output = tk.Label(view_frame, bg="#09090b", text="Edge Output Preview", fg="#52525b", font=("Segoe UI", 12))
        self.lbl_output.grid(row=1, column=1, sticky="nsew", padx=(6, 0))

        # Status Bar
        self.status_var = tk.StringVar(value="Ready | Target Architecture: Cyclone III (256-bin gradient Otsu)")
        status_bar = tk.Label(self.root, textvariable=self.status_var, bg="#27272a", fg="#e4e4e7",
                              font=("Consolas", 10), anchor="w", padx=12, pady=6)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _np_to_photoimage(self, gray_img: np.ndarray, max_w: int = 570, max_h: int = 480, *, edges=False) -> tk.PhotoImage:
        h, w = gray_img.shape
        scale = min(max_w / w, max_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        if edges and scale < 1:
            # Each source edge contributes to one display cell, even for single-pixel contours.
            rows = np.arange(new_h, dtype=np.int64) * h // new_h
            cols = np.arange(new_w, dtype=np.int64) * w // new_w
            resized = np.maximum.reduceat(np.maximum.reduceat(gray_img, rows, axis=0), cols, axis=1)
        else:
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
            resized = cv2.resize(gray_img, (new_w, new_h), interpolation=interpolation)
        pgm_bytes = f"P5\n{new_w} {new_h}\n255\n".encode("ascii") + resized.tobytes()
        return tk.PhotoImage(data=pgm_bytes)

    def _reset_session(self):
        self.stop_stream()
        self.mode_source = None
        self.applied_thresh = DEFAULT_THRESH
        self.frame_idx = 0
        self.log_rows.clear()

    def stop_stream(self):
        self.running = False
        if getattr(self, "pending_frame", None) is not None:
            self.root.after_cancel(self.pending_frame)
            self.pending_frame = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            self._write_csv_log()
            self.status_var.set(f"Stream stopped. Saved video & results.csv in: {self.out_dir}")
        elif self.log_rows and self.mode_source == "camera":
            self._write_csv_log()
            self.status_var.set(f"Camera stopped. Saved stream_results.csv in: {self.out_dir}")

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif")])
        if not path:
            return
        self._reset_session()
        bgr = cv2.imread(path)
        if bgr is None:
            messagebox.showerror("Error", "Failed to read image file.")
            return
        self.mode_source = "image"
        self.current_bgr = bgr
        self.refresh_static_image()

    def refresh_static_image(self):
        if self.mode_source != "image" or self.current_bgr is None:
            return
        gray = bgr_to_gray_bt601(self.current_bgr)
        size = self.still_size.get()
        if size == "VGA":
            gray = cv2.resize(gray, (640, 480))
        elif size != "Native":
            h, w = gray.shape
            scale = min(1, int(size.split()[0]) / max(h, w))
            gray = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))),
                              interpolation=cv2.INTER_AREA)
        noisy = degrade(gray, self.var_noise.get(), self.var_contrast.get(), seed=STILL_NOISE_SEED)

        t0 = time.perf_counter()
        med, edges, thresh_n = process_frame_pipeline(noisy)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.last_med = med
        self.last_edges = edges
        self.applied_thresh = thresh_n

        self._update_canvases(noisy, edges)
        edge_px = int(np.count_nonzero(edges))
        valid_px = gray.size
        self.status_var.set(
            f"Image ({gray.shape[1]}x{gray.shape[0]}) | "
            f"Otsu T: {thresh_n} | Edges: {edge_px}/{valid_px} ({100*edge_px/valid_px:.2f}%) | Latency: {dt_ms:.2f} ms"
        )

    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4;*.avi;*.mov;*.mkv")])
        if not path:
            return
        self._reset_session()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open video file.")
            return
        self.mode_source = "video"
        self.stream_vga = self.var_vga.get()
        self.running = True
        self._init_video_recorder()
        self._process_stream_loop()

    def start_camera(self):
        self._reset_session()
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Laptop camera not found or busy by another app.")
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.mode_source = "camera"
        self.stream_vga = self.var_vga.get()
        self.running = True
        self._process_stream_loop()

    def _init_video_recorder(self):
        w = 640 if self.stream_vga else int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = 480 if self.stream_vga else int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        out_vid = os.path.join(self.out_dir, "output_stream_edges.mp4")
        self.video_writer = cv2.VideoWriter(out_vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), isColor=False)

    def _process_stream_loop(self):
        self.pending_frame = None
        if not self.running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.stop_stream()
            return

        bgr = cv2.resize(frame, (640, 480)) if self.stream_vga else frame
        gray = bgr_to_gray_bt601(bgr)
        noisy = degrade(gray, self.var_noise.get(), self.var_contrast.get(), seed=self.frame_idx)

        t0 = time.perf_counter()
        med, edges, next_thresh = process_frame_pipeline(noisy, self.applied_thresh)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.last_med = med
        self.last_edges = edges
        if self.video_writer is not None:
            self.video_writer.write(edges)

        edge_px = int(np.count_nonzero(edges))
        self.log_rows.append([self.frame_idx, self.applied_thresh, next_thresh, edge_px, f"{dt_ms:.2f}"])

        self._update_canvases(noisy, edges)
        fps_live = 1000.0 / max(dt_ms, 0.1)
        self.status_var.set(
            f"[{self.mode_source.upper()}] Frame #{self.frame_idx} | Applied Otsu T(N-1): {self.applied_thresh} -> Next T: {next_thresh} | "
            f"Edges: {edge_px} px | Frame Time: {dt_ms:.1f} ms ({fps_live:.1f} FPS)"
        )

        # Latch threshold from frame N-1 for frame N+1
        self.applied_thresh = next_thresh
        self.frame_idx += 1
        self.pending_frame = self.root.after(10, self._process_stream_loop)

    def _update_canvases(self, in_gray: np.ndarray, out_edge: np.ndarray):
        bounds = ()
        if getattr(self, "embedded", False):
            self.preview_frames = (in_gray, out_edge)
            bounds = (max(1, self.lbl_input.winfo_width()), max(1, self.lbl_input.winfo_height()))
        img1 = self._np_to_photoimage(in_gray, *bounds)
        img2 = self._np_to_photoimage(out_edge, *bounds, edges=True)
        self.lbl_input.configure(image=img1, text="")
        self.lbl_input.image = img1
        self.lbl_output.configure(image=img2, text="")
        self.lbl_output.image = img2

    def _write_csv_log(self):
        if not self.log_rows:
            return
        csv_path = os.path.join(self.out_dir, "stream_results.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Frame", "Applied_T_from_N_minus_1", "Next_T", "Edge_Pixels", "Latency_ms"])
            writer.writerows(self.log_rows)

    def save_snapshot(self):
        if self.last_edges is None:
            messagebox.showinfo("Info", "Nothing to save yet. Load an image or start camera/video first.")
            return
        ts = int(time.time())
        cv2.imwrite(os.path.join(self.out_dir, f"snap_{ts}_median.png"), self.last_med)
        cv2.imwrite(os.path.join(self.out_dir, f"snap_{ts}_edges.png"), self.last_edges)
        if self.mode_source == "image":
            with open(os.path.join(self.out_dir, f"snap_{ts}.csv"), "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Threshold", "Edge_Pixels", "Pixels"])
                writer.writerow([self.applied_thresh, np.count_nonzero(self.last_edges), self.last_edges.size])
        else:
            self._write_csv_log()
        messagebox.showinfo("Saved", f"Saved snapshot images and CSV log inside:\n{self.out_dir}")

    def _on_close(self):
        self.stop_stream()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = EdgeDetectorApp(root)
    root.mainloop()