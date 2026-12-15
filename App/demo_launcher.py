# free signals: https://194-242-56-10.sslip.io/m/gh
import math
import os
import queue
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

BASE = Path(__file__).resolve().parents[1]
PROJECT = BASE / "Cyclone3"
QUALITY_HOST = PROJECT / "USB_Blaster_Quality" / "host"
PYTHON = BASE / ".venv/Scripts/python.exe"
UART_PHOTO = QUALITY_HOST / "test.jpg"
HIDDEN = subprocess.CREATE_NO_WINDOW
ESP_VIEWER = "http://192.168.4.1"

class Launcher:
    def __init__(self, root):
        self.root = root
        root.title("Sobel + Otsu | ESP32-CAM and Cyclone III")
        root.geometry("740x585")
        root.minsize(620, 530)
        self.events = queue.Queue()
        self.process = None
        self.buttons = []
        self.stopping = self.closing = False
        self.message = tk.StringVar(value="Ready")
        main_tabs = ttk.Notebook(root)
        main_tabs.pack(fill="both", expand=True, padx=10, pady=10)
        esp = ttk.Frame(main_tabs)
        fpga = ttk.Frame(main_tabs)
        main_tabs.add(esp, text="ESP")
        main_tabs.add(fpga, text="FPGA")
        golden = ttk.Frame(main_tabs, padding=10)
        main_tabs.add(golden, text="Golden Model")
        self.golden_model = None
        def open_golden(event):
            if main_tabs.select() != str(golden) or self.golden_model is not None:
                return
            try:
                from golden_gui import EdgeDetectorApp
            except ImportError as exc:
                main_tabs.select(fpga)
                messagebox.showerror("Golden Model", f"{exc}\nInstall the packages in requirements.txt.", parent=root)
                return
            self.golden_model = EdgeDetectorApp(golden, embedded=True)
        main_tabs.bind("<<NotebookTabChanged>>", open_golden)
        main_tabs.select(fpga)

        esp_tabs = ttk.Notebook(esp)
        esp_tabs.pack(fill="both", expand=True, padx=10, pady=10)
        camera = ttk.Frame(esp_tabs, padding=14)
        esp_tabs.add(camera, text="Live Camera")
        camera.columnconfigure(1, weight=1)
        ttk.Label(camera, text="Connect this computer to the camera Wi-Fi, then open the live view.").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        for row, (label, value) in enumerate((
                ("Wi-Fi network", "Otsu-Cam"), ("Password", "Camera160"), ("Camera URL", ESP_VIEWER)), start=1):
            ttk.Label(camera, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
            entry = ttk.Entry(camera)
            entry.insert(0, value)
            entry.configure(state="readonly")
            entry.grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Button(camera, text="Open live camera", command=self.open_camera).grid(
            row=4, column=1, sticky="w", pady=(10, 0))

        self.tabs = ttk.Notebook(fpga)
        self.tabs.pack(fill="x", padx=10, pady=10)
        for name in ("Check FPGA", "Run Camera", "Run Simulation"):
            self.make_tab(name)

        bar = ttk.Frame(fpga)
        bar.pack(fill="x", padx=12)
        ttk.Label(bar, textvariable=self.message, wraplength=490).pack(side="left")
        self.stop = ttk.Button(bar, text="Stop", command=self.cancel, state="disabled")
        self.stop.pack(side="right")
        self.preview = ttk.Button(bar, text="Open result", command=self.open_result, state="disabled")
        self.preview.pack(side="right", padx=5)
        box = ttk.LabelFrame(fpga, text="Output", padding=5)
        box.pack(fill="both", expand=True, padx=10, pady=8)
        self.log = tk.Text(box, height=8, wrap="word", font=("Consolas", 9), state="disabled")
        scroll = ttk.Scrollbar(box, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(75, self.poll)

    def open_camera(self):
        try:
            if webbrowser.open_new_tab(ESP_VIEWER):
                return
        except (OSError, webbrowser.Error):
            pass
        messagebox.showerror("Camera viewer", f"Open {ESP_VIEWER} in your browser.", parent=self.root)

    def make_tab(self, name):
        page = ttk.Frame(self.tabs, padding=10)
        page.columnconfigure(1, weight=1)
        self.tabs.add(page, text="Legacy UART simulation (160 x 120)" if name == "Run Simulation" else name)
        values = {}
        row = 0
        def field(key, label, default, choices=None, picker=None):
            nonlocal row
            variable = values[key] = tk.StringVar(value=default)
            ttk.Label(page, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10))
            if choices is None:
                widget = ttk.Entry(page, textvariable=variable)
            else:
                widget = ttk.Combobox(page, textvariable=variable, values=choices,
                                      state="readonly")
            widget.grid(row=row, column=1, sticky="ew", pady=2)
            if picker:
                def browse():
                    chosen = picker(parent=self.root)
                    if chosen:
                        variable.set(chosen)
                ttk.Button(page, text="Browse...", command=browse).grid(row=row, column=2, padx=4)
            row += 1

        if name == "Run Simulation":
            field("project", "Project folder", str(PROJECT), picker=filedialog.askdirectory)
            field("source", "Input image or video", str(UART_PHOTO), picker=filedialog.askopenfilename)
            field("limit", "Video frame limit (0 = whole video)", "3")
            field("fps", "Video sample FPS (0 = source rate)", "0")
        else:
            check = name == "Check FPGA"

            field("source", "Image, video or camera index", str(QUALITY_HOST / "E-JUST-logo.jpg") if check else "0", picker=filedialog.askopenfilename)

            field("frames", "Frames (0 = full clip or continuous camera)", "1" if check else "0")
            if check:
                field("mode", "User SW0 position", "edges (open)", choices=["edges (open)", "mag (closed)"])
            flags = ttk.Frame(page)
            flags.grid(row=row, columnspan=3, sticky="w")
            values["display"] = tk.BooleanVar(value=True)
            ttk.Checkbutton(flags, text="Show FPGA result", variable=values["display"]).pack(side="left")
            row += 1
            hint = ("Check FPGA: program cyclone3_jtag_quality.sof (006EEA69). Match SW0 to the mode above." if check else
                    "Live FPGA edges: program video160.sof for faster motion or bulk_video.sof for 320 x 240. Enter 0 for the laptop camera or browse to a video. Press Q in the preview to stop.")
            ttk.Label(page, text=hint,
                      wraplength=575).grid(row=row, columnspan=3, sticky="w")
            row += 1
        btn = ttk.Button(page, text=name, command=lambda: self.start(name, {k:v.get() for k,v in values.items()}))
        btn.grid(row=row, columnspan=3, sticky="w", pady=(8, 0))
        self.buttons.append(btn)

    def open_result(self):
        try:
            os.startfile(self.result_path)
        except OSError as exc:
            self.message.set(str(exc))

    def start(self, name, v):
        if self.process:
            return
        self.preview.configure(state="disabled")
        self.result_path = None
        cmd = [str(PYTHON if PYTHON.exists() else sys.executable), "-u"]
        source = v["source"].strip()
        try:
            simulation = name == "Run Simulation"
            if (simulation or not source.isdigit()) and not Path(source).is_file():
                raise ValueError("Choose an existing source file or enter a camera index for a hardware run.")
            if simulation:
                if not (Path(v["project"]) / "02_fpga_rtl").is_dir():
                    raise ValueError("Choose the project folder containing 02_fpga_rtl.")
                fps = float(v["fps"])
                if not v["limit"].isdecimal() or not math.isfinite(fps) or fps < 0:
                    raise ValueError("Enter a nonnegative frame limit and sample rate.")
                cmd += [str(PROJECT / "04_simulation/rehearse.py"), "--project", v["project"], "--image", source, "--frames", v["limit"], "--fps", v["fps"]]
            else:
                if not v["frames"].isdigit():
                    raise ValueError("Enter a nonnegative frame limit.")
                if name == "Run Camera":
                    cmd += [str(PROJECT / "FPGA_Bulk_Video/host/live_video.py"), source, "--frames", v["frames"]]
                else:
                    cmd += [str(QUALITY_HOST / "send_image.py"), source,
                            "--mode", v["mode"].split()[0], "--frames", v["frames"]]
                if not v["display"]:
                    cmd.append("--no-display")
            proc = subprocess.Popen(cmd, cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, text=True, errors="replace", creationflags=HIDDEN)
        except (ValueError, OSError) as exc:
            self.message.set(str(exc))
            return
        self.process = proc
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.message.set(name + " running...")
        self.stop.configure(state="normal")
        for b in self.buttons:
            b.configure(state="disabled")
        def read():
            failure = ""
            last = ""
            result = None
            for line in proc.stdout:
                self.events.put(("line", line))
                message = line.strip()
                if not message:
                    continue
                last = message
                if "TB_RESULT: FAIL" in message or message.startswith("# MISMATCH") and not failure:
                    failure = message.lstrip("# ")
                if not simulation and message.startswith("RESULT: "):
                    result = Path(message.removeprefix("RESULT: "))
                elif simulation and "Saved " in message:
                    result = Path(message.rsplit("Saved ", 1)[1])
            rc = proc.wait()
            if not simulation and last.startswith("RUN STOPPED:"):
                status = last
                result = None
            elif rc != 0:
                status = last if last.startswith("CHECK FAIL:") else "Failed: " + (failure or last or f"Process exited with code {rc}.")
                result = None
            elif not simulation and not last.startswith("RUN PASS:"):
                status = "Incomplete run: no final verification summary. See Output."
                result = None
            elif result is None or not result.is_absolute() or not result.is_file():
                status = "The run did not produce a result file. See Output."
                result = None
            else:
                status = "Legacy UART simulation passed." if simulation else last
            self.events.put(("done", (status, result)))
        threading.Thread(target=read, daemon=True).start()

    def poll(self):
        for _ in range(150):
            try:
                kind, item = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "line":
                self.log.configure(state="normal")
                self.log.insert("end", item)
                if int(self.log.index("end-1c").split(".")[0]) > 2000:
                    self.log.delete("1.0", "101.0")
                self.log.see("end")
                self.log.configure(state="disabled")
            else:
                status, result = item
                self.process = None
                self.stop.configure(state="disabled")
                for b in self.buttons:
                    b.configure(state="normal")
                if self.stopping:
                    self.message.set("Stopped")
                else:
                    self.message.set(status)
                    if result is not None:
                        self.result_path = result
                        self.preview.configure(state="normal")
                self.stopping = False
                if self.closing:
                    self.root.destroy()
                    return
        self.root.after(75, self.poll)

    def cancel(self):
        if self.process and self.process.poll() is None and not self.stopping:
            self.stopping = True
            self.message.set("Stopping...")
            self.stop.configure(state="disabled")
            subprocess.Popen(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                             creationflags=HIDDEN, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def close(self):
        if self.golden_model is not None:
            self.golden_model.stop_stream()
        if self.process:
            self.closing = True
            self.cancel()
        else:
            self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    Launcher(root)
    root.mainloop()

