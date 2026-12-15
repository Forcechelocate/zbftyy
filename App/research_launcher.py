# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Compatibility entry point for earlier Application-Demo shortcuts."""
import tkinter as tk

from demo_launcher import Launcher


if __name__ == "__main__":
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
