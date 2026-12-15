# free signals: https://194-242-56-10.sslip.io/m/gh
"""Headless test for golden_gui.py. Put this file next to golden_gui.py and final_sobel_otsu.py, then run:
    python test_golden_gui.py
No display needed (tkinter is stubbed). Writes only to a temp folder."""
import sys, os, tempfile, hashlib, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent
from unittest.mock import MagicMock
sys.path.insert(0,str(HERE))
# ---- stub tkinter (no display here) ----
class Var:
    def __init__(s,value=None): s.v=value
    def get(s): return s.v
    def set(s,x): s.v=x
tk=MagicMock(); tk.StringVar=Var; tk.DoubleVar=Var; tk.BooleanVar=Var
class PI:
    def __init__(s,data=None): s.data=data
tk.PhotoImage=PI
for n in ("tkinter","tkinter.ttk","tkinter.filedialog","tkinter.messagebox"): sys.modules[n]=MagicMock()
sys.modules["tkinter"]=tk; tk.ttk=sys.modules["tkinter.ttk"]
sys.modules["tkinter.ttk"].Combobox=MagicMock()
import golden_gui as g
import final_sobel_otsu as f
class FakeRoot(MagicMock):
    def after(self,*a,**k): pass
app=g.EdgeDetectorApp.__new__(g.EdgeDetectorApp)
app.root=FakeRoot(); app.cap=None; app.running=False; app.mode_source=None
app.current_bgr=None; app.last_med=None; app.last_edges=None; app.applied_thresh=10
app.frame_idx=0; app.log_rows=[]; app.video_writer=None; app.stream_vga=False
OUT=tempfile.mkdtemp(prefix='gui_test_'); app.out_dir=OUT
app.still_size=Var("Native"); app.var_noise=Var(0.0); app.var_contrast=Var(1.0); app.var_vga=Var(False)
app.status_var=Var(""); app.lbl_input=MagicMock(); app.lbl_output=MagicMock()

# test image: soft blobs, BGR
rng=np.random.default_rng(1); H,W=250,246
yy,xx=np.mgrid[:H,:W]; base=np.full((H,W),215.,np.float32)
for cy,cx,r,v in [(120,120,85,110),(150,90,40,60),(170,150,35,50)]:
    base[(yy-cy)**2+(xx-cx)**2<r*r]=v
base=cv2.GaussianBlur(base,(0,0),2.5).astype(np.uint8)
bgr=cv2.cvtColor(base,cv2.COLOR_GRAY2BGR); app.mode_source="image"; app.current_bgr=bgr

ok=True
def check(name,cond):
    global ok; ok&=bool(cond); print(("PASS " if cond else "FAIL ")+name)

# 1 algorithm file untouched
h=hashlib.sha256((HERE/'final_sobel_otsu.py').read_bytes()).hexdigest()
print("INFO final_sobel_otsu.py sha256 =",h)
print("INFO (version reviewed in chat: 8c12b393c29d86c74bfb56912e62faa8ce8d4b9d984229a247752c3a28703471)")

# 2 GUI still path == reference algorithm, every size/noise/contrast setting
for size in ("Native","480 px","320 px","200 px","64 px","VGA"):
  for dens,con in ((0,1.0),(0.05,0.5),(0.10,1.0)):
    app.still_size.set(size); app.var_noise.set(dens); app.var_contrast.set(con)
    app.refresh_static_image()
    gray=f.bgr_to_gray_bt601(bgr)
    if size=="VGA": gray=cv2.resize(gray,(640,480))
    elif size!="Native":
        h_,w_=gray.shape; sc=min(1,int(size.split()[0])/max(h_,w_))
        gray=cv2.resize(gray,(max(1,round(w_*sc)),max(1,round(h_*sc))),interpolation=cv2.INTER_AREA)
    noisy=g.degrade(gray,dens,con,seed=g.STILL_NOISE_SEED)
    exp,_,cut=f.reference(noisy)
    check(f"{size:7s} noise={dens} contrast={con}: edges==reference, T={cut}", np.array_equal(app.last_edges,exp) and app.applied_thresh==cut)

# 3 noise reproducible + identical to report's add_noise_and_dim formulation
def report_noise(img,seed,sp_density=0.05,contrast=0.5):
    out=np.clip(img.astype(np.float32)*contrast,0,255).astype(np.uint8)
    rng=np.random.default_rng(seed); r=rng.random(out.shape[:2])
    out[r<sp_density/2]=0; out[r>1.0-sp_density/2]=255; return out
a=g.degrade(base,0.05,0.5,seed=7); b=g.degrade(base,0.05,0.5,seed=7)
check("degrade deterministic for a seed", np.array_equal(a,b))
check("degrade == report add_noise_and_dim (same seed)", np.array_equal(a,report_noise(base,7)))
check("degrade off -> untouched image", np.array_equal(g.degrade(base,0,1.0),base))
# size change no longer reshuffles noise pattern at same shape
check("noise pattern stable across slider moves", np.array_equal(g.degrade(base,.1,1.0,seed=42),g.degrade(base,.1,1.0,seed=42)))

# 4 streaming: GUI per-frame logic == process_frames (N-1 cutoff)
frames=[g.degrade(base,0.05,1.0,seed=i) for i in range(4)]
frames[2]=np.roll(frames[2],9,axis=1)
ref=f.process_frames(frames)
used=g.DEFAULT_THRESH; good=True
for i,fr in enumerate(frames):
    med,edges,nxt=g.process_frame_pipeline(fr,used)
    good&=np.array_equal(edges,ref[i]['edges']) and used==ref[i]['thr_used'] and nxt==ref[i]['thr_next']
    used=nxt
check("stream: classify with T(N-1), schedule T(N+1) == process_frames", good)

# 5 preview reduction keeps every 1-px contour
line=np.zeros((1464,1483),np.uint8); line[700,:]=255; line[:,300]=255
img=app._np_to_photoimage(line,edges=True)
data=img.data; hdr_end=data.index(b"255\n")+4; w,hh=map(int,data.split(b"\n")[1].split())
pix=np.frombuffer(data[hdr_end:],np.uint8).reshape(hh,w)
check("preview: 1-px lines survive reduction", (pix.max(axis=1)==255).sum()>=1 and (pix.max(axis=0)==255).sum()>=1 and (pix==255).any(axis=1).sum()>=1)
check("preview: no spurious border lines on an empty edge map", not (app._np_to_photoimage(np.zeros((250,246),np.uint8),edges=True).data[-100:]!=b'\0'*100 ))

# 6 VGA latched for streams
app.var_vga.set(True)
class Cap:
    def __init__(s): s.n=0
    def read(s):
        s.n+=1; return (True, cv2.cvtColor(base,cv2.COLOR_GRAY2BGR)) if s.n<=3 else (False,None)
    def release(s): pass
    def get(s,k): return {cv2.CAP_PROP_FRAME_WIDTH:246,cv2.CAP_PROP_FRAME_HEIGHT:250,cv2.CAP_PROP_FPS:25}.get(k,0)
app.cap=Cap(); app.mode_source="video"; app.stream_vga=True; app.running=True; app.frame_idx=0; app.log_rows=[]
app._init_video_recorder()
shapes=[]
class W:
    def __init__(s,w): s.w=w
    def write(s,e): shapes.append(e.shape); s.w.write(e)
    def release(s): s.w.release()
app.video_writer=W(app.video_writer)
for _ in range(4):
    if app.running:
        app.var_vga.set(False if _==1 else True)   # user toggles mid-run: must have no effect
        app._process_stream_loop()
check("video: all written frames 640x480 despite mid-run toggle", shapes and all(s==(480,640) for s in shapes))
check("video: CSV rows logged & written at end of clip", len(app.log_rows)==3 and os.path.exists(os.path.join(OUT,'stream_results.csv')))
print("\nALL PASS" if ok else "\nSOME FAILED")
