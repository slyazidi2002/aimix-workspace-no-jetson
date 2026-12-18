"""Small synthetic software fixtures. No patient data or detector modifications.

Full-canvas patterns deliberately exercise explicit full-frame research fallback;
they are not ultrasound simulations or evidence of segmentation/clinical accuracy.
"""
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
FPS=15
H,W=64,96

def write(name,frames):
    path=ROOT/(name+'.mp4')
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(W,H))
    if not writer.isOpened():raise RuntimeError('OpenCV mp4v encoder unavailable')
    for f in frames:writer.write(cv2.cvtColor(np.clip(f,0,255).astype('uint8'),cv2.COLOR_GRAY2BGR))
    writer.release()
    print(path.name,len(frames),flush=True)

def make(seconds=12):
    return np.random.default_rng(1701).integers(40,211,(int(seconds*FPS),H,W),dtype=np.uint8)

def main():
    for seconds in (5,7,9,10,12):write('duration_'+str(seconds)+'s',make(seconds))
    for name,lo,hi in [('persistent_dark',1,8),('persistent_bright',235,251)]:
        write(name,np.random.default_rng(812).integers(lo,hi,(180,H,W),dtype=np.uint8))
    for name,lo,hi in [('short_dark',1,5),('short_bright',235,251)]:
        f=make();f[30:36]=np.random.default_rng(813).integers(lo,hi,(6,H,W),dtype=np.uint8);write(name,f)
    f=make();f[30:60]=0;write('blackout',f)
    write('exact_repeat',np.full((180,H,W),120,np.uint8))
    f=make();f[30:60]=np.random.default_rng(814).integers(124,129,(30,H,W),dtype=np.uint8);write('low_contrast',f)
    f=make();ramp=np.broadcast_to(np.linspace(40,210,W),(H,W))
    for i in range(30,60):f[i]=np.clip(ramp+2*np.sin(i),0,255)
    write('low_detail',f)
    f=make()
    for i in range(len(f)):f[i]=cv2.GaussianBlur(f[i],(0,0),3)
    write('whole_recording_blur',f)

if __name__=='__main__':main()
