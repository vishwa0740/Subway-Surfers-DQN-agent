import cv2
import numpy as np
import mss
from collections import deque
def cf():
    mon={"top":100,"left":100,"width":800,"height":600}#define dimensian/bounding box
    with mss.mss() as cam:#screen capture
        rc=cam.grab(mon)#os level screen capture in byts
        fm=np.array(rc)#convert raw bytes to array
        cc=cv2.cvtColor(fm,cv2.COLOR_BGRA2BGR)#color rgb->bgra->bgr
    return cc

def pf(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)#colours to greyscale
    rs=cv2.resize(gray,(84,84),interpolation=cv2.INTER_AREA)#downsampling 600x800 -> 84x84
    norm=rs.astype(np.float32)/255.00#unit 8bit to float [0,255]->[0.0,1.0]
    return norm

class Framestacker:
    def __init__(self,size=4):
        self.size=size
        self.frames=deque([],maxlen=size)
    def reset(self,initial):
        for _ in range(self.size):
            self.frames.append(initial)
        return np.stack(self.frames,axis=-1)
    def update(self,nframe):
        self.frames.append(nframe)
        return np.stack(self.frames,axis=-1)

if __name__=="__main__":
    rf=cf()
    proc=pf(rf)
    stack=Framestacker(size=4)
    tensor=stack.reset(proc)
    print(f"Single frame: {proc.shape}")
    print(f"Stacked frames: {tensor.shape}")
    print(f"No. of temproral changes: {tensor.shape[2]}")
