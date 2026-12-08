"""Nonmedical synthetic shape CNN, with no patient input."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
LABELS = ('Circle', 'Square', 'Triangle')
ROOT = Path(__file__).resolve().parent

def sample(label, seed):
    if label not in LABELS or not isinstance(seed, int) or not 0 <= seed <= 2**32-1:
        raise ValueError('Invalid shape or seed')
    rng = np.random.default_rng(seed)
    im = Image.new('L', (32,32), 20)
    d = ImageDraw.Draw(im)
    x,y = rng.integers(12,21,size=2); r = int(rng.integers(7,11))
    if label == 'Circle': d.ellipse((x-r,y-r,x+r,y+r), fill=220)
    elif label == 'Square': d.rectangle((x-r,y-r,x+r,y+r), fill=220)
    else: d.polygon([(x,y-r),(x-r,y+r),(x+r,y+r)], fill=220)
    return np.clip(np.asarray(im,dtype=np.float32)+rng.normal(0,12,(32,32)),0,255).astype(np.uint8)

def preprocess(image):
    a = np.asarray(image)
    if a.shape != (32,32) or a.dtype != np.uint8: raise ValueError('Expected 32x32 uint8 grayscale image')
    return torch.from_numpy(a.copy()).float().unsqueeze(0).unsqueeze(0)/255

def model():
    return nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(1024,3))

def load_model(path=ROOT/'shape_model.pt'):
    net=model(); net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); return net.eval()

@torch.inference_mode()
def predict(net,image):
    p=net(preprocess(image)).softmax(1)[0].numpy()
    return dict(zip(LABELS,map(float,p)))
