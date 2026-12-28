"""one trained checkpoint -> Max (everything) and Mini Pini (without the extra depth). usage: split3.py CKPT OUTPREFIX"""
import sys,torch
z=torch.load(sys.argv[1],map_location='cpu',weights_only=True);torch.save(z,sys.argv[2]+'_max.pt');z['ema']={k:v for k,v in z['ema'].items() if not k.startswith('deep.')};torch.save(z,sys.argv[2]+'_mini.pt');print(len(z['ema']))
