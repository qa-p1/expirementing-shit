"""average of several checkpoints. usage: soup.py OUT CKPT.."""
import sys,torch
Z=[torch.load(f,map_location='cpu') for f in sys.argv[2:]];E=[z['ema'] for z in Z];o={k:(sum(e[k].float() for e in E)/len(E)).to(E[0][k].dtype) if E[0][k].is_floating_point() else E[-1][k] for k in E[0]}
torch.save({**Z[-1],'ema':o},sys.argv[1]);print(sys.argv[1],len(E),'averaged')
