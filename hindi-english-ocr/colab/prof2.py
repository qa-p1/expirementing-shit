import sys,time; sys.path.insert(0,'/content/ocr/src'); sys.argv=sys.argv[:1]
import torch,train
import torch.nn.functional as F
torch.backends.cudnn.benchmark=False
def step(net,opt,x,y):
    with torch.autocast('cuda',dtype=torch.bfloat16): z=net(x)
    lp=z.float().log_softmax(-1).transpose(0,1); b=x.shape[0]; L=F.ctc_loss(lp,y,torch.full((b,),lp.shape[0],device='cuda'),torch.full((b,),20,device='cuda')); L.backward(); opt.step(); opt.zero_grad()
def mk(): n=train.Net('/content/ocr/models/PP-OCRv6_small_rec_st',199).cuda().train(); return n,torch.optim.AdamW(n.parameters(),1e-4,fused=True)
def sp(net,opt,W=320,N=6):
    x=torch.randn(4915200//(48*W),1,48,W,device='cuda'); y=torch.randint(1,199,(x.shape[0],20),device='cuda'); step(net,opt,x,y); step(net,opt,x,y); torch.cuda.synchronize(); t=time.time()
    for _ in range(N): step(net,opt,x,y)
    torch.cuda.synchronize(); return round(x.shape[0]*N*W/320/(time.time()-t))
net,opt=mk(); print('plain',sp(net,opt),flush=True)
from torch.profiler import profile,ProfilerActivity as PA
x=torch.randn(256,1,48,320,device='cuda'); y=torch.randint(1,199,(256,20),device='cuda')
with profile(activities=[PA.CUDA,PA.CPU]) as p: step(net,opt,x,y); torch.cuda.synchronize()
print(p.key_averages().table(sort_by='self_cuda_time_total',row_limit=14,max_name_column_width=44)[:4500],flush=True)
R={}
def hook(name):
    def f(m,i,o): R[name]=(tuple(o.shape),m.groups,m.kernel_size)
    return f
for n,m in net.named_modules():
    if isinstance(m,torch.nn.Conv2d): m.register_forward_hook(hook(n))
net(x[:1]); print(*[f'{k[-40:]} {v}' for k,v in list(R.items())[:200] if v[0][2]*v[0][3]>1500][:26],sep='\n',flush=True)
t=time.time(); net,opt=mk(); net.bb=torch.compile(net.bb,dynamic=False); net.enc=torch.compile(net.enc,dynamic=False); print('compiled',sp(net,opt),'incl. compile sec',round(time.time()-t),flush=True)
