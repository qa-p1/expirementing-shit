import sys,time; sys.path.insert(0,'/content/ocr/src'); sys.argv=sys.argv[:1]
import torch,train
import torch.nn.functional as F
torch.backends.cudnn.benchmark=False
def step(net,opt,x,y):
    with torch.autocast('cuda',dtype=torch.bfloat16): z=net(x)
    lp=z.float().log_softmax(-1).transpose(0,1); b=x.shape[0]; F.ctc_loss(lp,y,torch.full((b,),lp.shape[0],device='cuda'),torch.full((b,),20,device='cuda')).backward(); opt.step(); opt.zero_grad()
for name,bs in(('small',256),('small',768),('medium',256),('medium',448)):
    n=train.Net(f'/content/ocr/models/PP-OCRv6_{name}_rec_st',199).cuda().train(); o=torch.optim.AdamW(n.parameters(),1e-4,fused=True); x=torch.randn(bs,1,48,320,device='cuda'); y=torch.randint(1,199,(bs,20),device='cuda')
    try:
        torch.cuda.reset_peak_memory_stats()
        for _ in range(4): step(n,o,x,y)
        torch.cuda.synchronize(); t=time.time()
        for _ in range(10): step(n,o,x,y)
        torch.cuda.synchronize(); print(name,bs,round(bs*10/(time.time()-t)),'img/s',round(torch.cuda.max_memory_allocated()/1e9,1),'GB',flush=True)
    except Exception as e: print(name,bs,type(e).__name__,flush=True)
    del n,o; torch.cuda.empty_cache()
