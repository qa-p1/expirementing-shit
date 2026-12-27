import sys,time; sys.path.insert(0,'/content/ocr/src'); sys.argv=sys.argv[:1]
import torch,train,glob
import torch.nn.functional as F
if __name__=='__main__':
    t0=time.time(); fs=sorted(f[:-4] for f in glob.glob('/content/ocr/data/shards/*.npz')); dl=iter(torch.utils.data.DataLoader(train.Data(fs,{'skip':0.},4000000,1),batch_size=None,num_workers=11,prefetch_factor=6)); 
    next(dl); print('first batch',round(time.time()-t0,1),flush=True); t0=time.time(); n=k=0
    while time.time()-t0<14: x,t=next(dl); n+=len(t); k+=1
    print('LOADER',round(n/(time.time()-t0)),'img/s',k,'batches',flush=True)
    for bm in (True,False):
        for cl in (True,False):
            torch.backends.cudnn.benchmark=bm; net=train.Net('/content/ocr/models/PP-OCRv6_small_rec_st',199).cuda(); net=net.to(memory_format=torch.channels_last if cl else torch.contiguous_format); opt=torch.optim.AdamW(net.parameters(),1e-4,fused=True)
            for i in range(8):
                if i==3: torch.cuda.synchronize(); t0=time.time()
                x=torch.randn(256,1,48,320,device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16): z=net(x)
                lp=z.float().log_softmax(-1).transpose(0,1); L=F.ctc_loss(lp,torch.randint(1,199,(256,20),device='cuda'),torch.full((256,),lp.shape[0],device='cuda'),torch.full((256,),20,device='cuda')); L.backward(); opt.step(); opt.zero_grad()
            torch.cuda.synchronize(); print('GPU bench',bm,'chlast',cl,round(256*5/(time.time()-t0)),'img/s',round(torch.cuda.max_memory_allocated()/1e9,1),'GB',flush=True)
