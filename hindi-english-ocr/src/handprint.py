"""tiny sorter: is this line handwriting or print? trained on our own shards, half of the pictures turned into hard black and white like old office scans. usage: handprint.py train"""
import sys,glob,random,os;sys.path.insert(0,'src');import numpy as np,cv2,torch,torch.nn as nn;from shard import Reader
class Sort(nn.Module):
    def __init__(s):
        super().__init__();c=lambda a,b,k=2:nn.Sequential(nn.Conv2d(a,b,3,k,1,bias=False),nn.BatchNorm2d(b),nn.ReLU());s.f=nn.Sequential(c(1,24),c(24,48),c(48,64,1),c(64,96),c(96,128));s.o=nn.Linear(256,1)
    def forward(s,x):x=s.f(x);return s.o(torch.cat([x.mean((2,3)),x.amax((2,3))],1))[:,0]
def prep(im,r=None):
    im=cv2.resize(im,(max(8,round(im.shape[1]*32/im.shape[0])),32),interpolation=cv2.INTER_AREA);w=im.shape[1]
    if w>256:a=r.randrange(w-255) if r else 0;im=im[:,a:a+256]
    lo,hi=np.percentile(im,2),np.percentile(im,90);im=np.clip((im.astype(np.float32)-lo)/max(20,hi-lo),0,1);o=np.ones((32,256),np.float32);o[:,:im.shape[1]]=im;return o
def load(p='data/office/sort.pt'):m=Sort();m.load_state_dict(torch.load(p));return m.eval()
if __name__=='__main__':
    H={'hand_en':3,'real_hand':5,'page_en':3,'notes_en':2,'gnhk':1,'hand_hi':1,'page_hi':1.5,'number':.7,'date':.7,'note_hi':1};P={'real_print':7,'print_en':2,'print_hi':1,'real_print_hi':1.5};r=random.Random(1);Q={}
    for f in ('redb_00','redb_01','v2_pageen_0','v2_pagehi_0','notes_0','gnhk','v2_forms_0','syn_000','imgur_00','v2_numt_0','date_0'):
        try:q=Reader('data/shards/'+f)
        except Exception as e:print(f,e);continue
        for k in set(q.k)&(set(H)|set(P)):
            I=[i for i,z in enumerate(q.k) if z==k];s=r.randrange(max(1,len(I)-2500));Q.setdefault(k,[]).extend(q.img(i) for i in I[s:s+2500])
    print({k:len(v) for k,v in Q.items()},flush=True)
    def one(D):
        k=r.choices(list(D),[D[x] for x in D])[0];im=r.choice(Q[k])
        if r.random()<.55:s=r.uniform(.45,1.1);im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);im=cv2.GaussianBlur(im,(3,3),0);t=np.percentile(im,3)+(np.percentile(im,85)-np.percentile(im,3))*r.uniform(.35,.75);im=((im>t)*255).astype(np.uint8)
        if r.random()<.3:cv2.line(im,(0,r.randrange(im.shape[0])),(im.shape[1],r.randrange(im.shape[0])),r.choice((0,90)),1)
        return prep(im,r)
    H={k:v for k,v in H.items() if k in Q};P={k:v for k,v in P.items() if k in Q};torch.manual_seed(0);torch.set_num_threads(4);m=Sort();o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=.01);N=420;sc=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,N);V=(torch.tensor(np.stack([one(H) for _ in range(400)]+[one(P) for _ in range(400)]))[:,None],torch.tensor([1.]*400+[0.]*400))
    for i in range(N):
        x=torch.tensor(np.stack([one(H) for _ in range(48)]+[one(P) for _ in range(48)]))[:,None];y=torch.tensor([1.]*48+[0.]*48);l=nn.functional.binary_cross_entropy_with_logits(m(x),y);o.zero_grad();l.backward();o.step();sc.step()
    m.eval()
    with torch.no_grad():z=m(V[0]).sigmoid();print('hand found at .9:',float((z[:400]>.9).float().mean()),'print called hand:',float((z[400:]>.9).float().mean()))
    torch.save(m.state_dict(),'data/office/sort.pt')
