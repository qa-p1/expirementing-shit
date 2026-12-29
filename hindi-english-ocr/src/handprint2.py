"""teach the sorter with 480 office lines marked by eye; every fifth one is kept back as a test"""
import sys,json,random;sys.path.insert(0,'src');import numpy as np,cv2,torch,torch.nn as nn,pyarrow.parquet as pq;from handprint import load,prep
P=[0,1,2,3,5,6,8,9,11,14,16,17,19,24,26,30,31,32,36,38,45,55,56,57,59,65,69,70,73,76,78,79,81,83,84,86,87,95,96,97,101,107,110,113,115,116,117,119,121,125,126,128,129,132,139,146,151,153,154,156,159,164,166,173,174,175,176,177,179,183,186,187,188,190,193,201,202,203,206,209,211,212,214,222,223,224,226,227,230,231,233,240,242,244,248,250,254,255,256,257,259,260,261,262,265,272,273,275,278,280,281,282,283,288,291,293,294,295,296,297,299,304,305,306,308,309,312,316,318,320,321,322,326,328,331,336,338,345,348,350,352,354,356,369,370,375,376,377,379,386,387,388,393,396,398,399,401,403,409,413,416,418,419,421,422,429,430,431,433,435,438,439,441,443,446,448,449,453,457,462,468,469,472,473,475,477,478,479]
SKIP={106,150,253,341,367,390,397,447,455,170};L=json.load(open('data/office/lab.json'));T={f:pq.read_table(f,columns=['png'])['png'].to_pylist() for f in {f for f,_ in L}};X=[(cv2.imdecode(np.frombuffer(T[f][i],np.uint8),0),float(n not in P)) for n,(f,i) in enumerate(L) if n not in SKIP];print('print',len(P),'of',len(L))
te=X[::5];tr=[x for i,x in enumerate(X) if i%5];r=random.Random(2);torch.manual_seed(0);torch.set_num_threads(2);m=load();B={v:[x for x,y in tr if y==v] for v in (0.,1.)}
def aug(im):
    s=r.uniform(.6,1.15);im=cv2.resize(im,None,fx=s*r.uniform(.85,1.15),fy=s,interpolation=cv2.INTER_AREA);h,w=im.shape
    if w>h*3 and r.random()<.5:a=r.randrange(w//3);im=im[:,a:a+r.randrange(w//2,w)]
    if r.random()<.4:im=cv2.GaussianBlur(im,(3,3),0)
    if r.random()<.3:im=im[r.randrange(1+h//10):]
    return prep(im,r)
xt=torch.tensor(np.stack([prep(x) for x,_ in te]))[:,None];yt=np.array([y for _,y in te])
def score():
    m.eval()
    with torch.no_grad():z=m(xt).sigmoid().numpy()
    return ' '.join(f'>{t}: hand kept {(z[yt==1]>t).mean():.2f} print kept {(z[yt==0]>t).mean():.2f};' for t in (.5,.8,.9))
print('before',score());o=torch.optim.AdamW(m.parameters(),6e-4,weight_decay=.03);N=260;sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,N)
for i in range(N):
    m.train();x=torch.tensor(np.stack([aug(r.choice(B[1.])) for _ in range(32)]+[aug(r.choice(B[0.])) for _ in range(32)]))[:,None];y=torch.tensor([.97]*32+[.03]*32);l=nn.functional.binary_cross_entropy_with_logits(m(x),y);o.zero_grad();l.backward();o.step();sc.step()
print('after',score());torch.save(m.state_dict(),'data/office/sort2.pt')
