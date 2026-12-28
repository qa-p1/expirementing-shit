"""very narrow crops (a lone danda, one letter) with blank paper around them, as the reader now sees them -> data/hold4/short_0"""
import sys,os,random,collections;sys.path.insert(0,'src');import cv2,numpy as np;from shard import Reader,Writer
os.makedirs('data/hold4',exist_ok=True);r=random.Random(9);W=Writer('data/hold4/short_0');C=collections.Counter()
for s in('mozhi','hiw_00','hiw_01','hiw_02','imgur_00','imgur_01','imgur_02'):
    R=Reader('data/shards/'+s)
    for i in range(len(R.t)):
        w=int(R.w[i])
        if w>=40: continue
        im=R.img(i);bg=int(np.percentile(im,85))
        for _ in range(3 if R.t[i] in '।|' else 1):
            a,b=r.randint(8,30),r.randint(8,30);q=cv2.copyMakeBorder(im,0,0,a,b,cv2.BORDER_CONSTANT,value=max(0,min(255,bg+r.randint(-4,4))));W.add(q,R.t[i],'short');C[R.t[i]]+=1
W.close();print(sum(C.values()),C.most_common(25))
