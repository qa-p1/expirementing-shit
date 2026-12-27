import sys;sys.path.insert(0,'src')
from shard import *;import random
r=Reader(sys.argv[1]); n=len(r.t); S=np.full((20*66,1500),255,np.uint8); I=random.Random(int(sys.argv[3]) if len(sys.argv)>3 else 0).sample(range(n),40)
for j,i in enumerate(I): im=r.img(i)[:,:740]; y,x=j//2*66,j%2*750; S[y:y+48,x:x+im.shape[1]]=im
cv2.imwrite(sys.argv[2],S); print([(r.k[i],r.t[i]) for i in I])
