"""throw out sideways words, writers whose answers do not belong to their pictures, and single misfits. usage: sslclean.py IN OUT"""
import sys,json;sys.path.insert(0,'src');from shard import *;from ourrec import Our;import rapidfuzz.distance.Levenshtein as L
q=Reader(sys.argv[1]);r=Our('exp/s3_int8.onnx',1);n=len(q.t);d=np.zeros(n);side=np.zeros(n,bool)
for i in range(n):
    im=q.img(i);t=q.t[i];side[i]=len(t)>=2 and im.shape[1]<24*min(3,len(t))*.8 and im.shape[1]<40
    if not side[i]:g=r(im)[0];d[i]=L.normalized_distance(g.lower().replace(' ',''),t.lower().replace(' ','')) if g or t else 0
ok=~side;b=((d>.6)&ok).astype(float);k=np.ones(121);dens=np.convolve(b,k,'same')/np.maximum(1,np.convolve(ok.astype(float),k,'same'));bad=(dens>.18)|(d>.7)|side
W=Writer(sys.argv[2])
for i in np.where(~bad)[0]:W.b.append(bytes(q.b[q.off[i]:q.off[i+1]]));W.t.append(q.t[i]);W.w.append(int(q.w[i]));W.k.append(q.k[i])
print(sys.argv[1],n,'sideways',int(side.sum()),'misfits',int(((d>.7)&ok).sum()),'in shifted stretches',int((dens>.18).sum()),'kept',W.close(),flush=True)
