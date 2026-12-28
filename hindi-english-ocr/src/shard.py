"""Shard = concatenated grayscale JPEGs (height 48) + offsets/widths/labels. Small and fast to load."""
import numpy as np,cv2,json,os
H=48; MAXW=1600
def fit(im,h=H):
    if im.ndim==3: im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    w=max(8,min(MAXW,round(im.shape[1]*h/im.shape[0]))); return cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA if im.shape[0]>h else cv2.INTER_CUBIC)
class Writer:
    def __init__(s,path): s.p=path; s.b=[]; s.t=[]; s.w=[]; s.k=[]
    def add(s,im,text,kind,q=88):
        im=fit(im); s.b.append(cv2.imencode('.jpg',im,[1,q])[1].tobytes()); s.t.append(text); s.w.append(im.shape[1]); s.k.append(kind)
    def close(s):
        off=np.cumsum([0]+[len(x) for x in s.b]); open(s.p+'.bin','wb').write(b''.join(s.b)); np.savez(s.p+'.npz',off=off,w=np.array(s.w,np.int32)); json.dump(dict(t=s.t,k=s.k),open(s.p+'.json','w'),ensure_ascii=False); return len(s.t)
class Reader:
    def __init__(s,path): s.b=np.memmap(path+'.bin',np.uint8,'r'); z=np.load(path+'.npz'); s.off,s.w=z['off'],z['w']; j=json.load(open(path+'.json')); s.t,s.k=j['t'],j['k']
    def img(s,i): return cv2.imdecode(np.asarray(s.b[s.off[i]:s.off[i+1]]),0)
def pad(im):
    """a lone mark needs paper around it"""
    if im.shape[1]*48>=40*im.shape[0]: return im
    n=int((56-im.shape[1]*48/im.shape[0])/2*im.shape[0]/48)+1; return cv2.copyMakeBorder(im,0,0,n,n,cv2.BORDER_CONSTANT,value=int(np.percentile(im,85)))
