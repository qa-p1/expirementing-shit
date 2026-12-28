import numpy as np,cv2,onnxruntime as ort
class Our:
    """our recogniser: grayscale 48px line -> text, confidence"""
    def __init__(s,p,t=2): o=ort.SessionOptions(); o.log_severity_level=4; o.intra_op_num_threads=t; s.s=ort.InferenceSession(p,o,providers=['CPUExecutionProvider']); s.c=['']+list(open(p.rsplit('.onnx',1)[0].replace('_int8','')+'.chars.txt',encoding='utf8').read().rstrip('\n'))
    def __call__(s,im):
        if im.ndim==3: im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        if im.shape[1]*48<40*im.shape[0]: n=int((56-im.shape[1]*48/im.shape[0])/2*im.shape[0]/48)+1; im=cv2.copyMakeBorder(im,0,0,n,n,cv2.BORDER_CONSTANT,value=int(np.percentile(im,85)))      # a lone mark needs paper around it
        w=max(8,min(2400,round(im.shape[1]*48/im.shape[0]))); im=cv2.resize(im,(w,48),interpolation=cv2.INTER_AREA if im.shape[0]>48 else cv2.INTER_CUBIC); im=cv2.copyMakeBorder(im,0,0,0,(-w)%8+8,cv2.BORDER_CONSTANT,value=127)
        p=s.s.run(None,{'x':((im.astype(np.float32)/255-.5)/.5)[None,None]})[0][0][:w//4+1]; k=p.argmax(1); o=[];q=[]
        for t,a in enumerate(k):
            if a and (t==0 or a!=k[t-1]): o.append(s.c[a]); q.append(p[t,a])
        return ''.join(o),float(np.mean(q)) if q else 0.
