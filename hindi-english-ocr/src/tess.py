import sys,os,subprocess,json,time; sys.path.insert(0,'src'); os.environ['OMP_THREAD_LIMIT']='1'
from common import *; from concurrent.futures import ThreadPoolExecutor
name,lang,psm,n=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
P,G=load(name); P,G=P[:n],G[:n]
def f(b):
    im=cv2.imdecode(np.frombuffer(b,np.uint8),0)
    if psm!='6':
        s=64/im.shape[0]; im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC); im=cv2.copyMakeBorder(im,16,16,16,16,cv2.BORDER_REPLICATE)
    r=subprocess.run(['tesseract','-','-','--tessdata-dir','data/tess','-l',lang,'--psm',psm],input=cv2.imencode('.png',im)[1].tobytes(),capture_output=True); return r.stdout.decode()
t=time.time()
with ThreadPoolExecutor(1) as e: out=list(e.map(f,P))
os.makedirs('out',exist_ok=True); json.dump(out,open(f'out/tess_{name}_{lang}.json','w'),ensure_ascii=False)
print('tesseract',name,lang,score(out,G),round(time.time()-t),'s',flush=True)
