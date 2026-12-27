"""label real English note lines with the big model + dictionary. usage: notes_label.py CKPT OUT [--test]   env HF"""
import sys,os,re,glob;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));av=sys.argv[1:];sys.argv=sys.argv[:1]
import torch,numpy as np,cv2,train;from common import norm,score;from shard import Reader,Writer,fit;from lexdec import Lex;from multiprocessing import Pool
cs=[''];root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));L=None
def init():
    global L,cs;L=Lex(root+'/exp/words.bin',.2);cs=['']+list(open(root+'/data/charset.txt',encoding='utf8').read().rstrip('\n'))
def one(P):
    P=P.astype(np.float64);k=P.argmax(1);t=[i for i,a in enumerate(k) if a and (i==0 or a!=k[i-1])];g=''.join(cs[k[i]] for i in t);q=np.array([P[i,k[i]] for i in t]) if t else np.zeros(1);d=L(P,cs);w=re.findall(r"[A-Za-z][A-Za-z']+",d);kn=np.mean([L.d.get(x) is not None or L.d.get(x.lower()) is not None for x in w]) if w else 0.
    return d,g,float(q.mean()),float(q.min()),float(kn),len(w)
def ok(r,m,lo): d,g,c,mn,kn,n=r;return len(d.replace(' ',''))>=3 and n>0 and kn>=.99 and c>=m and mn>=lo
def main():
    dev='cuda' if torch.cuda.is_available() else 'cpu';z=torch.load(av[0],map_location='cpu',weights_only=True);n=train.Net(root+'/models/'+os.environ['HF'],len(z['cs'])+1);n.load_state_dict(z['ema']);n.to(dev).eval()
    def probs(I):
        o=sorted(range(len(I)),key=lambda i:I[i].shape[1]);R=[None]*len(I);g=[]
        for i in o:
            if g and len(g[-1])<64 and I[g[-1][0]].shape[1]//32==I[i].shape[1]//32: g[-1].append(i)
            else: g.append([i])
        for q in g:
            W=(max(I[i].shape[1] for i in q)+15)//8*8;x=np.full((len(q),48,W),127,np.uint8)
            for k,i in enumerate(q): x[k,:,:I[i].shape[1]]=I[i]
            with torch.no_grad(),torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'): p=n(((torch.from_numpy(x).to(dev).float()/255-.5)/.5)[:,None])
            p=p.float().softmax(-1).cpu().numpy()
            for k,i in enumerate(q): R[i]=p[k][:I[i].shape[1]//4+1]
        return R
    with Pool(int(os.environ.get('NP','4')),init) as pool:
        if '--test' in av:
            import pyarrow.parquet as pq;t=pq.read_table(root+'/data/test/hand_en_wild.parquet').to_pydict();N=int(os.environ.get('N','1000'));r=pool.map(one,probs([fit(cv2.imdecode(np.frombuffer(b,np.uint8),0)) for b in t['png'][:N]]),16);G=t['text'][:N];print('plain',score([x[1] for x in r],G),'dictionary',score([x[0] for x in r],G))
            for m,lo in((.8,.2),(.9,.3),(.93,.4),(.95,.5),(.97,.6)):
                k=[i for i in range(len(r)) if ok(r[i],m,lo)]
                if k: print(f'conf {m}/{lo}: {100*len(k)/len(r):.0f}% kept',score([r[i][0] for i in k],[G[i] for i in k]),flush=True)
            return
        for f in sorted(glob.glob(root+'/data/shards/notesu_*.npz')):
            R=Reader(f[:-4]);I=[R.img(i) for i in range(len(R.t))];r=[]
            for s in range(0,len(I),4096): r+=pool.map(one,probs(I[s:s+4096]),32)
            j=f.split('_')[-1][:-4];W=Writer(root+f'/data/shards/{av[1]}_{j}');[W.add(i,x[0],'notes_en',90) for i,x in zip(I,r) if ok(x,.93,.4)];c=W.close();old=root+f'/data/shards/notes_{j}'
            print('LABELLED',j,c,'of',len(I),flush=True);[os.remove(old+e) for e in('.json','.npz','.bin') if os.path.exists(old+e)]
if __name__=='__main__': main()
