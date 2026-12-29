"""private bills: cut each photo into numbered pieces, show them with a first reading, turn my typed corrections into data. Everything stays in private/, which is never copied to the repository.
usage: mybills.py cut PHOTO..       -> private/bills/NAME/{sheet.jpg,page.jpg,draft.txt}   (draft.txt: 'number|text', corrected by hand into truth.txt; empty = not text, ? = unreadable)
       mybills.py split             -> which bills are locked as the exam (4 of 10, by writer when known: private/bills/writers.txt 'NAME|WRITER')
       mybills.py make              -> private/shards/{mybill_t,mybill_x} from the finished truth.txt files
       mybills.py score ONNX [x|t]  -> letters wrong, numbers exactly right, and bills whose table is fully right"""
import sys,os,glob,json,random,re;sys.path.insert(0,'src');import cv2,numpy as np;from minipini import *;from rapidfuzz.distance import Levenshtein as L
D='private/bills/';os.makedirs(D,exist_ok=True);C=sys.argv[1]
def truth(n): return {int(a):b.strip() for a,b in (l.split('|',1) for l in open(f'{D}{n}/truth.txt',encoding='utf8').read().split('\n') if '|' in l)}
names=lambda:sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(D+'*/truth.txt'))
sys.path.insert(0,'private/tools')
try: from hand import hand                                                            # private: which pieces are handwriting and which are part of the printed form
except ImportError: hand=lambda b,i,t:True
if C=='cut':
    M=MiniPini('exp/m34_int8.onnx',threads=3);from PIL import Image,ImageDraw,ImageFont;F=ImageFont.truetype('data/fonts/gf/ofl/kalam/Kalam-Regular.ttf',17)
    for f in sys.argv[2:]:
        n=os.path.splitext(os.path.basename(f))[0];o=D+n+'/';os.makedirs(o,exist_ok=True);r=M.scan(cv2.imread(f));R=group_rows(r['segs']);P=[g for x in R for g in x];im=r['image'].copy();S=[];T=[]
        for i,g in enumerate(P):
            c=crop(r['image'],g.box);cv2.imwrite(f'{o}{i:03}.png',c);S.append(c);T.append(g.text);cv2.polylines(im,[np.int32(g.box[3])],True,(0,0,255),2);cv2.putText(im,str(i),(int(g.x0),int(g.y0)-3),0,.7,(255,0,0),2)
        k=min(1,1500/max(im.shape[:2]));cv2.imwrite(o+'page.jpg',cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA));X=y=0;Q=Image.new('L',(1480,72*(len(S)+1)),255);d=ImageDraw.Draw(Q)
        for i,(c,t) in enumerate(zip(S,T)):
            c=c if c.ndim==2 else cv2.cvtColor(c,cv2.COLOR_BGR2GRAY);w=min(900,max(8,round(c.shape[1]*54/c.shape[0])));c=cv2.resize(c,(w,54));need=max(w,int(d.textlength(f'{i}: {t}',font=F)))+16
            if X+need>1470: X=0;y+=80
            d.text((X,y-2),f'{i}: {t}',font=F,fill=0);Q.paste(Image.fromarray(c),(X,y+20));X+=need
        Q.crop((0,0,1480,y+80)).save(o+'sheet.jpg');open(o+'draft.txt','w',encoding='utf8').write('\n'.join(f'{i}|{t}' for i,t in enumerate(T))+'\n');json.dump(dict(rows=[len(x) for x in R],photo=f),open(o+'info.json','w'));h=handbill(R);print(n,len(P),'pieces',('table '+str(len(h['rows'])-2)+' rows, total '+('proven' if h['total'] else 'not proven')) if h else 'no table')
elif C=='split':
    W=dict(l.strip().split('|') for l in open(D+'writers.txt',encoding='utf8') if '|' in l) if os.path.exists(D+'writers.txt') else {};S=json.load(open(D+'split.json')) if os.path.exists(D+'split.json') else {};N=sorted(os.path.basename(x) for x in glob.glob(D+'*') if os.path.isdir(x));G={}
    for n in N: G.setdefault(W.get(n,n),[]).append(n)
    new=[g for g in G if not any(n in S for n in G[g])];random.Random(5).shuffle(new);tot=len(N)
    for g in G:                                                                      # a writer already placed stays on the same side
        k=[S[n] for n in G[g] if n in S]
        if k: [S.setdefault(n,k[0]) for n in G[g]]
    for g in new: side='x' if sum(v=='x' for v in S.values())<.4*tot else 't';[S.setdefault(n,side) for n in G[g]]
    json.dump(S,open(D+'split.json','w'));print('exam',sum(v=='x' for v in S.values()),'training',sum(v=='t' for v in S.values()))
elif C=='make':                                                                        # '^' = item name guessed: train on it, exam counts its numbers only. '~' = name unknown: never trained on
    from shard import Writer;S=json.load(open(D+'split.json'));os.makedirs('private/shards',exist_ok=True);W=Writer('private/shards/mybill_t');q=0
    for n in names():
        if S.get(n)!='t': continue
        for i,t in truth(n).items():
            if t in('','?') or t[0]=='~': continue
            t=t.lstrip('^')
            for _ in range(4 if hand(n,i,t) else 1): W.add(cv2.imread(f'{D}{n}/{i:03}.png',0),t,'mybill');q+=1
    print(q,W.close())
elif C=='score':
    import onnxruntime;r=Reader(sys.argv[2],'exp/words.bin',4,os.environ.get('PARTNER') or None,os.environ.get('THIRDX') or None);S=json.load(open(D+'split.json'));A=[];num=lambda q:re.findall(r'\d[\d,./]*\d|\d',q);cl=lambda q:re.sub(r'[^\d]','',q)
    for side,name in(('k','known suppliers, new bills'),('n','suppliers never seen'),('t','bills used for training')):
        if len(sys.argv)>3 and side not in sys.argv[3]: continue
        e=c=ex=m=k=n=pe=pc=0;B=[]
        for b in names():
            if S.get(b)!=side: continue
            for i,t in truth(b).items():
                if t in('','?'): continue
                soft=t[0] in '^~';t=t.lstrip('^~');g=r(cv2.imread(f'{D}{b}/{i:03}.png'))[0].strip();A.append((b,i,g,t))
                if not hand(b,i,t): pe+=L.distance(g,t);pc+=len(t);continue
                G=[cl(z) for z in num(g)];Z=[cl(z) for z in num(t)];n+=len(Z);k+=sum(z in G for z in Z)
                if not soft: e+=L.distance(g,t);c+=len(t);m+=1;ex+=g==t;g!=t and B.append((b,i,g,t))
        print(f'{os.path.basename(sys.argv[2])} | {name}: handwriting letters wrong {100*e/max(1,c):.1f}%, pieces exactly right {100*ex/max(1,m):.0f}% of {m}, handwritten numbers right {100*k/max(1,n):.0f}% of {n} | printed letters wrong {100*pe/max(1,pc):.1f}%')
    json.dump(A,open('private/last_'+os.path.basename(sys.argv[2])+'.json','w'),ensure_ascii=False)
