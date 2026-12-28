"""private bills: cut each photo into numbered pieces, show them with a first reading, turn my typed corrections into data. Everything stays in private/, which is never copied to the repository.
usage: mybills.py cut PHOTO..       -> private/bills/NAME/{sheet.jpg,page.jpg,draft.txt}   (draft.txt: 'number|text', corrected by hand into truth.txt; empty = not text, ? = unreadable)
       mybills.py split             -> which bills are locked as the exam (4 of 10, by writer when known: private/bills/writers.txt 'NAME|WRITER')
       mybills.py make              -> private/shards/{mybill_t,mybill_x} from the finished truth.txt files
       mybills.py score ONNX [x|t]  -> letters wrong, numbers exactly right, and bills whose table is fully right"""
import sys,os,glob,json,random,re;sys.path.insert(0,'src');import cv2,numpy as np;from minipini import *;from rapidfuzz.distance import Levenshtein as L
D='private/bills/';os.makedirs(D,exist_ok=True);C=sys.argv[1]
def truth(n): return {int(a):b.strip() for a,b in (l.split('|',1) for l in open(f'{D}{n}/truth.txt',encoding='utf8').read().split('\n') if '|' in l)}
names=lambda:sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(D+'*/truth.txt'))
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
elif C=='make':
    from shard import Writer;S=json.load(open(D+'split.json'));os.makedirs('private/shards',exist_ok=True);W={k:Writer(f'private/shards/mybill_{k}') for k in 'tx'}
    for n in names():
        for i,t in truth(n).items():
            if t and t!='?': W[S[n]].add(cv2.imread(f'{D}{n}/{i:03}.png',0),t,'mybill')
    print({k:w.close() for k,w in W.items()})
elif C=='score':
    r=Reader(sys.argv[2],'exp/words.bin',3);S=json.load(open(D+'split.json'));side=sys.argv[3] if len(sys.argv)>3 else 'x';e=c=k=n=0;B=[]
    for b in names():
        if S[b]!=side: continue
        for i,t in truth(b).items():
            if not t or t=='?': continue
            g=r(cv2.imread(f'{D}{b}/{i:03}.png'))[0].strip();e+=L.distance(g,t);c+=len(t);A,Z=(re.findall(r'\d[\d,./]*\d|\d',q) for q in(g,t));n+=len(Z);k+=sum(z in A for z in Z);g!=t and B.append((b,i,g,t))
    print(f'{os.path.basename(sys.argv[2])} {side}: letters wrong {100*e/max(1,c):.1f}% | numbers exactly right {k} of {n}');[print('  ',*x,sep=' | ') for x in B[:25]]
