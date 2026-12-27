"""structure test on 24 computer-made bill photos: table cells in the right place, bill fields, sums; plus turned pages and file outputs"""
import sys,json,re,io,zipfile;sys.path.insert(0,'src');import cv2,numpy as np;from minipini import *;from common import norm
from concurrent.futures import ThreadPoolExecutor
G=json.load(open('data/inv/gt.json'));m=MiniPini(sys.argv[1],threads=1);mode=sys.argv[2] if len(sys.argv)>2 else 'plain';sq=lambda s:re.sub(r'\s','',norm(s))
def one(i):
    im=cv2.imread(f'data/inv/{i:02}.jpg');k=dict(plain=None,side=cv2.ROTATE_90_CLOCKWISE,left=cv2.ROTATE_90_COUNTERCLOCKWISE,down=cv2.ROTATE_180)[mode];im=im if k is None else cv2.rotate(im,k);r=m.scan(im);g=G[i];n=(len(g)-13-8-2)//6;body=g[:6*n];g=g[6*n:];rows=[g[7:13]]+[body[6*j:6*j+6] for j in range(n)];T=max(tables(r),key=len,default=[]);ok=sum(j<len(T) and c<len(T[j]) and sq(T[j][c])==sq(rows[j][c]) for j in range(n+1) for c in range(6));f=r['fields'];tot=num(g[-3]);sub=num(g[-9])
    return ok,6*(n+1),len(T)==n+1 and len(T[0])==6,f.get('total')==tot,f.get('subtotal')==sub,sq(f.get('gstin',''))==sq(g[2].split(':')[1]),f.get('date')==g[4].split(': ')[1],sq(f.get('shop',''))==sq(g[0]),sq(f.get('invoice_no',''))==sq(g[3].split(': ')[1]),(f.get('phone','')==g[6].split(': ')[1]),i
with ThreadPoolExecutor(3) as e: R=list(e.map(one,range(24)))
print(mode,f'cells in place and exactly right {100*sum(r[0] for r in R)/sum(r[1] for r in R):.1f}% | right table shape {sum(r[2] for r in R)}/24 | total {sum(r[3] for r in R)} | subtotal {sum(r[4] for r in R)} | gstin {sum(r[5] for r in R)} | date {sum(r[6] for r in R)} | shop {sum(r[7] for r in R)} | bill no {sum(r[8] for r in R)} | phone {sum(r[9] for r in R)}  of 24','bad shape:',[r[10] for r in R if not r[2]],flush=True)
