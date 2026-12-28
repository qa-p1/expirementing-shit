"""download one big file in parallel pieces, checked at the end. usage: fetch.py URL OUT [PIECES]"""
import sys,os,subprocess,zipfile,re;from concurrent.futures import ThreadPoolExecutor
u,o=sys.argv[1:3];K=int(sys.argv[3]) if len(sys.argv)>3 else 6;n=int(re.findall(r'(?i)content-length: (\d+)',subprocess.run(['curl','-sIL',u],capture_output=True,text=True).stdout)[-1]);S=64<<20;P=[(a,min(n,a+S)) for a in range(0,n,S)]
with open(o,'wb') as f: f.truncate(n)
def one(p):
    a,b=p
    for _ in range(12):
        d=subprocess.run(['curl','-s','-m','600','--speed-limit','2000','--speed-time','30','-r',f'{a}-{b-1}',u],capture_output=True).stdout
        if len(d)==b-a:
            with open(o,'r+b') as f: f.seek(a);f.write(d)
            return 1
    return 0
with ThreadPoolExecutor(K) as e: r=list(e.map(one,P))
try: z=zipfile.ZipFile(o);print(o,'OK' if all(r) else 'PIECES MISSING',n,len(z.namelist()),'files',flush=True)
except Exception as x: print(o,'BAD',type(x).__name__,flush=True)
