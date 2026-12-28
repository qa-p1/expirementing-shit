"""Read single files out of a big zip on the web without downloading all of it."""
import io,zipfile,urllib.request,time,threading
class Web(io.RawIOBase):
    def __init__(s,u,cache=1<<20):
        s.u=u;s.real=None;s.p=0;s.c=cache;s.b=(0,b'');s.n=int(s.go(0,1).headers['Content-Range'].split('/')[1])
    def seekable(s):return True
    def readable(s):return True
    def tell(s):return s.p
    def seek(s,o,w=0):s.p={0:0,1:s.p,2:s.n}[w]+o;return s.p
    def go(s,a,b):
        for k in range(9):
            try:
                r=urllib.request.urlopen(urllib.request.Request(s.real or s.u,headers={'Range':f'bytes={a}-{b-1}'}),timeout=120)
                if not s.real and r.url!=s.u:s.real=r.url      # the storage address: asks the site itself only once
                return r
            except Exception as e:
                s.real=None
                if k==8:raise
                time.sleep(min(60,3*2**k))
    def get(s,a,b):
        for k in range(5):
            try:return s.go(a,b).read()
            except OSError:
                if k==4:raise
    def read(s,n=-1):
        if n<0:n=s.n-s.p
        n=min(n,s.n-s.p);a,d=s.b
        if not(a<=s.p and s.p+n<=a+len(d)):a=s.p;d=s.get(a,min(s.n,a+max(n,s.c)));s.b=(a,d)
        o=d[s.p-a:s.p-a+n];s.p+=len(o);return o
    def readinto(s,b):d=s.read(len(b));b[:len(d)]=d;return len(d)
