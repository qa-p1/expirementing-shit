"""which files a new machine needs (list of shard names from the running one) in groups of about 650 MB, most important first. usage: movelist.py NAMES OUTDIR"""
import os,sys,glob
w=open(sys.argv[1]).read().split();loc={}
for d in ['data/shards','data/hold6','data/hold5','data/hold4','data/hold3','data/hold2','data/hold','private/shards']:
    for p in glob.glob(d+'/*.npz'):loc.setdefault(os.path.basename(p)[:-4],d)
miss=[x for x in w if x not in loc];w=[x for x in w if x in loc];G=[[]];t=T=0
for x in w:
    F=[f'{loc[x]}/{x}.{e}' for e in('bin','npz','json','cut.json') if os.path.exists(f'{loc[x]}/{x}.{e}')];s=sum(map(os.path.getsize,F))
    if t and t+s>65e7:G.append([]);t=0
    G[-1]+=F;t+=s;T+=s
os.makedirs(sys.argv[2],exist_ok=True)
for i,g in enumerate(G):open(f'{sys.argv[2]}/g{i:02d}','w').write('\n'.join(g)+'\n')
print(len(w),'shards',round(T/1e9,2),'GB in',len(G),'groups, missing',miss)
