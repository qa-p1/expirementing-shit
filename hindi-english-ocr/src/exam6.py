"""the hard exam as line pictures, to watch a training run: numbers and bill lines by exam writers, lines and words from exam pages -> data/test/*.parquet"""
import sys,glob,random;sys.path.insert(0,'src');from shard import Reader;import pyarrow as pa,pyarrow.parquet as pq,os
S=dict(hx_bill=(['billx_0'],1000),hx_number=(['numx_0','numx_1'],700),hx_word=(['inwx_0','inwx_1'],700),hx_page_hi=(['xpagehi_0'],700),hx_page_en=(['xpageen_0'],700),hx_messy=(['xpagemessy_0'],500),hx_cells=(['cellx_0'],700));r=random.Random(5)
for n,(F,N) in S.items():
    R=[Reader('data/hold6/'+f) for f in F if os.path.exists(f'data/hold6/{f}.npz')]
    if not R: print(n,'not there yet'); continue
    I=[(q,i) for q in R for i in range(len(q.t))];r.shuffle(I);I=I[:N];pq.write_table(pa.table(dict(png=[bytes(q.b[q.off[i]:q.off[i+1]]) for q,i in I],text=[q.t[i] for q,i in I])),f'data/test/{n}.parquet');print(n,len(I))
