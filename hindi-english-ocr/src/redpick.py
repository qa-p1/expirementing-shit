"""choose the photo lines worth asking the teacher about, in pieces of up to 45 MB. usage: redpick.py FIRSTNO  (only files not yet used)"""
import sys,glob,json,os,re,collections,random;import pyarrow as pa,pyarrow.parquet as pq
done=set(json.load(open('data/lines/used.json'))) if os.path.exists('data/lines/used.json') else set();ex=set(json.load(open('data/lines/exam_pages.json')));no=int(sys.argv[1]);r=random.Random(no);seen=collections.Counter()
F=[f for f in sorted(glob.glob('data/lines/red_*.parquet')) if f not in done];o=dict(png=[],page=[],fast=[],conf=[]);n=k=sz=0
def out():
    global o,no,sz
    if o['png']:pq.write_table(pa.table(o),f'data/lines/ask_{no:02d}.parquet',compression='none');print('ask',no,len(o['png']),'lines',round(sz/1e6),'MB');no+=1
    o={q:[] for q in o};sz=0
for f in F:
    t=pq.read_table(f).to_pydict();per=collections.Counter()
    for i in range(len(t['png'])):
        n+=1;s=t['fast'][i];q=re.sub(r'[^a-z]','',s.lower())
        if t['page'][i] in ex or t['h'][i]<16 or t['conf'][i]<.6 or len(s)<3 or not re.search(r'[A-Za-z0-9]',s):continue
        fox=bool(re.search('quick|brown|lazy|jump|abcde|pangram|sphinx',q))
        if fox and r.random()>.35:continue
        per[t['page'][i]]+=1
        if per[t['page'][i]]>45:continue
        for c in o:o[c].append(t[c][i])
        sz+=len(t['png'][i]);k+=1
        if sz>45e6:out()
out();json.dump(sorted(done|set(F)),open('data/lines/used.json','w'));print(n,'lines',k,'chosen')
