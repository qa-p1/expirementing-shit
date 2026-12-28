"""every extra set gets a kind of its own (see --mix), so real dates keep their own share"""
import json,glob,os
for f in sorted(glob.glob('/content/ocr/data/shards/*.json')):
    n=os.path.basename(f)[:-5]
    if n.split('_')[0] in('tight','tightb','shop','caps') and '.cut' not in n:
        z=json.load(open(f));z['k']=[n.split('_')[0].replace('tightb','tight')]*len(z['k']);json.dump(z,open(f+'.tmp','w'),ensure_ascii=False);os.replace(f+'.tmp',f);print(n,len(z['k']),end=' | ')
