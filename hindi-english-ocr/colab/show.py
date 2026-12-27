import json,sys
d=json.load(open(sys.argv[1]))[sys.argv[2]]
for p,g,c in list(zip(d['pred'],d['gt'],d['conf']))[:int(sys.argv[3])]: print(g,'|',p[:50],'|',round(c,2))
