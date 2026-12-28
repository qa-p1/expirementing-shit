# the phone's bill logic must give the same answer as the desktop's on every saved reading
cd /home/user/ocr; .venv/bin/python - <<'P'
import sys,json,glob;sys.path.insert(0,'src');from handbill import handbill
class G:
    def __init__(s,t): s.text=t
O=[]
for f in sorted(glob.glob('out/billpage*_*.json')):
    for x in json.load(open(f)): R=[q.split(' | ') for q in x['read']];h=handbill([[G(t) for t in r] for r in R]);O.append(dict(R=R,rows=h and h['rows'],total=h and h['total'],f=f,n=x['n']))
for j,R in enumerate([[['Ravi 5/6/24'],['1) 140 P 30/36 Cotton Cap 215','30100'],['140n']],[['140 P 30/36 Cotton Cap 215','30100'],['140n']],[['150P 30X36 Wool Scarf 9042 240/= 36000-00'],['150P. 24X30 Wool Scarf 9077. 180/= 27000-00'],['300'],['TOTAL','63000-00']],[['110P','M Cap','8051','230/=','25300-00'],['110P','M Cap','8060','190/=','20900','too'],['220','46200']],[['Cap 140/15','16100'],['Hat 80/20','9600'],['25700']],[['Room 1)','page 20 of 50 1000'],['x']]]):
    h=handbill([[G(t) for t in r] for r in R]);print(j,h and h['rows'][1:]);O.append(dict(R=R,rows=h and h['rows'],total=h and h['total'],f='made',n=j))
json.dump(O,open('out/samebill.json','w'))
P
node -e '
const s=require("fs").readFileSync("web/site/worker.js","utf8"),a=s.indexOf("function edits("),b=s.indexOf("function gapTo("),c=s.indexOf("// handwritten shop bills without"),d=s.indexOf("async function scan(");
const handbill=new Function(s.slice(a,b)+s.slice(c,d)+";return handbill")();let same=0,bad=[];const O=JSON.parse(require("fs").readFileSync("out/samebill.json"));
for(const x of O){const h=handbill(x.R.map(r=>r.map(t=>({text:t}))));if(JSON.stringify(h&&h.rows)===JSON.stringify(x.rows)&&(h?h.total:null)===(x.rows?x.total:null))same++;else bad.push([x.f,x.n,h&&h.rows,x.rows,h&&h.total,x.total]);}
console.log("same answer on",same,"of",O.length);for(const q of bad.slice(0,3))console.log(JSON.stringify(q));'
