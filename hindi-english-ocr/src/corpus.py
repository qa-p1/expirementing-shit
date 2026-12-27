"""Wikipedia dump -> clean sentences, one per line."""
import bz2,re,sys,unicodedata,random,html
src,out,lang,maxb=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
ok=re.compile(r"^[\u0900-\u097f\s0-9A-Za-z.,;:!?'\"()\-/%&+=*@#₹$€£°|।॥\[\]_<>~^{}\\`]+$")
def clean(t):
    t=re.sub(r'(?s)<!--.*?-->|<ref[^>]*/>|<ref.*?</ref>|<math.*?</math>|<gallery.*?</gallery>',' ',html.unescape(t))
    for _ in range(4): t=re.sub(r'(?s)\{\{[^{}]*\}\}|\{\|[^{}]*?\|\}',' ',t)
    t=re.sub(r'\[\[(?:[^\]|]*:)[^\]]*\]\]',' ',t); t=re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]',r'\1',t); t=re.sub(r'\[https?://\S+\s*([^\]]*)\]',r'\1',t)
    t=re.sub(r"'{2,}|<[^>]+>|https?://\S+",' ',t); return t
n=0; f=open(out,'w'); buf=[]; on=False; seen=set()
for l in bz2.open(src,'rt',encoding='utf8',errors='ignore'):
    if '<text' in l: on=True; l=l.split('>',1)[-1]
    if on: buf.append(l)
    if '</text>' in l:
        t=clean(''.join(buf).replace('</text>','')); buf=[]; on=False
        for p in t.split('\n'):
            p=p.strip(' *#:;=|')
            if len(p)<25 or any(c in p for c in '{}[]|<>='): continue
            for s in re.split(r'(?<=[।.!?])\s+',p):
                s=unicodedata.normalize('NFC',s).translate(str.maketrans({'‘':"'",'’':"'",'“':'"','”':'"','–':'-','—':'-','\u200c':None,'\u200d':None,'\xa0':' '})); s=re.sub(r'\s+',' ',s).strip()
                if 12<len(s)<400 and ok.match(s) and (lang!='hi' or sum('\u0900'<=c<='\u097f' for c in s)>.5*len(s)) and hash(s) not in seen: seen.add(hash(s)); f.write(s+'\n'); n+=len(s)
        if n>maxb: break
print(out,n)
