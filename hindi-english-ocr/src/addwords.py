"""puts general Indian place names, first names, family names and shop words into the word list (weight like a rare word). words.bin and the phone's words.txt"""
import zlib,re
W=dict.fromkeys(re.findall(r'[a-z]+',open('data/words/india_trade.txt').read()));p=zlib.decompress(open('exp/words.bin','rb').read()).decode();have=set(p.split());new=[w for w in W if w not in have]
parts=p.split('\n\n');print(len(parts),'parts',[x[:40].replace('\n','/') for x in parts],len(new),'new words');q='25 '+' '.join(new)
parts[-1]=parts[-1].rstrip('\n')+'\n'+q;s='\n\n'.join(parts);open('exp/words2.bin','wb').write(zlib.compress(s.encode(),9));t=open('web/site/words.txt').read();print(repr(t[:40]),repr(t[-30:]));open('web/words2.txt','w').write(t.rstrip('\n')+'\n'+q)
