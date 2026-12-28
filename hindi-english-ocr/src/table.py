"""all exams side by side. usage: table.py TAG"""
import sys,re
R=lambda f:{l.split()[0]:float(l.split()[1]) for l in open(f) if l.strip()};a,b=R('out/pipe_m34_int8.txt'),R('out/pipe_v2c_int8.txt');k={x:R(f'out/fin_{sys.argv[1]}_{x}.txt') for x in('fast','best','max')};z=[];y=[]
print(f"{'exam':14} first  now-app | Fast  Mini  Max | Max against first / app")
for s in a:
    m=k['max'][s];print(f"{s:14} {a[s]:5.2f} {b[s]:5.2f} | {k['fast'][s]:5.2f} {k['best'][s]:5.2f} {m:5.2f} | {100*(m/a[s]-1) if a[s] else 0:+5.0f}% {100*(m/b[s]-1) if b[s] else 0:+5.0f}%")
    if a[s] and b[s]:z.append(m/a[s]);y.append(m/b[s])
print(f'average: mistakes {100*(sum(z)/len(z)-1):+.0f}% against the first release, {100*(sum(y)/len(y)-1):+.0f}% against the app now');
for x in k:print(x,'average letters wrong',round(sum(k[x].values())/len(k[x]),2),end=' | ')
print('first',round(sum(a.values())/len(a),2),'app',round(sum(b.values())/len(b),2))
