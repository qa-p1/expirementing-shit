cd /home/user/ocr; rm -f out/webfeat_*.json; for i in 0 1 2 3; do timeout 500 .venv/bin/python web/feat.py $1 $i 4 2>&1 | tail -n 1 | cut -c1-300 & done; wait 2>/dev/null; .venv/bin/python - <<'P'
import json;R=[r for i in range(4) for r in json.load(open(f'out/webfeat_{i}.json'))];s=lambda k:sum(r[k] for r in R)
print('PHONE',len(R),f'cells {100*s(0)/s(1):.1f}% | shape {s(2)}/24 | total {s(3)} | gstin {s(4)} | date {s(5)} | shop {s(6)} | phone {s(7)} | {s(8)/len(R):.1f} s each | bad shape',[r[9] for r in R if not r[2]])
P
