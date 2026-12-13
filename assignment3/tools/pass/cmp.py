import re,sys,statistics
def load(n):
    d={}
    for f in (f'data/pass/logs/{n}a.full',f'data/pass/logs/{n}b.full'):
        try:
            for l in open(f,encoding='utf-8'):
                m=re.match(r'(\d{7})\s+\S+\s+w\s*[\d.]+\s+(\S+)\s+lap\s+([\d.]+)\s+col\s+(\d+)',l)
                if m: d[m.group(1)]=(m.group(2),float(m.group(3)),int(m.group(4)))
        except FileNotFoundError: pass
    return d
for n in sys.argv[1:]:
    d=load(n); fin=[v[1] for v in d.values() if v[0]=='finished']
    clean=sum(1 for v in d.values() if v[0]=='finished' and v[2]==0)
    print(f"{n:8s} fin {len(fin)} clean {clean} col {sum(v[2] for v in d.values())} med {statistics.median(fin):.1f} mean {statistics.mean(fin):.1f} best {min(fin):.1f} top5 {sorted(fin)[:5]}")
# paired vs first argument
if len(sys.argv) > 2:
    base = load(sys.argv[1])
    for n in sys.argv[2:]:
        d = load(n)
        diff = [d[k][1] - base[k][1] for k in base if k in d and base[k][0] == 'finished' and d[k][0] == 'finished']
        diff.sort()
        print(f"  {n} vs {sys.argv[1]}: paired {len(diff)} median {statistics.median(diff):+.2f}  p25 {diff[len(diff)//4]:+.2f} p75 {diff[3*len(diff)//4]:+.2f}")
