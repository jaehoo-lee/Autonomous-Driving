import json,sys,collections
# time lost vs 100 km/h, by limiting reason (dbg jsonl at 0.1 s)
for f in sys.argv[1:]:
    L=[json.loads(l) for l in open(f,encoding='utf-8')]
    loss=collections.Counter(); dt=L[1]['t']-L[0]['t']
    for q in L:
        v=max(q['v'],0)/100.0
        loss[str(q['reason']).split('+')[0]]+=dt*(1-v)
    print(f.split('vid_')[1][:30], 'end',L[-1]['t'],'loss',round(sum(loss.values()),1),{k:round(x,2) for k,x in loss.most_common(6)})
