import json, sys
def jiter(p):
    t=open(p).read(); d=json.JSONDecoder(); i=0; out=[]
    while i<len(t):
        while i<len(t) and t[i].isspace(): i+=1
        if i>=len(t): break
        try: o,e=d.raw_decode(t,i); out.append(o); i=e
        except: break
    flat=[]
    for r in out: flat.extend(r) if isinstance(r,list) else flat.append(r)
    return flat
p=sys.argv[1]
R=jiter(p)
ok=n=0; byhop={}; empties=0
diag={'upper-left','upper-right','lower-left','lower-right'}
dg_ok=dg=0
for r in R:
    m=r.get('pruned_grid_cot')
    if not m: continue
    n+=1; c=m['correct']; ok+=1 if c else 0
    kh=r['meta']['k_hop']; byhop.setdefault(kh,[0,0]); byhop[kh][1]+=1; byhop[kh][0]+=1 if c else 0
    if not (m.get('predicted') or ''): empties+=1
    if r['meta']['label_gold'] in diag:
        dg+=1; dg_ok+=1 if c else 0
print(f'{p.split("/")[-1]}: {ok}/{n} = {ok/n*100:.1f}%   diag-gold {dg_ok}/{dg}={dg_ok/max(dg,1)*100:.0f}%  empties={empties}')
print('  by hop:', ' '.join(f'{h}:{byhop[h][0]/byhop[h][1]*100:.0f}' for h in sorted(byhop)))
