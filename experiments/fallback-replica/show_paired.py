import json, sys, math
from collections import defaultdict
g=defaultdict(lambda:[0,0.0,0.0,0.0,0.0,0.0])
seen=set()
for l in open(sys.argv[1]):
    r=json.loads(l); kk=(r['version'],r['delta'],r['c'],r['k'],r['kdev'],r['eps'])
    if kk+(r['tag'],) in seen: continue
    seen.add(kk+(r['tag'],))
    a=g[kk]; a[0]+=r['reps']; a[1]+=r['sum_gain']; a[2]+=r['sumsq_gain']; a[3]+=r['sum_wbase_minus_V']; a[4]+=r['sumsq_wbase_minus_V']; a[5]+=r['frac_changed']*r['reps']
for kk in sorted(g):
    n,s,ss,w,ww,ch=g[kk]; m=s/n; se=math.sqrt(max(ss/n-m*m,0)/(n-1)); wm=w/n; wse=math.sqrt(max(ww/n-wm*wm,0)/(n-1))
    print(*kk,'reps',n,'gain %+.6f se %.6f | Wbase-V %+.6f se %.6f | changed %.3f'%(m,se,wm,wse,ch/n))
