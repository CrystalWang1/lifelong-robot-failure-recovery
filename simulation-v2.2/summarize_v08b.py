import sys,json
from pathlib import Path
from summarize_v07a import load,describe,read
from carp_v07c_policy import FAMILIES
root=Path(sys.argv[1]);cfg=json.loads((root/'benchmark_config.json').read_text());allrows={p:[] for p in cfg['policies']};wins=[0,0];changes=0
for f in cfg['families']:
    for i in range(cfg['per_family']):
        seed=cfg['seed']+10000*FAMILIES.index(f)+i; rows=[]
        for p in cfg['policies']:
            folder=root/f/f'seed_{seed}'/p;r=load(folder,f,seed,'expanded');rows.append(r)
            if not r['valid']:raise RuntimeError(str(r))
            allrows[p].append(r)
            if p=='aem':changes+=sum(d['aem']['changed'] for d in read(folder/'decisions_v07c.jsonl'))
        if len(rows)==2:
            if rows[0]['offsets']!=rows[1]['offsets']:raise RuntimeError('Scene mismatch')
            for j in range(2):wins[j]+=int(rows[j]['success'] and not rows[1-j]['success'])
for p,rows in allrows.items():print(p,json.dumps(describe(rows)))
print('Exclusive mission wins (policy order)',wins,'AEM changed decisions',changes)
