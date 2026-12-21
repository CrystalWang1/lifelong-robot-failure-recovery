import argparse,json,collections
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('dataset'); a=p.parse_args(); root=Path(a.dataset)
def read(name):
    path=root/name
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()] if path.exists() else []
trials=read('trials.jsonl'); actions=read('actions.jsonl')
for scenario in sorted({r['scenario'] for r in trials+actions}):
    t=[r['metrics'] for r in trials if r['scenario']==scenario]; x=[r for r in actions if r['scenario']==scenario]; print(scenario,'missions',sum(bool(r['success']) for r in t),'/',len(t),'collisions',sum(r['collisions_total'] for r in t),'recovery episodes',len({r['episode'] for r in x}))
    for skill in sorted({r['action'] for r in x}):
        y=[r for r in x if r['action']==skill and not r['injected_action']]; print(' ',skill,sum(r['verified'] for r in y),'/',len(y),'non-injected actions verified')
print('Total action records:',len(actions),'injected:',sum(r['injected_action'] for r in actions))
