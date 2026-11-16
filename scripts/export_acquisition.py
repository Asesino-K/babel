"""Export immutable M10 traces in bounded chunks; no model inference or training."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('experiments/m10/run-20261116')
OUT=Path('observatory/public/acquisition')

def export():
    OUT.mkdir(parents=True,exist_ok=True)
    assets={}
    sources={}
    def source(p):
        sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    source(ROOT/'manifest.json')
    source(ROOT/'sources.json')
    sources.update(json.loads((ROOT/'sources.json').read_text()))
    for name,h in json.loads((ROOT/'manifest.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise ValueError('M10 archive integrity failure: '+name)
    def save(name,value):
        p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value,separators=(',',':'),allow_nan=False))
        assets[name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
    streams=[]
    for p in sorted(ROOT.glob('*/*/interactions.jsonl')):
        source(p)
        records=[json.loads(s) for s in p.read_text().splitlines()]
        pair_direction,arm=p.parent.parent.name,p.parent.name
        matches={key:[] for key in ['success','failure','changed','unchanged','early','middle','late']}
        chunks=[]
        for start in range(0,len(records),50):
            name=f'{pair_direction}/{arm}/{start//50}.json';save(name,records[start:start+50]);chunks.append(name)
        for i,r in enumerate(records):
            matches['success' if r['evaluator']['correct'] else 'failure'].append(i)
            matches['changed' if r['before']['probabilities']!=r['after']['probabilities'] else 'unchanged'].append(i)
            matches['early' if i<100 else 'late' if i>=900 else 'middle'].append(i)
        casefile=f'{pair_direction}/{arm}/cases.json';save(casefile,{'filters':matches,'messages':{m:[i for i,r in enumerate(records) if ' '.join(map(str,r['observation']['message']))==m] for m in sorted({' '.join(map(str,r['observation']['message'])) for r in records})}})
        provenance=json.loads((p.parent/'provenance.json').read_text())
        evaluation={}
        for split in ['test','novel']:
            raw=np.load(ROOT/(split+'.npz'))['raw']
            for partner in ['native','foreign']:
                entries=[]
                for step in [0,100,500,1000]:
                    prediction_path=p.parent/f'{step}-{split}-{partner}-normal.npz';source(prediction_path);a=np.load(prediction_path)
                    entries.append({'step':step,'probabilities':a['probability'][:24].tolist(),'predictions':a['prediction'][:24].tolist(),'messages':a['message'][:24].tolist(),'labels':a['labels'][:24].tolist(),'checkpoint':str((p.parent/f'{step}.pt').relative_to(ROOT))})
                evaluation[f'{split}:{partner}']={'raw':raw[:24].tolist(),'checkpoints':entries}
        evname=f'{pair_direction}/{arm}/evaluation.json';save(evname,evaluation)
        streams.append({'pair':int(pair_direction.split('-')[0]),'direction':pair_direction.split('-')[1],'arm':arm,'count':len(records),'chunks':chunks,'cases':casefile,'evaluation':evname,'provenance':provenance,'trace_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    for name in ['summary.csv','control_summary.csv','test.npz','novel.npz']:source(ROOT/name)
    save('curves.json',pd.read_csv(ROOT/'summary.csv').to_dict('records'))
    save('controls.json',pd.read_csv(ROOT/'control_summary.csv').to_dict('records'))
    save('streams.json',streams)
    save('sources.json',sources)
    (OUT/'index.json').write_text(json.dumps({'schema_version':1,'run':str(ROOT),'chunk_size':50,'assets':assets,'sources':{'archive':str(ROOT/'manifest.json'),'archive_sha256':sources[str(ROOT/'manifest.json')]},'source_manifest':'sources.json'},indent=2))
    print(f'Exported {len(streams)} streams; {len(assets)} bounded assets')

if __name__=='__main__':export()
