"""Public replay is a lossless, bounded view of the completed M10 archive."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

PUBLIC=Path('observatory/public/acquisition')
ROOT=Path('experiments/m10/run-20261116')
def read(name):return json.loads((PUBLIC/name).read_text())

def test_acquisition_public_hashes_and_complete_trace_order():
    index=read('index.json');streams=read('streams.json')
    assert len(streams)==100
    for name,value in index['assets'].items():
        data=(PUBLIC/name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==value['sha256']
        assert len(data)==value['bytes']
    for stream in streams:
        original=ROOT/f"{stream['pair']}-{stream['direction']}"/stream['arm']/'interactions.jsonl'
        source=[json.loads(line) for line in original.read_text().splitlines()]
        exported=[r for chunk in stream['chunks'] for r in read(chunk)]
        assert exported==source
        assert [r['interaction'] for r in exported]==list(range(1,1001))
        assert all(len(read(name))<=50 for name in stream['chunks'])
        assert stream['trace_sha256']==hashlib.sha256(original.read_bytes()).hexdigest()
        cases=read(stream['cases'])
        for result in ['success','failure']:
            assert cases['filters'][result]==[i for i,r in enumerate(source) if r['evaluator']['correct']==(result=='success')]
        for message,indices in cases['messages'].items():
            assert indices==[i for i,r in enumerate(source) if ' '.join(map(str,r['observation']['message']))==message]


def test_acquisition_checkpoint_export_preserves_raw_contexts_probabilities_and_provenance():
    for stream in read('streams.json'):
        folder=ROOT/f"{stream['pair']}-{stream['direction']}"/stream['arm']
        assert stream['provenance']==json.loads((folder/'provenance.json').read_text())
        for key,panel in read(stream['evaluation']).items():
            split,partner=key.split(':');np.testing.assert_array_equal(panel['raw'],np.load(ROOT/(split+'.npz'))['raw'][:24])
            for c in panel['checkpoints']:
                original=np.load(folder/f"{c['step']}-{split}-{partner}-normal.npz")
                for public,source in [('probabilities','probability'),('predictions','prediction'),('labels','labels'),('messages','message')]:
                    np.testing.assert_array_equal(c[public],original[source][:24])
                assert (ROOT/c['checkpoint']).is_file()


def test_acquisition_summary_and_controls_come_from_computed_pair_results():
    for exported,source in [('curves.json','summary.csv'),('controls.json','control_summary.csv')]:
        expected=pd.read_csv(ROOT/source).to_dict('records')
        assert read(exported)==expected
    summaries=read('curves.json');metrics=pd.read_csv(ROOT/'metrics.csv')
    normal=metrics[(metrics.split=='test')&(metrics.control=='normal')&(metrics.stratum=='all')]
    for arm in normal.arm.unique():
        for step in [0,100,500,1000]:
            for partner in ['foreign','native']:
                raw=normal[(normal.arm==arm)&(normal.step==step)&(normal.partner==partner)].groupby('pair_seed').accuracy.mean()
                row=next(r for r in summaries if r['arm']==arm and r['step']==step and r['metric']==partner)
                assert abs(row['mean']-raw.mean())<1e-12
    for path,expected in read('sources.json').items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
