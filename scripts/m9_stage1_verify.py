"""Independent read-only verification of saved Stage 1 evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from babel.interference import joint, conflict, association
p=argparse.ArgumentParser(); p.add_argument('run'); a=p.parse_args(); root=Path(a.run)
for file in ['manifest.json','analysis_manifest.json']:
    for path,digest in json.loads((root/file).read_text()).items(): assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest
for path,digest in json.loads((root/'sources.json').read_text()).items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
cal=np.load(root/'calibration.npz'); test=np.load(root/'test.npz')
assert set(map(bytes,cal['raw'])).isdisjoint(set(map(bytes,test['raw'])))
rows=pd.read_csv(root/'pairs.csv'); assert len(rows)==10 and rows.pair_seed.nunique()==10
for row in rows.to_dict('records'):
    saved=pd.read_csv(root/f'{row["pair_seed"]}-test-messages.csv')
    raw=test['raw']; y=test['labels']; attr=(raw[np.arange(len(y)),y,1]*3+raw[np.arange(len(y)),y,2]).astype(int)
    np.testing.assert_array_equal(saved.attribute,attr)
    tables=[joint(saved[[f'{pop}_token_{i}' for i in range(3)]].to_numpy(),attr) for pop in ['A','B']]
    for key,value in conflict(*tables).items(): assert abs(value-row[key])<1e-12
    for direction in ['AA','BB','AB','BA']:
        record=np.load(root/f'{row["pair_seed"]}-{direction}-test.npz')
        assert abs((record['prediction']==record['labels']).mean()-row[direction+'_accuracy'])<1e-12
stats=association(rows.attribute_conflict,rows.native_loss)
assert abs(stats['pearson_r']-json.loads((root/'association.json').read_text())['pearson_r'])<1e-12
print('Verified source/artifact hashes, disjoint splits, 10 pairs, message conflicts, predictions and association.')
