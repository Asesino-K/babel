from collections import Counter
import numpy as np
import pandas as pd


def analyze(raw, labels, tokens, directory):
    m = tokens.cpu().numpy()
    x = raw[np.arange(len(raw)), labels.cpu().numpy()]
    names = ['color', 'shape', 'size', 'texture']
    frame = pd.DataFrame(x, columns=names)
    frame['message'] = [' '.join(map(str, row)) for row in m]
    frame.to_csv(directory / 'attribute_messages.csv', index=False)
    counts = Counter(frame.message)
    pd.DataFrame(sorted(counts.items()), columns=['message', 'count']).to_csv(directory / 'message_counts.csv', index=False)
    pd.Series(Counter(m.flatten()), name='count').rename_axis('token').to_csv(directory / 'token_counts.csv')
    probs = np.array(list(counts.values())) / len(m)
    # Fixed length: Hamming distance equals normalized substitution edit distance.
    rng = np.random.default_rng(17)
    a, b = rng.integers(len(m), size=(2, 5000))
    object_distance = (np.abs(x[a, 0] - x[b, 0]) + (x[a, 1:] != x[b, 1:]).sum(1)) / 4
    message_distance = (m[a] != m[b]).mean(1)
    ranks = pd.DataFrame({'object': object_distance, 'message': message_distance}).rank()
    score = ranks.corr().iloc[0, 1]
    return {'message_diversity': len(counts), 'message_entropy_bits': float(-(probs*np.log2(probs)).sum()), 'topographic_similarity': float(score) if np.isfinite(score) else None}
