# Supplementary randomized-identity evaluation

Written while the formal training run is still in progress, before full outcome analysis. The original protocol/runner is preserved unchanged. Its randomized-ID arm randomizes identities during training, then evaluates with the common true-ID setting. This isolates identity learning under a common inference setting. To also cover identity corruption at BOTH training and evaluation, add a separately labeled held-out random-ID evaluation of those same checkpoints, using the already persisted random evaluation IDs. No retraining, new hyperparameter or seed selection.

Keep original preregistered contrasts intact. Report random-trained/true-eval and random-trained/random-eval separately; correct-trained/random-eval and correct-trained/wrong-eval already exist. The supplementary comparison is exploratory. Its prediction files/metrics and hashes have a separate manifest, so the original acquisition manifest is not rewritten.
