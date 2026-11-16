# Generated M10 acquisition replay data

Regenerate with `.venv/bin/python scripts/export_acquisition.py` from the project root. This reads the completed M10 archive and performs no training or inference. The generated JSON stays on disk and is included by Vite and the BABEL website sync script. Large generated files are intentionally not tracked in Git. The manifest and verification results are retained under `docs/visualization/`.

100 streams,50 interactions per chunk, all100,000 interactions. Fixed-input evaluation inspection exposes the first24 source examples per split/partner; aggregate curves use full saved panels. Public files include evaluator annotations for viewer explanation; those fields must never be treated as learner input.
