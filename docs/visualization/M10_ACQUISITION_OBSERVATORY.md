# M10 Language Acquisition Observatory

2026-11-16. Integrated into the existing React/TypeScript Observatory at `?simulator=acquisition`. This is a replay of the completed M10 acquisition experiment, not live training. No Translator, new neural architecture, M11 experiment or unrelated page redesign was introduced.

## Repository evidence and reuse

Read project instructions, the existing Simulator/Laboratory navigation and playback model, ObjectGlyph, the M10 research report and schema, acquisition runner, exact checkpoints/evaluation arrays, M2 founding models and M9 retention export. The completed source is `experiments/m10/run-20261116`: ten independent M2 founder pairs, AB/BA, five conditions and1000 interactions per stream. M9 comparison remains `experiments/m9/forgetting/run-e613d3aaf4` through the existing hash-verified laboratory export. Neither archive was modified.

The new room reuses the existing query navigation/history, hand-drawn SketchIcon arrows, object renderer and deterministic playback reducer. The photographic architectural background and all existing rooms remain. Styling is scoped to `.acq-room`; deep-navy instrumentation surfaces and cyan/blue accents highlight the active interaction. There are no decorative neural activations or fabricated language meanings. frontend-design and ui-ux-pro-max guidance informed hierarchy/accessible controls; the installed design-taste-frontend guidance informed subject-specific composition. No skill named taste-skill was available. Impeccable's automated engine was unavailable in this environment; its installed craft guidance was read directly. Chart searches returned inappropriate forecast/waterfall suggestions, which were rejected; observed-point plots with error bars were chosen from the actual scientific data requirements.

## Data pipeline and provenance

`export_acquisition.py` reads the original M10 manifest, verifies all original archive hashes, and writes only `observatory/public/acquisition/`. It performs no model training or inference.

- `index.json`: schema version1, run path, chunk size50, per-file SHA-256 and byte sizes, original archive hash and source-manifest location.
- `streams.json`:100 stream descriptors, real pair seed/direction/condition, count,20 chunk paths, case-index and evaluation paths, original trace hash and checkpoint initialization provenance.
- `<pair>-<direction>/<arm>/<chunk>.json`: contiguous50-record slices; all100,000 original records are retained exactly and can be reconstructed in order.
- `cases.json` per stream: ordered success/failure, changed/unchanged, early/middle/late and actual message indexes. Filters include failures, not just positive examples. They use retrospective evaluator outcomes, clearly labeled as viewer case selection.
- `evaluation.json` per stream: first24 original examples in source order for IID/mixed-novel × native/foreign, with identical candidates/messages/labels at checkpoints0/100/500/1000. Probabilities/decisions/checkpoint paths are copied exactly. This is an explicit bounded inspection excerpt; aggregate curves use the complete held-out panels.
- `curves.json` and `controls.json`: deterministic copies of the completed M10 paired summary/control rows, not hardcoded reference percentages. `sources.json` contains original trace/prediction/summary hashes and founding-model source hashes.

The full generated export remains on disk and ships with Vite, but is ignored in Git to avoid duplicating approximately100MiB of generated research data. The read-only exporter, public README and the committed visualization manifest make it reproducible. Existing M10 source checkpoints remain local, not downloaded by the browser. `sync_personal_website.py` now includes the acquisition JSON subtree in the existing static BABEL deployment workflow.

## UI components and behavior

`Acquisition.tsx` implements four connected views:

1. **Interaction replay**: pair, direction and five-method selection; Play/Pause/Previous/Next/Restart, direct numbered seek, scrub timeline and five playback speeds. Each source record has six ordered explanatory events: actual speaker message; learner-visible context; pre-update probabilities; sampled action; condition-permitted feedback; recorded update/post-update probabilities. Default0.5× gives2 seconds per event. The speaker/learner letters reflect actual native replay episodes as well as foreign contact. Visual transport timing is illustrative.
2. **Fixed-input beliefs**: choose IID or mixed-novel, native or foreign partner, example and saved checkpoint. Display a bar chart plus all four checkpoint probability vectors on the identical candidate set. Case filters expose failed predictions, changed decisions and novel-target generalization failures. An arbitrary unrecorded checkpoint, e.g.250, produces an explicit unavailable state and removes old probability content.
3. **Learning methods**: synchronized foreign/native plots, method toggles, checkpoint table and95% pair-bootstrap intervals. The same linear x-axis is used for both metrics. Dots/whiskers are measured checkpoints; dashed connectors guide the eye only. Shuffled/constant-message controls and novel-target strata are available separately.
4. **Native forgetting**: the same M10 acquisition/retention comparison, with a separately labeled M9 archive option showing naive adaptation, replay ratios and correct identity. M9's5000 presentations are never merged with M10's1000 interactions. Native loss is computed as initial minus selected native mean; it is signed, not clamped.

Cases, technical mode and full provenance are available without inventing missing activations. Learner action is sampled and can differ from the greedy prediction; pre-update confidence is the probability of the actual sampled action. After-update highlighting denotes the recomputed greedy prediction, not a second action. An optimizer step that leaves the parameter hash unchanged is described honestly as executed without measured parameter movement.

## Information boundary and scientific fidelity

Recorded: original messages, candidates, pre/post probabilities, sampled action, available feedback, losses, optimizer-step flag, model hashes and checkpoint evaluation arrays. Computed: summary table values, native-loss differences, probability bar lengths, case indexes, evidence counts and integrity hashes. Illustrative: spatial layout, object glyphs, channel motion and event timing.

The learner observation object has only candidates/message. Evaluator target/correctness are retrospective viewer annotations, hidden by default and never shown before the post-choice feedback event even if the checkbox is enabled early. Technical mode follows the same stage gating. Moving to another interaction resets the reveal toggle; switching pair/direction/condition remounts the session and resets all historical state. Observation feedback has no label/reward; it uses the recorded stable-referent group and visible candidate-intersection support. Possible-from-context markers are not private target annotations. Reward-only feedback supplies success/failure, not the correct failed alternative. Explicit teaching/native replay reveal the reference after prediction.

The public archive contains evaluator labels for explanation; it is not an access-control sandbox. The actual training boundary was enforced and validated by M10; this frontend does not run a learner or feed its evaluator fields into a model. M10's stable-reference promise is substantial grounding information. High familiar-combination accuracy is not natural-language acquisition, semantic understanding or compositional generalization. Native forgetting and weak unseen-combination performance are presented rather than hidden.

## Deterministic playback and performance

`acquisitionModel.ts` defines the record types, six-event frame mapping, stage-safe presentation and validation. An interaction index maps to chunk `floor(i/50)` and row `i%50`. The shared reducer clamps every seek and pauses on seek. Controls operate on six-event cursor positions; backwards seeking directly reads the original record instead of rolling back mutable beliefs. Asynchronous requests carry an active/name guard, so a previous stream/chunk response cannot replace current data. Pending data halts the logical playback timer without skipping recorded events. Playback does not alter files or training speed.

`AcquisitionStore` verifies every loaded asset's SHA-256 before parsing/display, deduplicates same-file reads and keeps at most six cached files. Failed requests are evicted for explicit retry. Metadata and summary rows are small; only one current50-event chunk and selected case index load initially. Evaluation excerpts load only when that view opens, and M9 files load only when selected. No per-event full model or full100,000-event history is sent to the browser. Browser automation measures actual requested chunk paths and requestAnimationFrame timings; these local timings are not a cross-device rendering guarantee.

Different candidate sets never share an animated probability-bar instance: a new record/example remounts the bars. Within a fixed evaluation input, bar-width transitions are display interpolation only; printed values always remain exact saved endpoints. Reduced motion removes travel/transitions; changing the system setting pauses playback. Keyboard focus is visible; semantic labels, tables and source links accompany plots. On phones content becomes a single column, with contained horizontal scrolling for wide numeric tables, not document-wide overflow.

## Reproduction

From the BABEL project directory:

```sh
.venv/bin/python scripts/export_acquisition.py
npm --prefix observatory test
PYTHONPATH=src .venv/bin/pytest -q
npm --prefix observatory run build -- --base=./
.venv/bin/python -m http.server 5187 --bind 127.0.0.1 --directory observatory/dist
node scripts/verify_acquisition_browser.mjs http://127.0.0.1:5187/ --record
```

Open `http://127.0.0.1:5187/?simulator=acquisition`. The existing `python -m babel.simulator_server` can serve the built static assets as well; no extra backend service is necessary. The full local archive is required to regenerate data, but playback needs only the static export.

## Verification and evidence

- Python:98 tests pass, including3 new export tests. They hash-check every exported file, reassemble all100,000 interactions against original JSONL, check case/message indexes, compare all fixed-input excerpts with NPZ arrays and recompute cohort means from raw evaluation rows.
- Frontend:45 tests pass, including6 new tests for stream coverage, ordering, probability integrity, observation/feedback boundaries, deterministic seek/playback, same-input checkpoint alignment, missing checkpoints, hash validation, request deduplication, six-file cache bound and retry behavior.
- TypeScript and production Vite build pass. No neural model or historical data is changed.
- Real Chromium exercise covers all six events, both directions, alternate pair, all five conditions, native replay, sampled versus greedy choice, reveal gating, technical quantities, direct/relative/cross-chunk/backward seeks, restart, play/pause/speed, case/message filtering, fixed-input probabilities, nonexistent checkpoints, novel failures, controls, method toggles, separate M9/M10 archives, old-room navigation/Back, corrupt-chunk rejection/retry, focus and reduced motion.
- Screenshots cover first contact, every condition, feedback/update, technical quantities, fixed-input checkpoints, missing checkpoint, failed generalization, native examples, method/control curves, separate forgetting archives and all four views at768px and390px. Screenshot inspection caught and corrected inherited legacy light/flex panel styles and low-contrast selected buttons. See [screenshots](screenshots/acquisition/).

The machine-readable browser report is `screenshots/acquisition/verification.json`; actual playback recording is `recorded-acquisition.mp4` in that directory. The published version is verified separately after synchronization. No new experiment or training is part of this integration.

Final local measurements:2,204 hashed data files totaling101,527,352 bytes; the initial six acquisition requests total668,321 bytes (including the manifest), of which just one is a50-event chunk. The browser's full functional path fetched13 distinct chunks, not all2000 chunks. A120-frame local requestAnimationFrame sample had median/p95 approximately16.7ms; this measures scheduling on this machine and is not a universal rendering claim. Actual recorded playback contains52 screencast frames over6.50 seconds. Tables retain exact printed endpoint percentages while visual widths may ease on identical inputs. The technical record uses zero-based candidate indices; viewer object labels are one-based.

Remote safety check before synchronization confirmed the personal site's current deployment remained the prior BABEL release (`3416ea9b-2e23-48db-92e6-d9d3ecfde535`); no intervening personal-site deployment was overwritten. Only the BABEL static subtree and its cache headers are updated in the existing deployment package, without rebuilding unrelated personal-site source changes.

Additional historical regression: the existing `verify_laboratory_browser.mjs` was run unchanged except for a temporary output-directory override to `screenshots/acquisition-regression/` so old screenshots were preserved. All six historical Laboratory/Genesis/Atlas/First Contact/Protocol/Evolution rooms passed actual control/data checks at1440,768 and390px, including source probabilities, label gating, frozen replay, navigation/Back, reduced motion and corrupt-data retry. The report is `screenshots/acquisition-regression/verification.json`.

Synchronization backup: `/var/folders/jw/vdkzqhxn7lv3lf4dxx41xs140000gn/T/babel-release-rijjn6gi`.2,238 BABEL runtime files (including2,205 acquisition JSON files) were hash-verified and copied into the existing deployment package. Full original M0–M10 model/data artifacts remain local and unchanged.
