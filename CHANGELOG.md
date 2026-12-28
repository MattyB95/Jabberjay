# Changelog

All notable changes to Jabberjay are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Jabberjay follows [PEP 440](https://peps.python.org/pep-0440/) versioning, aiming to remain compatible with [Semantic Versioning](https://semver.org/spec/v2.0.0.html) where possible.

---

## [Unreleased]

_Nothing yet._

---

## [0.3.1] — 2026-12-28

Fixes RawNet2 on PyTorch 2.16: in 0.3.0, which allows any `torch>=2.15.0`,
RawNet2 failed to load on a fresh install. Also limits on input audio that
stop a crafted file from exhausting memory, a dependency refresh and CI
fixes. No changes to results for audio within the new limits.

### Security
- **Input audio is bounded** — the sample rate comes from the file header (or
  the caller) and every model resamples the whole clip, so a few-KB file
  could exhaust memory in a service that scores uploaded audio: a header
  claiming 1 Hz was upsampled up to 22,050×, and a rate sharing no factor
  with 16 kHz (such as 44,101 Hz) made torchaudio build a ~2.8 GB resampling
  kernel. `detect()` and `load()` now accept only whole-number sample rates
  from 4 kHz to 384 kHz and at most ten minutes of audio, raising
  `ValueError` otherwise. HuBERT, Wav2Vec2 and WavLM read the whole clip at
  once and their memory grows with its length (HuBERT on CPU needs ~3 GB
  for 60 s and ~5.6 GB for 5 minutes), so they take at most 60 seconds,
  enforced while the file is loaded so a longer one is never fully decoded.
  `load()` checks the header's rate before decoding anything, then reads in
  blocks averaged to mono straight into one buffer, counting only the
  frames each read returns, and stops one frame past the limit, so memory stays bounded whatever the header claims for the
  rate, length or channel count (the largest file allowed, 384 kHz × 10
  minutes, peaks at 1.0 GB); `prepare_audio` checks the length from the
  array's shape before converting it. AST now drops samples past the ~10 s
  of frames it scores before feature extraction, which kept growing with
  the clip; its scores are bit-identical. The limits are `MIN_SAMPLE_RATE`, `MAX_SAMPLE_RATE`,
  `MAX_DURATION_SECONDS` and `MAX_WHOLE_CLIP_SECONDS` in
  `Jabberjay.Utilities.audio`. Rates whose torchaudio kernel would be huge
  are resampled with soxr instead, and HuBERT, Wav2Vec2, WavLM and AST now
  resample through the same guarded path rather than inside the
  transformers pipeline; every standard rate makes the same torchaudio call
  as before
- **PyPI publishing runs in protected deployment environments** — the
  publish jobs now run in the `testpypi` and `pypi` GitHub environments, so
  the trusted publishers can be bound to them. Before, the only branch gate
  was the job's `if:`, which anyone able to push a branch could edit

### Fixed
- **RawNet2 loads on PyTorch 2.16** — torch 2.16 refuses to load legacy
  (pre-1.6 format) checkpoints with `weights_only=True`, which made RawNet2
  fail with `UnpicklingError`. The pinned weights now point to a revision of
  `MattyB95/pre_trained_DF_RawNet2` re-saved in the zipfile format; the
  weights are identical, so results are unchanged, and the new checkpoint
  loads on torch 2.15 as well

### Dependencies
- `torch` 2.15.0 → 2.16.0 (lockfile; pulls in newer NVIDIA CUDA wheels on
  Linux: `nvidia-cublas` 13.4.3.11, `nvidia-cudnn-cu13` 9.28.1.4,
  `nvidia-nccl-cu13` 2.32.3, `nvidia-nvshmem-cu13` 3.8.0,
  `nvidia-cusparselt-cu13` 0.8.1.post1), `huggingface-hub` 2.7.0 → 2.8.0;
  verified with the integration suite — every model still matches its
  recorded reference scores
- Dev: `ty` 1.4.0 → 1.5.0, `ruff` 0.17.7 → 0.17.8, `mkdocs-material` 9.8.2 →
  9.8.3, `coverage` 7.18.1, `mkdocstrings-python` 2.0.12
  (`pymdown-extensions` 14.1, `markdown` 3.11.5; docs build unchanged)
- Spectra pins moved to the latest commits of `lab260/spectra_0`,
  `lab260/Spectra-AASIST` and `lab260/Spectra-AASIST3`; the newer commits
  add benchmark scores, model cards and the publisher's own scripts, and
  `model.safetensors` (the only file Jabberjay loads) is byte-identical, so
  results are unchanged. Every other model was already pinned to its latest
  commit
- Lockfile refreshed to the latest compatible release of every package
  (including `filelock` 4.7.0, `urllib3` 2.8.1, `regex` 2026.12.31,
  `typer` 0.30.2, `httpx2` 2.18.3, `kernels` 0.19.3)
- `soundfile>=0.14.0` is a direct dependency again: `load()` now decodes
  through it in bounded blocks (it was already installed via librosa)
- Dependency floors raised to these versions: `huggingface-hub>=2.8.0`;
  dev: `ty>=1.5.0`, `ruff>=0.17.8`, `mkdocs-material>=9.8.3`. `torch` stays
  at `>=2.15.0` for this patch release, as RawNet2 now loads on both 2.15
  and 2.16; every other floor already matched the latest release

### Added
- `scripts/resave_rawnet2_checkpoint.py` — re-saves the original RawNet2
  checkpoint (pinned in the script to its legacy revision) in PyTorch's
  zipfile format and verifies the weights are unchanged

### Changed
- **CodeQL scans GitHub Actions workflows again** — `codeql.yml` now analyses
  `actions` alongside `python`, restoring the workflow scanning the earlier
  CodeQL default setup did (its `/language:actions` results had gone stale
  since September)
- **`sync-develop.yml` no longer wipes unreleased work** — it resets `develop`
  to `main` only when their files are identical, so the reset can never
  discard anything. After a hotfix merged straight into `main`, it now fails
  with an error instead of discarding `develop`'s unreleased commits, and the
  reset's `--force-with-lease` is pinned to the commit that was checked
- `uv audit` in CI ignores GHSA-rr9w-vmjp-9cg9 (Pillow `ImageMath`) until a
  fixed Pillow is released; Jabberjay only uses `PIL.Image`, so it is not
  affected, and the advisory was failing the lint job and blocking the test
  matrix
- **PyPI publishing skips versions already on PyPI** — a push to `main`
  without a version bump (a hotfix PR) previously failed CI at "Publish to
  PyPI" with "File already exists"; it now skips with a notice when PyPI
  lists both the wheel and the sdist, and fails if PyPI can't be reached
  (within 60 s) or a release is missing either file. Publish runs queue
  in order rather than overlap or replace one another, so quick pushes to
  `main` can't race to upload or drop a waiting release
- RawNet2's loader is now tested to use `weights_only=True`, as DFArena's
  already was

---

## [0.3.0] — 2026-12-15

Drops Python 3.12 support so the whole project can move to librosa 1.1, plus
a full dependency refresh. No changes to Jabberjay's code or results.

### Removed
- **Python 3.12 support** — `requires-python` is now `>=3.13`, matching
  librosa 1.1's own floor. CI matrix, trove classifiers, `black` targets, and
  the README and docs updated to match

### Dependencies
- `transformers` 5.23.0 → 5.27.1, `huggingface-hub` 2.4.0 → 2.7.0,
  `scikit-learn` 1.9.1 → 1.10.0, `numpy` 2.5.4 → 2.5.5, `PyYAML` 6.0.3 →
  6.0.5, `soxr` 1.2.0 (lockfile; verified with the integration suite — every
  model, including the pickled Classical KNN under scikit-learn 1.10, still
  matches its recorded reference scores)
- `librosa` 1.0.1 → 1.1.0 (requires Python ≥ 3.13, hence the drop above)
- New transitive dependencies: `transformers` now pulls in `kernels` 0.19.1
  (which emits harmless `DeprecationWarning`s about `Py_tp_repr` slots on
  Python 3.15) and, via `typer` 0.29, `pydantic` 2.14
- Lockfile refreshed to the latest compatible release of every package
  (including `filelock` 4.6.1, `certifi` 2026.11.20, `regex` 2026.12.10)
- Runtime dependency floors raised to these versions:
  `transformers>=5.27.1`, `huggingface-hub>=2.7.0`, `scikit-learn>=1.10.0`,
  `numpy>=2.5.5`, `PyYAML>=6.0.5`, `librosa>=1.1.0`, `loguru>=0.8.0`
- Dev: `ty` 0.0.104 → 1.4.0 (major version jump; no config or code changes
  needed), `black` 26.12.0, `ruff` 0.17.7, `mkdocs-material` 9.8.2,
  `mkdocstrings-python` 2.0.11 (`pymdown-extensions` 12.3 → 14.0, docs build
  unchanged), `coverage` 7.18.0; `astral-sh/setup-uv` 10.4.2,
  `github/codeql-action` 4.39.7. Dev dependency floors raised to these
  versions

### Changed
- **`soundfile` no longer declared directly** — Jabberjay never imports it;
  it is used only by `librosa` to decode audio, and `librosa` already requires
  it, so it is still installed
- **Dependency upper bounds removed** — `numpy`, `torch`, and `torchaudio` no
  longer carry `<3` caps, so Jabberjay no longer blocks a future major release
  in users' environments; the integration suite and Dependabot catch breaking
  releases instead
- **Integration tests run on release PRs** — the real-weights integration
  workflow now also runs on pull requests into `main`, so every release is
  verified against real model weights before it is published (previously
  weekly and manual only); it is a required check for merging into `main`
- Integration workflow timeout lowered from 30 to 15 minutes
- `ty` now type-checks against Python 3.13, the oldest supported version, so
  use of newer-only APIs is caught
- PyPI project page links to the documentation site; `SECURITY.md` points to
  GitHub private vulnerability reporting; stale secrets note removed from the
  CI workflow (publishing uses trusted publishing, not API tokens)

---

## [0.2.0] — 2026-11-24

### Fixed
- **Classical labelled every clip Bonafide** — the KNN classifier's classes
  are the strings `"Genuine.wav"` / `"Synthetic.wav"`, and the result was
  built with `bool(prediction)`, which is `True` for both. Classes are now
  mapped through the label normaliser, so Classical returns Spoof for
  synthetic audio (it now gets both reference clips right, and flags three of
  four macOS TTS voices). **Any Classical result from 0.1.3 or earlier should
  be re-run.**
- **WavLM's labels were inverted** — the checkpoint ships without `id2label`,
  and its class 0 is *spoof*, not bonafide as the generic normaliser assumed.
  Neither the model card nor its paper states the mapping; it was established
  empirically (four macOS TTS voices all score class 0 at 99.98%, the
  bonafide reference clip scores class 1 at 99.96%) and is now set explicitly.
- **Invalid pre-loaded audio produced silent nonsense** — `detect()` now
  validates `(samples, sample_rate)` input before any model runs: NaN/inf,
  >2-D, non-numeric and empty arrays raise a clear `ValueError` (previously
  e.g. Spectra0 returned `Spoof nan%`); integer PCM such as `int16` is scaled
  to [-1, 1] (previously Spectra0 scored raw integers); multi-channel audio is
  downmixed to mono (previously four different internal errors); and silent
  audio logs a warning.
- **Classical and VIT depended on how audio was loaded** — both were trained
  on audio at 22.05 kHz but used whatever rate they were given, so the same
  clip passed pre-loaded at its native rate scored differently (Classical:
  100% vs 80%). Both now resample to 22.05 kHz themselves.

### Added
- **`Jabberjay.clear_cache()`** — releases every loaded model and returns the
  memory to the OS and GPU. Models were previously held for the life of the
  process with no way to free them; a full sweep on a 16 GB machine swapped so
  hard that warm 0.1 s inferences took 10–150 s.
- **Full `scores` for every model** — Classical and RawNet2 now return both
  class probabilities too, so `DetectionResult.scores` is always a two-entry
  list (it defaults to `[]` instead of `None`).
- **Case-insensitive model, dataset and visualisation names** — in both
  `detect()` (`model="vit"`) and the CLI (`-m vit`). An unknown name raises
  `InvalidChoiceError` listing the valid choices; it subclasses both
  `ValueError` and, for compatibility, the `KeyError` raised before.
- **Reference-score integration tests for every model** — all 21
  model/dataset/visualisation combinations are run on both reference clips and
  compared with recorded scores (`just test-integration`), so a dependency
  upgrade that changes real predictions now fails a test.
- Documentation of how much audio each model actually scores: RawNet2,
  DFArena1B and the Spectra family only the first ~4 s, AST the first ~10 s.

### Changed
- **`load()` keeps the file's native sample rate** instead of resampling to
  22,050 Hz. Each model resamples once, to the rate it was trained at,
  instead of twice.
- **Spectra models load ~5× faster** (cold start ~11 s → ~2 s) — they are
  built on the meta device and adopt the checkpoint tensors directly, as
  DFArena1B already did, instead of randomly initialising ~300M parameters
  only to overwrite them.
- **Model loads are thread-safe** — concurrent `detect()` calls that miss the
  cache together now load a model once rather than once per thread.
- **Model dispatch is table-driven** — the eleven per-model handler methods in
  `jabberjay.py` are replaced by one `_MODELS` table, and the three VIT
  visualisation sub-packages are merged into `Models/Transformer/VIT/run.py`.
- **ty rule names updated for ty 0.0.104** — `invalid-mutable-override` →
  `incompatible-mutable-override`, `unresolved-attribute` →
  `missing-attribute`, and `invalid-return-type` → `invalid-explicit-return`
  in `pyproject.toml` and the inline `ty: ignore` comments. The old names
  raised `renamed-rule` warnings that made `ty check` exit non-zero and
  failed the CI lint job.
- CI enforces 100% coverage (was 80%), cancels superseded pull-request runs,
  and pins every GitHub Action to a commit SHA. Pre-commit runs black and ruff
  through `uv run`, so their versions come from `uv.lock` instead of drifting.
- `safetensors` is now a declared dependency (it was only transitive).

### Security
- **Every Hugging Face download is pinned to a reviewed commit** —
  previously only DFArena1B was. All 22 repositories are listed in
  `Jabberjay.Utilities.hugging_face.REVISIONS`, and an unpinned repository is
  refused. This matters most for the Classical model, a pickled `.joblib`
  that would execute arbitrary code if its repository were compromised.

---

## [0.1.3] — 2026-11-05

### Added
- **DF Arena 1B model** (`Model.DFArena1B`) — Idiap's
  [Speech-Arena-2025/DF_Arena_1B_V_1](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1)
  (RAPTOR, [arXiv:2603.06164](https://arxiv.org/abs/2603.06164)): a
  Wav2Vec2-XLS-R-1B encoder with attention-gated layer fusion and a
  Conformer head, the strongest open-weights system on the
  [Speech DF Arena](https://huggingface.co/spaces/Speech-Arena-2025/Speech-DF-Arena)
  leaderboard (pooled EER 9.52%; 0.91% on In-the-Wild). Implemented natively
  rather than via `trust_remote_code`: the checkpoint is pinned to a
  reviewed revision, loaded with `weights_only=True` and `strict=True`, and
  built on the meta device so the 1B parameters aren't randomly initialised
  first. **The weights are licensed for non-commercial use only**; ~4.6 GB
  download
- **`download_pretrained_model(..., revision=)`** — optional commit pin
- **`preprocess(..., preemphasis=)`** in `Models/Spectra/shared.py` — DF
  Arena shares Spectra's resample + 64600-sample pad/crop but not its
  preemphasis
- **Opt-in integration tests** (`pytest -m integration`) — run DF Arena 1B
  against its real pinned checkpoint on the bonafide/spoof reference clips,
  proving the native port loads with `strict=True` and reads the logits in
  the right order. Deselected by default and skipped unless the weights are
  already cached, so a plain `pytest` never triggers the ~4.6 GB download;
  the weekly integration workflow runs them after the model sweep with
  `JABBERJAY_REQUIRE_WEIGHTS=1`, which turns a missing checkpoint into a
  failure rather than a silent skip
- **Python 3.15 support** — added to the CI test matrix, the PyPI
  classifiers, and black's `target-version`. Verified locally on 3.15.2: the
  unit suite passes and the full model sweep gives results identical to 3.14.
  PyYAML has no 3.15 wheels yet, so it builds from source on install (pure
  Python, without the optional libyaml C extension). 3.15 is also now the
  default development version: `.python-version`, `ty`'s target, the lint
  and docs CI jobs, the weekly integration sweep, and the uploaded coverage
  report all use it. 3.12–3.14 remain fully supported and tested
- **`just test-integration`** — runs the opt-in integration tests

### Fixed
- **README links on PyPI** — the social preview image, the example-script
  links, and the `CONTRIBUTING.md` link were relative paths, which break on
  the PyPI project page; they now point at GitHub
- **Stale model lists** — the `CITATION.cff` and `.zenodo.json` abstracts
  listed only the original seven model families (now including the Spectra
  family and DF Arena 1B), and the README / getting-started / CLI examples
  and `examples/choosing_a_model.py` were missing DF Arena 1B
- **Docs accuracy** — the score breakdown was described as "transformer
  models" only (it covers every model except Classical and RawNet2), the
  README's sample CLI output didn't match the real output, and the
  getting-started comparison table truncated longer model names

### Security
- **`msgpack` floor added at `>=1.2.4`** — closes
  [CVE-2026-114613](https://github.com/advisories/GHSA-j586-36cw-2gc2)
  (high), an unbounded memory leak in the msgpack C extension on
  `strict_map_key` validation failure. `msgpack` is a transitive
  dependency (via `librosa`), so it is now declared directly: the lockfile
  moving to 1.2.4 alone left existing environments free to keep the
  vulnerable 1.2.2

### Changed
- **Dependency floors raised to current releases** — `huggingface-hub>=2.4.0`
  (previously `>=1.31.0`, still admitting the untested 1.x line),
  `matplotlib>=3.11.2`, `numpy>=2.5.4`, `pillow>=13.0.0`,
  `scikit-learn>=1.9.1`, `torch>=2.15.0`, `torchaudio>=2.11.1`,
  `transformers>=5.22.1`, so every install resolves to the versions the
  full model sweep was verified against
- **Model licence policy** — models no longer have to be Apache 2.0 or MIT:
  other licences, including non-commercial, are accepted when the licence
  is flagged in the README and docs (as DF Arena 1B's is).
  `CONTRIBUTING.md` and the model-request issue template are updated to
  match, and the contributor guide now covers safe weight loading and every
  place a new model must be listed
- **`ty` now type-checks the whole repository** (tests, examples, scripts),
  not just `src/`, in CI, pre-commit, and `just type-check`; the six test
  diagnostics this surfaced are fixed
- **Smaller sdist** — `social_preview.png` is no longer packaged (580 KB →
  436 KB)

### Dependencies
- `torch` 2.14.1 → 2.15.0, `torchaudio` 2.11.0 → 2.11.1, `transformers`
  5.20.1 → 5.22.1, `huggingface-hub` 2.2.0 → 2.4.0 (lockfile; verified with
  the full model sweep — every result is identical to v0.1.2), plus the
  CUDA 13.0 → 13.2 runtime wheels and `triton` 3.9.0 that `torch` 2.15
  pulls in on Linux
- Lockfile refreshed to the latest compatible release of every package
  (~50 transitive updates, including `python-dateutil` 2.9 → 4.0 via
  `matplotlib`, `numba` 0.68.1, `contourpy` 1.4.0)
- Dev: `ruff` 0.17.3, `ty` 0.0.97, `pytest` 9.2.0, `mkdocs-material` 9.8.0,
  `mkdocstrings` 1.0.8 (`pymdown-extensions` 12.3, `watchdog` 7.1.0);
  `astral-sh/setup-uv` 10.3.3. Dev dependency floors raised to these
  versions and the `ruff-pre-commit` hook rev bumped to v0.17.3 to match

---

## [0.1.2] — 2026-10-25

### Fixed
- **SpectraAASIST and SpectraAASIST3 predictions were effectively random** —
  lab260's checkpoints nest each AASIST encoder residual block one level
  deeper (`aasist.enc.enc.N.0.*`) than our port (`aasist.enc.enc.N.*`).
  `PyTorchModelHubMixin.from_pretrained()` defaults to `strict=False`, so the
  mismatch was silent and the entire six-block encoder stayed randomly
  initialised — scores changed from process to process and the bundled
  sample clips were misclassified. Each block is now wrapped in its own
  `nn.Sequential` to match upstream, and logits are verified bit-identical
  to lab260's reference `model.py` for all three Spectra models

### Changed
- **Spectra models now load strictly** — `load_pretrained()` passes
  `strict=True`, so any future checkpoint/architecture drift raises instead
  of silently leaving layers uninitialised
- **Spectra first-run download halved** — the Wav2Vec2-XLS-R-300M encoder is
  now built from its config alone instead of downloading the 1.27 GB
  `facebook/wav2vec2-xls-r-300m` weights, which every Spectra checkpoint
  overwrites with its own fine-tuned copy anyway. Also removes the
  `Wav2Vec2Model LOAD REPORT` noise printed on every Spectra load
- **VIT spectrograms render without pyplot** — `get_image()` draws onto a
  bare `matplotlib.figure.Figure`, so no GUI backend is started. Output is
  pixel-identical, but `detect()` with VIT now works off the main thread and
  on Python builds without Tk
- **ty `invalid-mutable-override` ignored under `Models/`** — ty 0.0.89
  flags every idiomatic `nn.Module.forward()` override because torch types
  `forward` as a mutable `Callable` attribute

### Dependencies
- `huggingface-hub` 1.31.0 → 2.2.0, `transformers` 5.17.0 → 5.20.1,
  `torch` 2.14.0 → 2.14.1, `pillow` 12.3.0 → 13.0.0, `numpy` 2.5.3 → 2.5.4,
  `scikit-learn` 1.9.0 → 1.9.1, `matplotlib` 3.11.1 → 3.11.2 (lockfile;
  verified with the full model sweep — every non-Spectra result is
  identical to v0.1.1)
- Dev: `black` 26.10.1, `ruff` 0.17.1, `ty` 0.0.89, `pre-commit` 4.7.0
  (pre-commit hook revs bumped to match); `astral-sh/setup-uv` 10.3.0

---

## [0.1.1] — 2026-09-15

### Fixed
- **RawNet2 pretrained weights failed to load** — `RuntimeError: Missing
  key(s) in state_dict: "Sinc_conv.filters"`. A prior refactor turned
  `SincConv.filters` into a persistent buffer, requiring it in the
  checkpoint's state dict, but the pretrained weights on Hugging Face were
  saved before that change and never contained the key. `filters` is
  deterministically derived from the Sinc/Mel formula at init time rather
  than learned, so the buffer is now registered as non-persistent
  (`persistent=False`), excluding it from the state dict on save and load.

---

## [0.1.0] — 2026-09-10

### Removed
- **Python 3.11 support** — `requires-python` is now `>=3.12`, matching
  librosa 1.0's own floor. CI matrix, trove classifiers, and `black` targets
  updated to match
- **`audioread` dependency** — librosa 1.0 no longer uses it; the
  `import audioread.exceptions` handling in `Jabberjay.load()` and the
  `audioread` pytest warning filter are gone

### Added
- **GPU acceleration for the transformer models** — the `transformers` pipeline
  backends (AST, VIT, HuBERT, Wav2Vec2, WavLM) now load onto the best available
  device instead of always running on CPU, and `get_device()` detects Apple
  Silicon (`mps`) in addition to CUDA
- **CLI `--help` text** — every argument now carries a description, and the
  README / docs document the exit codes
- **Integration workflow** — a weekly / manually-dispatched job runs the full
  model sweep (`examples/run_all.py`) end-to-end against real weights, catching
  upstream API breaks that the fully-mocked unit suite cannot

### Changed
- **`librosa` floor raised to `>=1.0.0`** — librosa 1.0 drops the `audioread`
  decode backend entirely (soundfile-only), so `pip install Jabberjay` on a
  fresh machine no longer pulled in `audioread` and `import Jabberjay` failed
  with `ModuleNotFoundError` ([#33](https://github.com/MattyB95/Jabberjay/issues/33))
- **Dependency floors raised to current releases** — `huggingface-hub>=1.31.0`,
  `joblib>=1.6.0`, `numpy>=2.5.3`, `torch>=2.14.0`, `transformers>=5.17.0`,
  and the dev tools `pre-commit`, `ruff`, `ty`
- **CI enforces the lockfile** — `uv sync --locked` in the CI and docs
  workflows so `pyproject.toml` / `uv.lock` drift fails the build
- **Dependabot** switched from the `pip` ecosystem to `uv` so lockfile updates
  are proposed alongside `pyproject.toml` changes

### Fixed
- **`Jabberjay.load()` error messages** — a missing path raises a clear
  `FileNotFoundError`; a path that exists but is not decodable audio (a
  directory, a non-audio file) now reports the real cause as `ValueError`
  rather than a misleading "not found"
- **CLI error handling** — expected failures (missing file, invalid argument
  combination) print a one-line `Error: …` message and exit 1 instead of
  dumping a traceback
- **Spectra preprocessing** — `preprocess()` raises a clear `ValueError` on
  empty input instead of a `ZeroDivisionError`, matching RawNet2's behaviour

---

## [0.0.15] — 2026-08-10

### Security
- **`torch` floor raised to `>=2.13.0`** — closes [CVE-2025-3000](https://github.com/advisories/GHSA-rrmf-rvhw-rf47)
  (memory corruption via `torch.jit.script`). The lockfile had already
  resolved past the vulnerable range, but the published dependency floor
  hadn't, so a fresh install could still land on `torch` 2.12.1
- **`setuptools` locked to 84.0.0** — closes
  [GHSA-h35f-9h28-mq5c](https://github.com/advisories/GHSA-h35f-9h28-mq5c),
  a MANIFEST.in exclusion bypass via NFC/NFD Unicode normalization
  collisions on macOS APFS/HFS+

### Fixed
- **RawNet2 missing resample/pad** — `predict()` fed audio straight into
  the model with no resampling and no length normalization. RawNet2's
  `SincConv` filters are hardcoded to 16kHz and the model was trained on
  fixed 64600-sample windows, but `Jabberjay.load()` produces 22050Hz
  audio by default — every other torch backend (the Spectra family)
  already resampled and padded correctly; RawNet2 was the outlier,
  silently miscalibrating scores with no error
- **Spectra0 / SpectraAASIST decision threshold** — `predict()` derived
  the Bonafide/Spoof verdict via softmax + argmax (equivalent to
  thresholding the bonafide logit at 0), rather than lab260's own
  EER-tuned calibrated threshold (`-1.0625009` for Spectra0, `-1.140625`
  for SpectraAASIST, both documented on their model cards). Argmax could
  silently disagree with the intended verdict on borderline samples.
  `SpectraAASIST3` is intentionally left unchanged — its `classify()`
  default is undocumented and identical to Spectra0's value in both
  Jabberjay's and lab260's own upstream code, almost certainly a stale
  copy-paste rather than a real calibration
- **AST pipeline missing `sampling_rate`** — HuBERT, Wav2Vec2, and WavLM
  all pass `sampling_rate=16000` to the shared pipeline helper; AST was
  the one backend omitting it
- **`EnumAction` fallthrough** — `__call__` relied entirely on
  `parser.error()` raising `SystemExit`; it now returns explicitly on the
  invalid-choice path instead of falling through to an unassigned value

### Changed
- **Dependencies refreshed** to latest compatible versions
  (`huggingface-hub` 1.22→1.27, `transformers` 5.13→5.15, `matplotlib`,
  `ruff`, `ty`, `mkdocs-material`, `mkdocstrings`, `pre-commit`, and
  ~15 transitive packages)
- **Pre-commit hook pins bumped** (`black`, `ruff-pre-commit`,
  `pre-commit-hooks`) and the `astral-sh/setup-uv` GitHub Action bumped
  from major `v7` to `v9` — the floating major tag had been stuck two
  versions behind since it doesn't cross major-version boundaries
- **VIT pipeline loader consolidated** — the identical
  `@cached_loader`-wrapped `pipeline(task="image-classification", ...)`
  loader duplicated across `ConstantQ`, `MFCC`, and `MelSpectrogram`
  moved into `Transformer/VIT/utility.py` as `load_pipeline()`, sharing
  one cache across the full dataset × visualisation matrix instead of
  three separate small caches
- **Device selection deduplicated** — `"cuda" if torch.cuda.is_available()
  else "cpu"` plus its debug log, previously repeated independently in
  `RawNet2`, `Spectra0`, `SpectraAASIST`, and `SpectraAASIST3`, now lives
  in `Utilities/device.get_device()`
- **Removed a redundant canvas draw** in VIT's `get_image()` —
  `plt.savefig()` already redraws the canvas internally

---

## [0.0.14] — 2026-07-07

### Added
- **Cache-hit regression tests** — direct unit tests for the new
  `cached_loader()`/`clear_all()` registry (cache hits, per-argument
  isolation, `maxsize` eviction, multi-loader clearing), plus one "loaded
  once across repeated calls" test per caching integration point
  (`pipeline.py`, VIT, the shared Spectra loader, RawNet2, Classical)

### Changed
- **Model/pipeline caching** — every model family (`HuBERT`, `Wav2Vec2`, `WavLM`,
  `AST`, `VIT`, `Spectra0`, `SpectraAASIST`, `SpectraAASIST3`, `RawNet2`,
  `Classical`) now caches its loaded weights in-process via a new
  `Utilities/model_cache.py` helper, instead of reloading them from disk on
  every `detect()` call. Bounded per-model (`maxsize=1`-`8`) so memory doesn't
  grow unbounded across a long sweep like `examples/run_all.py`
- **Ruff rule set expanded** — added `UP` (pyupgrade), `B` (bugbear), `SIM`
  (simplify), and `RUF`, none of which conflict with black; fixed the
  resulting findings across the first-party codebase (unused unpacked test
  variables, missing exception chaining, nested `with` statements, ambiguous
  unicode in comments/docstrings). `Models/RawNet2/model.py` is exempted from
  the new categories via `per-file-ignores` since it's vendored third-party
  code (see `coverage.omit`)
- **`CONTRIBUTING.md` "adding a new model" template updated** — it predated
  the `run_pipeline()` consolidation and would have produced duplicate,
  uncached code; now shows the current pattern and documents
  `Utilities.model_cache.cached_loader` for non-pipeline models
- **Dependencies updated** — all runtime and dev dependencies bumped to their
  latest compatible versions (notably `huggingface-hub` 1.14→1.22,
  `transformers` 5.8→5.13, `scikit-learn` 1.8→1.9, `ty` 0.0.35→0.0.56,
  `ruff` 0.15.12→0.15.20); no code changes required

### Fixed
- **CLI crash on non-UTF-8 consoles** — `jabberjay <audio>` raised
  `UnicodeEncodeError` when stdout used a non-UTF-8 encoding (e.g. Windows
  `cp1252`, the default outside Windows Terminal/UTF-8 mode), because
  `DetectionResult.__str__` embeds `✔️`/`❌`. `main()` now reconfigures
  stdout/stderr to UTF-8 on startup

---

## [0.0.13] — 2026-05-31

### Changed
- **Spectra preprocessing centralised** — `_preprocess()`, `_TARGET_SR`, and `_MAX_LEN`
  extracted from `Spectra0`, `SpectraAASIST`, and `SpectraAASIST3` run modules into a
  single `Models/Spectra/shared.py`; no behaviour change
- **Transformer pipeline helper** — `Utilities/pipeline.py` introduces `run_pipeline()`;
  `HuBERT`, `Wav2Vec2`, `WavLM`, and `AST` run modules now delegate to this shared
  function, removing ~40 lines of duplicate boilerplate
- **Exception handling tightened in `load()`** — bare `except Exception` narrowed to
  `(OSError, RuntimeError, EOFError)` so programming errors are no longer silently
  swallowed
- **`list_*` methods no longer print** — `list_models()`, `list_datasets()`, and
  `list_visualisations()` return their lists silently; callers print if needed
- **Dependency upper bounds added** — `numpy`, `torch`, and `torchaudio` now carry
  `<3` upper bounds to guard against silent major-version breaks
- **Docs PR build check** — `docs.yml` now runs `mkdocs build --strict` on every pull
  request so broken documentation is caught before merge; deploy to GitHub Pages
  remains main-only
- **`ty` pre-commit hook** — type-check now runs locally on every commit via
  `.pre-commit-config.yaml`
- **Pytest warning filters added** — `audioread` Python 3.13+ deprecation noise and
  the sklearn pickle-version advisory suppressed in test output

### Fixed
- **`download_pretrained_model()` docstring** — missing docstring added to
  `Utilities/hugging_face.py`

---

## [0.0.12] — 2026-05-31

### Changed
- **Lockfile updated** — `idna` bumped `3.14 → 3.15` and `pymdown-extensions`
  bumped `10.21.2 → 10.21.3` in `uv.lock`; both are indirect dependencies and
  do not affect the published package

---

## [0.0.11] — 2026-05-11

### Added
- **Spectra0 model** — `lab260/spectra_0`; Wav2Vec2-XLS-R-300M encoder + MLP
  bridge + ECAPA-TDNN classifier; EER 0.181% on ASVspoof2019 LA eval
- **Spectra-AASIST model** — `lab260/Spectra-AASIST`; Wav2Vec2-XLS-R-300M
  encoder + MLP bridge + AASIST graph attention network (heterogeneous
  spectral-temporal GAT with linear attention layers)
- **Spectra-AASIST3 model** — `lab260/Spectra-AASIST3`; same architecture as
  Spectra-AASIST but with KAN-Linear (B-spline Kolmogorov-Arnold Network)
  attention layers replacing standard linear layers; EER 0.961% on
  In-the-Wild eval (ASVspoof2019 LA: 0.723%; see `docs/models.md`)
- All three Spectra models registered in the `Model` enum and handler dispatch;
  model-specific `__init__.py`, `model.py`, and `run.py` modules added under
  `src/Jabberjay/Models/`

### Changed
- **README downloads badge** — switched from shields.io PyPI (rate-limited
  upstream) to pepy.tech for reliable download counts
- **README DOI badge** — switched from a Zenodo-hosted SVG (renders as raw
  `DOI` text on GitHub) to a shields.io static badge for correct rendering
- **Dependency pins updated** — `huggingface-hub`, `matplotlib`, `transformers`,
  `mkdocstrings`, `pre-commit`, `ruff`, and `ty` bumped to current latest
  releases in `pyproject.toml`
- **Pre-commit ruff hook ID** — renamed from the legacy alias `ruff` to
  `ruff-check` in `.pre-commit-config.yaml` following upstream rename in
  `astral-sh/ruff-pre-commit`
- **CI `setup-uv` cache input corrected** — `cache: true` replaced with
  `enable-cache: true` in `ci.yml` and `docs.yml`; `cache` is not a valid
  input for `astral-sh/setup-uv@v7` and caused all CI jobs to fail

### Performance
- **`SincConv` filter bank precomputed at init** — the Mel-scale sinc band-pass
  filter bank in `RawNet2/model.py` was rebuilt from scratch on every
  `forward()` call despite being fully deterministic from the constructor
  parameters; computation now runs once in `__init__` and is reused
- **`RawNet2` config cached after first load** — `model_config_RawNet.yaml`
  was parsed on every `predict()` call; a module-level sentinel now ensures
  the file is read once and reused for the lifetime of the process

### Fixed
- **`RawNet2` device log level** — `logger.info` corrected to `logger.debug`
  for device-selection messages, consistent with all other model handlers
- **`Spectra` shared encoder extracted** — `Wav2Vec2Encoder` and `MLPBridge`
  were copy-pasted verbatim into `Spectra0`, `SpectraAASIST`, and
  `SpectraAASIST3` model files; both classes now live in a single
  `Models/Spectra/shared.py` module that all three import from
- **Documentation updated** — models page, CLI reference, index, and getting
  started guide updated to reflect ten model families and all three Spectra
  models; SpectraAASIST3 noted as current recommended model

---

## [0.0.10] — 2026-04-14

### Added
- **`py.typed` marker** — PEP 561 marker file added to `src/Jabberjay/`; downstream
  type-checkers (mypy, pyright, ty) now recognise Jabberjay's inline type hints
- **`justfile` Windows support** — `set windows-shell` directive added so all `just`
  recipes work natively in PowerShell; `clean` and `coverage` split into `[unix]` /
  `[windows]` platform variants; `version` replaced with a cross-platform Python
  one-liner using `tomllib`
- **`tests/conftest.py`** — forces the non-interactive Agg matplotlib backend before
  any test runs, preventing `TclError` failures caused by the uv-managed Python
  distribution not bundling Tk
- **Dependency vulnerability scanning** — `uv audit` step added to the lint job in
  `ci.yml`; scans the lockfile against the PyPI advisory database on every push and PR

### Changed
- **Pre-commit tool versions aligned with dev dependencies** — `ruff` bumped
  `v0.11.2 → v0.15.10` and `black` bumped `25.1.0 → 26.3.1` in
  `.pre-commit-config.yaml` to match the versions resolved in `uv.lock`
- **`ty` pinned** — dev dependency updated from bare `"ty"` to `"ty>=0.0.30"` for
  reproducible installs
- **`black` target-version extended** — `"py314"` added to `[tool.black]` to match
  the Python 3.14 entry in the CI test matrix
- **CI caching enabled** — `cache: true` added to all `astral-sh/setup-uv` steps
  across `ci.yml` and `docs.yml`; coverage artifact retention set to 30 days
- **Docs changelog removed** — `docs/changelog.md` deleted; `CHANGELOG.md` at the
  repository root is now the single source of truth; the MkDocs navigation entry
  has been removed accordingly
- **`label_normalizer.py` type hint tightened** — `raw_scores` parameter type
  narrowed from `list[dict[str, object]]` to `list[dict[str, str | float]]`

### Fixed
- **`TestASTPredict` class name typo** — corrected from `TestASTPRedict` in
  `tests/test_models.py`
- **`test_buffer_closed_on_error` test isolation** — `plt.subplots` now patched in
  the error-path test so the assertion targets the `finally`-block `buf.close()` call
  rather than being short-circuited by a TkAgg `TclError` from real matplotlib

---

## [0.0.9] — 2026-04-04

### Changed
- **Python 3.10 support dropped** — minimum Python version raised to 3.11
  (`requires-python = ">=3.11"`); Python 3.10 classifier removed, CI test
  matrix updated to `["3.11", "3.12", "3.13", "3.14"]`, and documentation
  updated accordingly; follows numpy's requirement of Python >= 3.11
- **Dependency constraints updated to lower bounds** — all runtime dependencies
  (`huggingface-hub`, `joblib`, `librosa`, `loguru`, `matplotlib`, `numpy`,
  `pillow`, `PyYAML`, `scikit-learn`, `soundfile`, `torch`, `torchaudio`,
  `transformers`) now specify `>=` minimum-version constraints, giving library
  users flexibility to resolve their own dependency graphs; `uv.lock` continues
  to provide reproducible installs for development and CI

### Security
- **Pygments updated to 2.20.0** (`uv.lock`) — resolves
  [CVE-2026-4539](https://www.cve.org/CVERecord?id=CVE-2026-4539) /
  [GHSA-5239-wwwm-4pmq](https://github.com/advisories/GHSA-5239-wwwm-4pmq),
  a ReDoS vulnerability in `AdlLexer` affecting Pygments < 2.20.0
  (Dependabot alert [#3](https://github.com/MattyB95/Jabberjay/security/dependabot/3));
  Pygments is a dev/docs dependency via MkDocs and has no impact on the runtime
  library

---

## [0.0.8.post2] — 2026-03-16

### Fixed
- **Zenodo concept DOI corrected again** — updated to `10.5281/zenodo.19056977`
  across `CITATION.cff` and `README.md`

---

## [0.0.8.post1] — 2026-03-16

### Fixed
- **Zenodo DOI corrected** — all references updated from `10.5281/zenodo.19056978`
  to the correct concept DOI `10.5281/zenodo.19056977` across `CITATION.cff`,
  `README.md`

---

## [0.0.8] — 2026-03-16

### Added
- **Zenodo integration** — repository is now archived on Zenodo; concept DOI
  (`10.5281/zenodo.19056977`) added to `CITATION.cff`, README badge row, and
  BibTeX entry in the README citation section
- **`.zenodo.json`** — explicit Zenodo record metadata (creator ORCID,
  affiliation, keywords, related identifiers for PyPI and docs) so archived
  records are consistent and complete
- **Pre-commit hooks expanded** — added `trailing-whitespace`, `end-of-file-fixer`,
  `check-merge-conflict`, `check-added-large-files`, `check-yaml`, `check-json`,
  `check-toml`, and `detect-private-key` from `pre-commit-hooks`; added
  `scripts/sync_version.py` local hook to keep `CITATION.cff` and README BibTeX
  version in sync with `pyproject.toml` automatically on every commit

### Fixed
- **`RawNet2/run.py`** — YAML config loading now raises a descriptive
  `RuntimeError` instead of a raw `OSError`/`YAMLError` if the bundled config
  file is missing or malformed
- **`Utilities/label_normalizer.py`** — removed redundant `float(str(...))`
  double conversion; score is cast directly with `float()`

---

## [0.0.7] — 2026-03-16

### Added
- **`CITATION.cff`** — machine-readable citation metadata for academic use;
  GitHub surfaces this as a "Cite this repository" button; compatible with
  Zenodo, Zotero, and other reference managers
- **Sample rate validation** — `detect()` now raises `ValueError` immediately
  for zero or negative sample rates when a pre-loaded audio tuple is passed,
  preventing silent failures in downstream model inference
- **Test coverage for new behaviour** — 7 new tests covering sample rate
  validation, `BytesIO` buffer cleanup on both success and error paths,
  figure cleanup on error paths, and `Classical.predict()` bonafide/spoof paths

### Changed
- **Dependency minimum versions pinned** — all runtime dependencies now carry
  lower-bound constraints (`torch>=2.0`, `transformers>=4.30`,
  `huggingface-hub>=0.20`, `librosa>=0.10`, etc.) to prevent silent
  incompatibilities on fresh installs
- **Contact and copyright updated** — maintainer email changed to
  `Matthew.Boakes@Gmail.com` across `CODE_OF_CONDUCT.md`, `SECURITY.md`, and
  `pyproject.toml`; `LICENSE` updated to `2024-2026 Matthew Boakes and The
  Alan Turing Institute`
- **`CONTRIBUTING.md` model template corrected** — example `run.py` now uses
  `cast()` + `normalize_pipeline_scores()` (matching real handlers) and the
  handler example uses `_result_from_scores()` instead of building
  `DetectionResult` manually; label normaliser variable names corrected to
  `_BONAFIDE_SUBSTR` / `_SPOOF_SUBSTR` / `_BONAFIDE_EXACT` / `_SPOOF_EXACT`

### Fixed
- **`VIT/utility.py`** — `BytesIO` buffer is now always closed in the
  `finally` block, preventing a resource leak if `Image.open()` or
  `img.load()` raises
- **`Classical/run.py`** — renamed `model` variable to `model_path` to
  accurately reflect that `download_pretrained_model()` returns a file path,
  not a model object
- **`_result_from_scores()`** — parameter type restored to
  `list[PredictionScore]`, keeping the type contract consistent end-to-end
  from model handlers through to `DetectionResult.scores`

---

## [0.0.6] — 2026-03-16

### Added
- **Documentation site** — MkDocs + Material for MkDocs, hosted on GitHub Pages at
  `https://mattyb95.github.io/Jabberjay`; includes Getting Started, Models, CLI,
  and API Reference pages (auto-generated from docstrings via mkdocstrings)
- **GitHub Release automation** (`release.yml`) — creates a tagged release with
  changelog notes automatically on every push to `main`
- **CodeQL security scanning** (`codeql.yml`) — static analysis on push/PR and
  on a weekly schedule

### Changed
- Updated GitHub Actions: `actions/checkout` v4→v6, `astral-sh/setup-uv` v5→v7,
  `actions/upload-artifact` v4→v7 (via Dependabot)
- Dependabot PRs now target the `develop` branch

---

## [0.0.5] — 2026-03-16

### Added
- **Wav2Vec2 model** — `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`
  (Wav2Vec2-XLSR-300M fine-tuned on ASVspoof2019, EER 4.01%)
- **HuBERT model** — `abhishtagatya/hubert-base-960h-itw-deepfake`
  (HuBERT-base fine-tuned on the In-The-Wild dataset, EER 1.43%)
- **WavLM model** — `DavidCombei/wavLM-base-Deepfake_V2`
  (WavLM-base fine-tuned on a mixed deepfake dataset)
- **Label normaliser** (`Utilities/label_normalizer.py`) — maps arbitrary
  external model labels (`"real"`, `"fake"`, `"LABEL_0"`, etc.) to the
  canonical `"Bonafide"` / `"Spoof"` labels used throughout the API
- `just publish-test` command to publish a dev build to TestPyPI locally
- `just version` command to print the current package version

### Changed
- **CI/CD pipeline consolidated** — three separate workflow files
  (`ruff.yml`, `python-package.yml`, `python-publish.yml`) replaced by a
  single `ci.yml` with a clear lint → test → publish job graph
- **Push to `develop`** now automatically publishes a pre-release
  (`{version}.dev{run_number}`) to TestPyPI after CI passes
- **Push to `main`** now automatically publishes the release version to PyPI
  after CI passes (previously required a manual GitHub release)
- Test matrix extended to Python 3.10–3.14
- Label normalisation now applied consistently across all transformer models
  (AST, VIT, Wav2Vec2, HuBERT, WavLM) via shared `normalize_pipeline_scores()`
- `_result_from_scores()` now sorts scores by confidence descending,
  guaranteeing the top prediction is always the highest-confidence label
- All package sub-directories now include `__init__.py` for reliable imports

### Fixed
- `RawNet2/run.py`: removed `os.chdir()` at module level — was mutating the
  working directory for the entire process
- `label_normalizer`: fixed unsafe substring matching for short digit strings
  (`"0"`, `"1"`) that could produce false-positive label mappings
- `VIT/utility.py`: call `img.load()` after `Image.open()` to force pixel
  data into memory before the buffer is released; `plt.close()` now runs
  in a `try/finally` block
- `jabberjay.load()`: raises `FileNotFoundError` with a clear message for
  missing files; wraps other librosa errors in a descriptive `ValueError`
- `jabberjay.detect()`: raises `ValueError` immediately for empty audio arrays
- `EnumAction`: invalid CLI values now produce a clear error listing valid
  choices instead of a raw `KeyError`
- `hugging_face.download_pretrained_model`: added missing `-> str` return type
- `Classical/run.py`: corrected return type from `tuple[object, float]` to
  `tuple[int, float]`

---

## [0.0.4] — 2024-08-15

### Added
- ASVspoof5 variants for all ViT visualisation types (ConstantQ,
  MelSpectrogram, MFCC) — nine new HuggingFace models in total
- Updated GitHub Actions versions

---

## [0.0.3] — 2024-01-30

### Added
- PyPI publish workflow (`python-publish.yml`) for automated package releases

### Changed
- Core dependencies added to `pyproject.toml`

---

## [0.0.2] — 2024-01-30

### Changed
- Dependencies pinned and added to package metadata

---

## [0.0.1] — 2023-09-06

### Added
- Initial project setup and packaging (`pyproject.toml`, `setup.py`)
- **Classical model** — feature-based KNN classifier for bonafide/spoof detection
- **RawNet2 model** — end-to-end anti-spoofing via
  [rawnet2-antispoofing](https://github.com/eurecom-asp/rawnet2-antispoofing)
  with weights from ASVspoof 2021
- **ViT models** — Vision Transformer image classifiers over three audio
  visualisations (ConstantQ, MelSpectrogram, MFCC) trained on ASVspoof2019
  and VoxCelebSpoof
- **AST model** — Audio Spectrogram Transformer classifier trained on
  ASVspoof2019 and VoxCelebSpoof
- HuggingFace Hub integration for automatic model weight retrieval
- Command-line interface (`jabberjay <audio>`)
- GitHub Actions CI workflow and ruff linting

[Unreleased]: https://github.com/MattyB95/Jabberjay/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/MattyB95/Jabberjay/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/MattyB95/Jabberjay/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/MattyB95/Jabberjay/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/MattyB95/Jabberjay/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/MattyB95/Jabberjay/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/MattyB95/Jabberjay/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/MattyB95/Jabberjay/compare/v0.0.15...v0.1.0
[0.0.15]: https://github.com/MattyB95/Jabberjay/compare/v0.0.14...v0.0.15
[0.0.14]: https://github.com/MattyB95/Jabberjay/compare/v0.0.13...v0.0.14
[0.0.13]: https://github.com/MattyB95/Jabberjay/compare/v0.0.12...v0.0.13
[0.0.12]: https://github.com/MattyB95/Jabberjay/compare/v0.0.11...v0.0.12
[0.0.11]: https://github.com/MattyB95/Jabberjay/compare/v0.0.10...v0.0.11
[0.0.10]: https://github.com/MattyB95/Jabberjay/compare/v0.0.9...v0.0.10
[0.0.9]: https://github.com/MattyB95/Jabberjay/compare/v0.0.8.post2...v0.0.9
[0.0.8.post2]: https://github.com/MattyB95/Jabberjay/compare/v0.0.8.post1...v0.0.8.post2
[0.0.8.post1]: https://github.com/MattyB95/Jabberjay/compare/v0.0.8...v0.0.8.post1
[0.0.8]: https://github.com/MattyB95/Jabberjay/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/MattyB95/Jabberjay/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/MattyB95/Jabberjay/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/MattyB95/Jabberjay/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/MattyB95/Jabberjay/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/MattyB95/Jabberjay/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/MattyB95/Jabberjay/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/MattyB95/Jabberjay/releases/tag/v0.0.1
