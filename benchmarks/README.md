# Budgeted CPU experiments

These are optional extensions of the [VIBMask paper](https://ijcai.org/proceedings/2026/0542.pdf).
Use the [reference examples](../examples/) to run the original training loop.
This directory contains the commands used to compare the optimized profiles.
Run them from the project root in a fresh Python 3.12 environment.

## Quick start

```bash
python -m pip install -r benchmarks/requirements.txt
python -m pip install -e .
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pytest
python benchmarks/fetch_scikit.py
python benchmarks/fetch_uci.py
python benchmarks/study.py --variant v10 --names colon --out results/example
```

The fetchers verify downloaded bytes. Prepared arrays are checked against
[inputs.json](inputs.json) before fitting. Data and checkpoints stay in the
ignored `results/` directory. Use a new destination for every training run.
Only load trusted checkpoints. Mfeat models retain masked training vectors as
radial centers and should be handled as sensitive when using private data.

```python
import numpy as np
from vibmask import NumericReader, PointwiseCPU, SparseTable

table = SparseTable.load("results/example/v10/cv/colon_501_0.pt")
with np.load("results/data/colon.npz") as raw:
    x = raw["X"]
with np.load("results/example/v10/cv/colon_501_0.npz") as result:
    test = x[result["test"]]

engine = PointwiseCPU(table)
p, masks = engine.predict_with_masks(test, chunk=128)
prob, mask = engine.predict_one(test[0])
reader = NumericReader(table, block=32)
prob, mask, acquired = reader.predict_one(test[0].__getitem__)
```

Reuse the frozen engine. The complete input path checks the full matrix.
The numerical reader instead requests blocks of original column indices
from a callback. It stops when unread columns cannot change the result.
Its acquisition cost can exceed the number selected. Text scoring requires
the present terms. Count distinct measurements separately from runtime.

## What changes across profiles

`fit_table(..., variant="v10")` is opt-in. The two supplied partitions must
both belong to the training set. Keep outer evaluation rows separate. Inputs
must be finite. Use nonnegative inputs for text and TOX, and consecutive
integer labels starting at zero. The table API retains its earlier V7 default.

- **Wide numerical tables.** All features remain eligible during training.
  Each coordinate has an offset and a monotone response to its own standardized
  magnitude. A global prior still initializes the gates. V8 uses feature-specific
  slopes and a pairwise boundary loss. V9 uses uniform initial slopes. V10
  estimates a blend from up to three inner folds. In each fold it refits
  preprocessing, rankings and readouts, then compares two initial local masks
  with a fixed order at identical cardinality. Their held-out log losses set a
  shrinkage weight and emphasize boundary comparisons on rows where the local
  warm starts underperform the fixed order. This is a training surrogate.
  The deployed model has one gate ensemble and one masked predictor.
- **Mfeat.** The training set size per class controls shrinkage of the kernel
  metric and the ridge penalty. Retain at most 22 Fourier coefficients. A
  smaller initialization reduces warm-up cost. The final exact kernel solve
  still has quadratic storage and potentially cubic time in training rows.
- **Text.** V10 uses both training partitions for the final classifier.
  RELATHE and PCMAC use a blend of margin and class evidence with
  count-sensitive gates. CNAE-9 softens negative class evidence at initialization.
  Caps remain 7 words and 67% of present terms for CNAE-9, or 7.5% of vocabulary
  and 49% of present terms for the binary tasks, with integer rounding.
- **Synthetic.** The optimized low-dimensional profile includes a training-only
  calibration stage. When a gate is certified to use a constant support, the
  callback path can reuse its first projection. The benchmark uses three gates
  and a cap of five, distinct from the original per-task settings.

## Reproduce the comparisons

```bash
python benchmarks/study.py
python benchmarks/study_score.py
python benchmarks/study.py --previous
python benchmarks/study_score.py --previous
python benchmarks/external.py --fit
python benchmarks/synthetic.py --seeds 4201 4202 4203 --passes 3
python benchmarks/synthetic.py --check
python benchmarks/speed.py --model v10 --fit v10 --output results/speed/v10.csv
```

The primary study fits V8, V9 and V10 on the same three repeats of five-fold
stratified CV (501–503), plus five stratified holdouts (501–505) using the
sample counts from Table A2. The optional previous study replays five earlier
holdouts (401–405). For parallel training give independent processes distinct
`--shard I --shards N` arguments. Finish all shards before scoring. Each scoring
pass verifies split indices, mask budgets and predictions and refits the
mask-only ridge probes. Run with assertions enabled. To audit existing records
use just the scoring commands, `external.py` without `--fit`, and the synthetic check.

The numerical control chooses among four fixed rankings by inner three-fold
validation and refits its readout. Text uses the same classifier and realized
word count with a fixed order restricted to present terms. Mask-only BACC
measures label decodability. A strong probe may reflect the identities of
informative features. A weak probe can also arise from nearly constant masks.
The `novel_bacc` columns exclude exact matches to either training partition
at scoring time, using [duplicates.json](duplicates.json). The data are still
repeated samples from the same public tables. Treat corrected paired intervals
as descriptive. The external study uses five folds of three additional
high-dimensional tasks with the unmodified Colon profile and 64 columns.

Time single-threaded inference in a separate run. The speed script uses
one example checkpoint per task and checks every held-out prediction against
the saved masks and classes. For each task, use 400 single-row requests, 25
batches of 128 and 100 numerical callbacks after warm-up. Small folds are cycled
to keep batch size constant. Training uses the median of three fits after one
warm-up. Times exclude startup and loading. To compare runtime revisions, use
the same checkpoints with each package and check the recorded engine version.
Changing only the training variant does not change the installed engine.

## Data and interpretation

Six original tasks and the three additional tasks are from the
[ASU scikit-feature collection](https://jundongl.github.io/scikit-feature/datasets.html).
Lung excludes the six observations of the fifth class. Public RELATHE and
PCMAC have 1,427 and 1,943 rows. Published counts were 1,355 and 1,845.
The UCI datasets are [Multiple Features](https://doi.org/10.24432/C5HC70)
(R. Duin, 1998, Fourier view only) and [CNAE-9](https://doi.org/10.24432/C51G7P)
(P. Ciarelli and E. Oliveira, 2009, class column removed). These have 76 and
856 predictor columns, respectively. The paper lists 77 and 857. The exact
original split IDs were unavailable. These procedures support matched
comparisons of the training profiles under specified resampling protocols.
