# Tasks 002 — Data Generation

Dependency order. Tests-first where stated (write the failing test, implement,
run `uv run pytest`, then green). Each task ≈ 20–30 min. 9 tasks; no split
needed. The forward model (`metric.py`) is imported as-is; `shadow.py` gained an
authorised `project=False` flag to return angles only (Spec 001 FR-9/FR-10).

- [x] **T1. `applyNoise` in `noise.py` + `tests/test_noise.py`.** FR-6, FR-7, FR-8, FR-13
  - Done when: `applyNoise(arrAngles, fSigma, rng)` takes the `(N, 2nR−2, 3)`
    angles array (cols `(θ, ψ, r_p)`) and returns `(N, 2nR−2, 5)` (cols
    `(x, y, θ', ψ', r_p)`), adding Gaussian noise to `θ`/`ψ` and computing
    `(x, y)` via the stereographic projection (the single projection); `σ=0`
    draws no noise and still projects the raw `(θ, ψ)`; `tests/test_noise.py` is
    green and checks: `σ<0` → `ValueError`; `r_p` (column 4) equals the input
    `r_p`; `(x,y)` == `−2·tan(θ'/2)(sin ψ', cos ψ')`; `ψ'` wrapped into `[0,2π)`;
    `θ'` stored un-clamped (a `θ` near `π/2` with large `σ` leaves `[0,π/2]` and
    stays exactly `θ+ε`); a fixed-seed statistical mean≈0 / std≈σ; same seed →
    identical output, different seed → different; shape `(N,2nR−2,5)`.

- [x] **T2. Seed topology + sampler helpers `_makeRngs`, `_admissibleMask`, `_nearSpin`, `_safetyNetSpin` + tests.** FR-3, FR-4
  - Done when: `_makeRngs(iSeed)` returns three independent rngs via
    `SeedSequence(iSeed).spawn(3)` (and two calls with the same seed give
    bit-identical child rng states); `_admissibleMask` flags constructed invalid
    rows (`m=1,Q=2,l=0` → `a_max²≤0`; large `|l|` → `Δ(r_O)≤0`) and passes a
    known-good set; `_nearSpin` produces the four atoms `{±a_max/1000,
    ±999·a_max/1000}`; `_safetyNetSpin` maps `0→+a_max/1000`, `+a_max→
    +999·a_max/1000`, `−a_max→−999·a_max/1000` — all covered by green tests in
    `tests/test_data_generation.py`.

- [x] **T3. `sampleParameters` mixture prior (reject-and-resample) + tests.** FR-1, FR-2, FR-5
  - Done when: `sampleParameters(iN, fPNear, rng)` returns `(arrParams (N,4),
    arrIsNear (N,))` using two surplus-chunk group samplers (log-uniform `m`,
    uniform `Q`, `l`, per-candidate `a_max`, uniform vs near spins, `_admissibleMask`
    reject-and-resample), with `nNear = max(1, round(pNear·N))`; `tests/
    test_data_generation.py` is green and checks: shape/column order `(m,Q,a,l)`;
    `m∈[0.5,5]`, `Q∈[−1,1]`, `l∈[−2,2]`; exact near count and near atoms (each
    with its own `a_max`); `validateParametersBatch(arrParams)` does not raise;
    a monkeypatched RNG forcing an inadmissible draw does not drain the near
    group (count stays `nNear`, all near samples stay near); same seed →
    bit-identical, different seed → different.

- [x] **T4. `_computeBoundaries` with FR-9 RuntimeError retry + tests.** FR-9
  - Done when: `_computeBoundaries` calls `shadowBoundaryBatch(arrCur, iNR,
    project=False)` once (returning `(N, 2nR−2, 3)`, no per-row loop in the main
    path), catches `RuntimeError`, extracts failing rows via
    `_parseFailedRows` (regex on `"row(s) [...]"`), resamples exactly those rows
    preserving their near/uniform class, and retries up to 10 times before
    raising with the remaining rows named; `tests/test_data_generation.py` is
    green and checks: monkeypatched `shadowBoundaryBatch` raising
    `RuntimeError("… row(s) [0, 2] …")` once → retry succeeds with only rows 0,2
    resampled (others unchanged) and near rows staying near; >10 consecutive
    failures → `RuntimeError` naming the rows.

- [x] **T5. `splitAssign` + tests.** FR-12
  - Done when: `splitAssign(iN, rng, splitFrac=(0.8, 0.1, 0.1))` raises
    `ValueError` for an invalid `splitFrac` (sum ≠ 1, any fraction negative, or
    a subset empty for the given `N`) and otherwise returns an `(N,)` array in
    `{0,1,2}` via `rng.permutation` with `nTrain=floor(splitFrac[0]·N)`,
    `nVal=floor(splitFrac[1]·N)`, `nTest=N−nTrain−nVal`; `tests/
    test_data_generation.py` is green and checks: disjoint subsets jointly
    covering `[0,N)`, exact sizes for the default `(0.8,0.1,0.1)` and a custom
    `(0.5,0.3,0.2)`, invalid fractions raise, and same seed → same labels.

- [x] **T6. `storeDataset` (SQLite + `.npy`) with overwrite refusal + tests.** FR-10, FR-11, NFR-5
  - Done when: `storeDataset` writes `shadows.npy` (single float64
    `(N,2nR−2,5)`, columns `(x,y,θ,ψ,r_p)`) and `dataset.db` (table `samples`
    with `id,m,Q,a,l,split,seed,N,sigma,N_r,pNear`, split mapped
    0→train/1→val/2→test, `id` = row index) into `sOutDir` (created if missing),
    and raises `FileExistsError` when either file exists and `bOverwrite=False`
    (with `True` it overwrites); `tests/test_data_generation.py` is green and
    checks: file existence, `.npy` dtype/shape, per-row metadata correctness,
    and the overwrite refusal/success.

- [x] **T7. `loadDataset` round-trip + tests.** FR-10, FR-11
  - Done when: `loadDataset(sDbPath, sNpyPath)` returns `(arrParams, arrBoundary,
    arrSplit, cfgDict)` reading `.npy` and querying SQLite `ORDER BY id`,
    verifying `len(rows) == arrBoundary.shape[0]` and `2·N_r−2 ==
    arrBoundary.shape[1]`; `tests/test_data_generation.py` is green and checks
    the round-trip on a small `tmp_path` dataset: params, split labels, and
    boundary all bit-identical to what was stored, `cfgDict` keys
    `{seed, N, sigma, N_r, pNear}` correct.

- [x] **T8. `generateDataset` driver + `_validateConfig` + tests.** FR-14, FR-6, FR-12, NFR-3
  - Done when: `generateDataset(iN, fSigma, iNR=128, fPNear=0.05, iSeed=0,
    sOutDir, bOverwrite=False, splitFrac=(0.8, 0.1, 0.1))` wires seed topology →
    `sampleParameters` → `_computeBoundaries` (`project=False`, returns
    `(N, 2nR−2, 3)` angles) → `applyNoise` (returns `(N, 2nR−2, 5)` projected
    boundary) → `splitAssign` (passing `splitFrac`) → `storeDataset` and
    returns `(sDbPath, sNpyPath)`; `_validateConfig` raises `ValueError` for
    `N_r<3`, `σ<0`, `pNear∉[0,1]`, and an invalid `splitFrac` (sum ≠ 1 or any
    fraction negative), and the overwrite check runs before any sampling;
    `tests/test_data_generation.py` is green and checks: the validation errors
    raise with no files written, and a full `generateDataset` run produces both
    artifacts with the expected shapes.

- [x] **T9. End-to-end reproducibility + noiseless mode + full verification.** FR-13, FR-15, NFR-1, NFR-2, NFR-4
  - Done when: `tests/test_data_generation.py` verifies that two
    `generateDataset` calls with the same seed yield byte-identical `shadows.npy`
    and row-identical `dataset.db`, that the `σ=0` stored boundary equals the
    forward model's own projected boundary (via `shadowBoundaryBatch(arrParams,
    project=False)` then the single projection in `applyNoise`), and that the
    whole pipeline uses one `shadowBoundaryBatch(…, project=False)` call per
    attempt with vectorized noise and a single projection in `applyNoise`; `uv run
    pytest` passes the full suite, `ruff check .` is clean (line-length 85,
    double quotes), no new dependency was added, and `MEMORY.md` is updated with
    the current state, key decisions (mixture prior, seed topology, storage
    layout, FR-9 retry), and any lessons.

- [x] **Phase 6 correction (QA blocker).** FR-9, FR-15
  - `_computeBoundaries` returns `(arrParamsFinal, arrAngles)` and
    `generateDataset` stores the final (possibly resampled) parameters, so a
    retried row's metadata always matches the parameters that produced its
    shadow; added the `sampleParameters` `N<1` `ValueError`, documented the
    FR-15 environment scope, and added a regression test forcing one retry.
    Full suite (171 tests) and `ruff check .` pass.
