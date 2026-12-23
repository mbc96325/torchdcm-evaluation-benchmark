# TorchDCM Evaluation Benchmark

[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

This computational archive accompanies *TorchDCM: A Unified PyTorch-Native
Package for Discrete Choice Modeling*, the manuscript prepared for
*Transportation Research Part C: Emerging Technologies* (TRC).

The study compares eight estimation packages and examines how repeated trips
affect forecasts of changes in public transport and driving shares in London.
The results below use the table and appendix numbers in the TRC manuscript.

| TRC results | Data and estimates | Reproduction |
| --- | --- | --- |
| [Table 8](trc/tables/table8.csv) | 11 GPU comparisons against Torch-Choice and xlogit | `bash trc/run.sh gpu` |
| [Table 12](trc/tables/table12.csv) | London estimates and prediction on held-out households | `bash trc/run.sh london` |
| [Table 13](trc/tables/table13.csv) | Fare and travel time scenarios with 199 household bootstrap samples | `bash trc/run.sh london` |
| [Table 14](trc/tables/table14.csv) | Time per refit and three predictions on ten matched samples | `bash trc/run.sh table14` |
| [Appendix A](trc/appendix_a/) | Swissmetro-like estimation report | `bash trc/run.sh report` |

See the [full table map](#experiment-to-output-mapping) and
[TRC reproduction instructions](trc/README.md). To check the four CSV tables
without fitting models, install NumPy and run `(cd trc && python tables.py --check)`.

The original experiments use the [TorchDCM 0.1.2 snapshot](TORCHDCM_SNAPSHOT.md).
The TRC runner applies a [four-file patch](trc/torchdcm.patch) to a temporary
copy for the additional experiments. Both implementations are available here.
The [active TorchDCM repository](https://github.com/mbc96325/torchdcm)
hosts subsequent package development.

## Citation

For the manuscript and archive, use the following citation.

```bibtex
@misc{mo2026torchdcm,
  author = {Mo, Baichuan and You, Zhengzhong Ricky and Chen, Xiqun Michael and Li, Ruimin},
  title = {{TorchDCM: A Unified PyTorch-Native Package for Discrete Choice Modeling}},
  year = {2026},
  note = {Manuscript prepared for Transportation Research Part C: Emerging Technologies and computational archive},
  url = {https://github.com/mbc96325/torchdcm-evaluation-benchmark}
}
```

For an exact replication record, also report the Git commit used. The active
TorchDCM package and this archived evaluation repository serve different
purposes and should be linked separately.

## Contents

1. [Scope](#scope)
2. [Repository layout](#repository-layout)
3. [System requirements](#system-requirements)
4. [Quick start](#quick-start)
5. [Reproduction workflow](#reproduction-workflow)
6. [Experiment-to-output mapping](#experiment-to-output-mapping)
7. [Archived data](#archived-data)
8. [Generating and checking paper outputs](#generating-and-checking-paper-outputs)
9. [Timing and numerical protocol](#timing-and-numerical-protocol)
10. [Approximate wall-clock times](#approximate-wall-clock-times)
11. [Tests](#tests)
12. [Cross-machine reproducibility](#cross-machine-reproducibility)
13. [Troubleshooting](#troubleshooting)
14. [License](#license)
15. [Ongoing development](#ongoing-development)
16. [Support](#support)

## Scope

Tables 1 and 2 compare software capabilities and MNL interfaces. Table 3
describes the [18 public datasets](data/dataset_index.csv). Figures 1–8
illustrate the package architecture and model interfaces.

The core runners cover Tables 4–7 and 9–11 and Appendices B and C.
The [TRC extension](trc/README.md) covers Table 8, Tables 12–14 and Appendix A.
All experiments use the data in this repository or generate their synthetic
inputs. The manuscript includes Appendices A–C in the same PDF.

The [original archive](https://github.com/mbc96325/torchdcm-evaluation-benchmark/tree/cae82d926f67d15a3aa6bbb29e0aa433b96405a0)
remains available at its original commit. Historical output filenames have
been kept so existing scripts continue to work.

## Repository layout

```text
.
├── torchdcm/                 # TorchDCM 0.1.2 source snapshot
├── trc/                      # GPU comparisons, London scenarios and Appendix A
├── experiments/              # Python experiment drivers
│   ├── apollo/R/             # Apollo adapters
│   └── mlogit/R/             # mlogit and gmnl adapters
├── data/
│   ├── small/                # Included public benchmark datasets
│   ├── raw/                  # Archived LPMC and NHTS source files
│   ├── large/                # Optional processed-data instructions
│   └── dataset_index.csv     # Dataset-to-storage index
├── results/
│   ├── intermediate/         # Archived subordinate outputs and solver logs
│   └── *.json                # Core benchmark results
├── scripts/                  # Large-data preparation utilities
├── tests/                    # Artifact and numerical parity checks
├── run_exp.py                # Root experiment selector
├── requirements.txt          # Tested Python versions
├── requirements-torch-choice.txt # Torch-Choice support dependencies
├── pyproject.toml            # Standalone local installation
├── LICENSE                   # MIT License for original software
├── AUTHORS                   # Contribution authors
├── THIRD_PARTY_NOTICES.md    # External software and data attribution
└── BENCHMARK_SYSTEM.md       # Alignment and timing protocol
```

## System requirements

Python 3.10 or later is required. The committed results were produced with:

| Component | Version |
| --- | --- |
| TorchDCM source snapshot | 0.1.2 |
| PyTorch | 2.12.1+cu130 |
| NumPy | 2.4.6 |
| pandas | 2.3.3 |
| SciPy | 1.18.0 |
| Biogeme | 3.3.3 |
| Torch-Choice | 1.0.7 |
| xlogit | 0.2.7 |
| Apollo | 0.3.8 |
| mlogit | 2.0.0 |
| gmnl | 1.1.3.2 |
| jsonlite | 2.0.0 |

Python-only checks run on Linux, macOS, or Windows. The complete
cross-software replication also requires an R installation and the four R
packages listed above. CUDA experiments require a CUDA-capable NVIDIA GPU and
a compatible PyTorch build.

The core CPU experiments ran on an AMD Ryzen 9 9950X3D. Each estimator and
its child processes used one logical CPU. Device experiments used one logical
CPU or an NVIDIA GeForce RTX 5090 with 32 GB of memory. Table 14 allows up to
eight CPU cores. For CuPy, CUDA, R and report requirements, see the
[TRC setup](trc/README.md).

## Quick start

Clone the repository and install its local TorchDCM snapshot together with the
benchmark dependencies:

```bash
git clone https://github.com/mbc96325/torchdcm-evaluation-benchmark.git
cd torchdcm-evaluation-benchmark
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-torch-choice.txt
python -m pip install torch-choice==1.0.7 --no-deps
python -m pip install -e . --no-deps
```

On Windows, activate the environment with
`.venv\Scripts\activate`. The exact PyTorch command may differ by CPU/CUDA
platform. If so, install the appropriate PyTorch build first, then install the
remaining dependencies and this repository.

Torch-Choice 1.0.7 declares NumPy below version 2, while Biogeme 3.3.3 requires
NumPy 2.4.6 or later. The archived benchmark uses Torch-Choice 1.0.7 with the
NumPy 2.4.6 environment in `requirements.txt`, which passed all MNL and NL
final-likelihood checks. Installing Torch-Choice with `--no-deps` preserves
this tested cross-software environment.

Install the external R estimators when their comparison rows are needed:

```r
install.packages(c("apollo", "mlogit", "gmnl", "jsonlite"))
```

Confirm that the vendored source and archived artifacts are available:

```bash
python -c "import torchdcm; print(torchdcm.__version__, torchdcm.__file__)"
pytest tests/test_paper_artifacts.py
python run_exp.py --list
```

The printed package path should point into this repository.

## Reproduction workflow

For the core experiments, run the stable identifier from the repository root.

```bash
python run_exp.py synthetic-mnl
```

Use `python run_exp.py --list` to display the core identifiers and corresponding
archived outputs. Use `--dry-run` to inspect a resolved command without
starting estimation:

```bash
python run_exp.py real-mixl --dry-run
```

Arguments not consumed by `run_exp.py` are passed to the selected experiment
driver. Direct execution of the scripts in `experiments/` remains available
for custom profiles.

For the TRC experiments, run `bash trc/run.sh check` to audit the archived
results on CPU. Each runner in [trc/README.md](trc/README.md) works in a new
directory. The full Table 14 workload requires additional resources.

Runtime values depend on hardware and software versions. Final log likelihoods,
case dimensions, backend status, and consistency diagnostics are stored in
each JSON output.

## Experiment-to-output mapping

| Identifier | Paper experiment | Paper table or figure | Archived result |
| --- | --- | --- | --- |
| `synthetic-mnl` | Synthetic controlled MNL | Table 4 | [`synthetic_mnl_single_core.json`](results/synthetic_mnl_single_core.json) |
| `synthetic-nl` | Synthetic controlled NL | Table 5 | [`generated_choice_battery_table4_nl.json`](results/generated_choice_battery_table4_nl.json) |
| `synthetic-mixl` | Synthetic controlled MixL | Table 6 | [`generated_choice_battery_table4_mixl.json`](results/generated_choice_battery_table4_mixl.json) |
| `cpu-cuda` | TorchDCM CPU--CUDA scaling | Table 7 | [`torch_device_stress_battery.json`](results/torch_device_stress_battery.json) |
| `bash trc/run.sh gpu` | Matched GPU comparisons | Table 8 | [GPU runs](trc/results/) |
| `real-mnl` | Real-data MNL | Table 9 | [`solver_attempt_matrix_mnl_single_core.json`](results/solver_attempt_matrix_mnl_single_core.json) |
| `real-nl` | Real-data NL | Table 10 | [`nested_real_battery_single_core.json`](results/nested_real_battery_single_core.json) |
| `real-mixl` | Real-data MixL | Table 11 | [`mixed_real_battery_apollo.json`](results/mixed_real_battery_apollo.json) |
| `bash trc/run.sh london` | London prediction and policy scenarios | Tables 12–13 | [London fits](trc/results/) |
| `bash trc/run.sh table14` | Standard estimation and prediction calls | Table 14 | [Timings and failures](trc/table14/native/official/) |
| `bash trc/run.sh report` | Report export and rendering | Figures A.1–A.2 | [Report](trc/appendix_a/swissmetro_mnl/result.json) |
| `ordered-synthetic-logit` | Synthetic ordered logit | Table B.1 | [`ordered_logit_synthetic_threeway_single_core.json`](results/ordered_logit_synthetic_threeway_single_core.json) |
| `ordered-synthetic-probit` | Synthetic ordered probit | Table B.1 | [`ordered_probit_synthetic_threeway_single_core.json`](results/ordered_probit_synthetic_threeway_single_core.json) |
| `ordered-real-logit` | Real-data ordered logit | Tables B.2–B.7 | [`ordered_logit_real_threeway_single_core.json`](results/ordered_logit_real_threeway_single_core.json) |
| `ordered-real-probit` | Real-data ordered probit | Tables B.2–B.7 | [`ordered_probit_real_threeway_single_core.json`](results/ordered_probit_real_threeway_single_core.json) |
| `advanced` | Latent class, hybrid choice, and panel | Tables C.2–C.4 | [`advanced_full_estimation.json`](results/advanced_full_estimation.json) |

Table C.1 describes the [advanced-model protocol](BENCHMARK_SYSTEM.md). The `advanced` runner produces Tables C.2–C.4.

Run the ordered-model summarizer after reproducing those cases:

```bash
python experiments/summarize_ordered_results.py
```

## Archived data

All paper inputs are versioned in this repository. Sixteen datasets are under
`data/small`. The LPMC source CSV and original DAT file and the NHTS 2022
public-use CSV archive are under `data/raw`. Their dimensions, checksums, and
upstream sources are recorded in `data/dataset_index.csv` and the accompanying
metadata.

The benchmark runners read these archived inputs directly. The following
optional command creates long- and wide-format LPMC derivatives for inspection:

```bash
python scripts/process_lpmc_london.py
```

It does not contact the network. NHTS rows are read directly from the committed
`data/raw/nhts_2022/csv.zip`.

## Generating and checking paper outputs

Each `run_exp.py` command writes a new result with a `_reproduction` suffix and leaves
the archived paper result unchanged. Compare the new JSON with the file named
in the mapping table. Check the following quantities.

1. the same case dimensions and model specification.
2. successful completion or the same documented timeout status.
3. final log likelihood within the rule in
   [BENCHMARK_SYSTEM.md](BENCHMARK_SYSTEM.md).
4. similar runtime ordering, allowing for hardware and software differences.

The top-level JSON files in `results/` supply the core tables. The additional
TRC results are in `trc/`. `results/intermediate/` contains the subordinate package outputs and
logs used to assemble them. The manuscript repository applies the journal's
table formatting to these values and is not required to rerun estimation.
For the actual-data tables, Table 3 counts free parameters in the aligned MNL
specification. Tables 10 and 11 instead count model-specific utility or mean
coefficients and report NL dissimilarities or MixL random scales separately.

## Timing and numerical protocol

[Tables 8 and 14](trc/README.md) use distinct timing boundaries. Table 8
covers GPU estimation without covariance. Table 14 covers a refit and three
predictions through each package’s standard interfaces.

The core cross-estimator CPU runners enforce one logical CPU by controlling process
affinity and the OpenMP, BLAS, NumExpr, and PyTorch thread counts. Apollo uses
`nCores=1`. Torch-Choice uses the same float64 precision, single-thread PyTorch
policy, and untimed MNL forward/backward warm-up as TorchDCM. Reported runtime
covers full parameter estimation and covariance construction. It excludes data
loading or generation, aligned-design construction, process startup, and file
input/output. The advanced-model suite uses its separately recorded boundary:
TorchDCM case-specific compilation occurs before the timed fit. Stress workers
have a 300-second limit. A reported `Timeout` includes a worker that reaches
that limit or is externally terminated under the same constrained run. The
raw termination message and elapsed time remain in JSON.

Within a case, estimators receive aligned data, utility specifications,
parameter scales, and starting values. Simulated models use common draws when
the external interface accepts them. The complete rules for runtime scope,
failed runs, and final-log-likelihood consistency are in
[BENCHMARK_SYSTEM.md](BENCHMARK_SYSTEM.md).

## Approximate wall-clock times

The following planning values summarize the core experiments on the paper
hardware. They include sequential estimator work and recorded timeouts, rounded
to practical intervals. Environment setup and scheduler overhead can add time.

| Identifier | Approximate time |
| --- | ---: |
| `synthetic-mnl` | 60 minutes |
| `synthetic-nl` | 45 minutes |
| `synthetic-mixl` | 2 hours |
| `real-mnl` | 10 minutes |
| `real-nl` | 5 minutes |
| `real-mixl` | 25 minutes |
| `cpu-cuda` | 30 minutes |
| each synthetic ordered experiment | 3 minutes |
| each real-data ordered experiment | 7 minutes |
| `advanced` | 15 minutes |

A sequential rerun of the core experiments alone should therefore reserve roughly six hours on
comparable hardware. Users interested only in checking a reported table can run
the corresponding identifier or inspect the committed result without rerunning
the remaining experiments.

## Tests

Run the lightweight archive checks:

```bash
pytest tests/test_paper_artifacts.py
```

Run the Biogeme numerical parity test when Biogeme is installed:

```bash
pytest tests/test_biogeme_parity.py
```

The complete experiment suite is intentionally not a unit-test target because
the stress and simulation-based cases can require many hours.

## Cross-machine reproducibility

Assess numerical consistency for the core likelihood comparisons with the final-log-likelihood rule in
`BENCHMARK_SYSTEM.md`. Appendix B also checks parameters and probabilities. Runtime
comparisons should use the same thread policy and avoid concurrent heavy jobs.
CPU model, GPU model, BLAS implementation, package versions, and compiler
state can change wall-clock time.

## Troubleshooting

- **An R estimator is unavailable.** Install Apollo, `mlogit`, `gmnl`, and
  `jsonlite` with the command in [Quick start](#quick-start), then rerun the
  affected identifier.
- **CUDA is not detected.** Install a CUDA-enabled PyTorch build compatible
  with the local driver. Use the core CPU runners or the TRC archive checks on a CPU.
- **A runtime differs from the paper.** Check the table-specific thread settings and
  avoid concurrent heavy jobs. Compare final log likelihoods before interpreting
  timing differences.
- **A stress case reaches 300 seconds.** This is an expected benchmark outcome,
  not an archive failure. The JSON records `Timeout` explicitly.
- **A result file already exists.** Core reproduction commands use a
  `_reproduction` suffix so that the committed paper evidence is not
  overwritten.

## License

The TorchDCM source snapshot, original benchmark software, documentation, and
generated results are released under the [MIT License](LICENSE), with
copyright held by Baichuan Mo. Third-party datasets and external dependencies
remain subject to their upstream terms. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Ongoing development

This repository is a fixed paper-evaluation archive. New TorchDCM features,
examples, releases, and bug fixes are developed in the
[main TorchDCM repository](https://github.com/mbc96325/torchdcm). Benchmark
changes needed to reproduce the archived manuscript should be made here and
should preserve the source snapshot and authoritative results.

## Support

Use the issue trackers for the corresponding scope:

- [benchmark and reproduction issues](https://github.com/mbc96325/torchdcm-evaluation-benchmark/issues).
- [TorchDCM package issues](https://github.com/mbc96325/torchdcm/issues).
