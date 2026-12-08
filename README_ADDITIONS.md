# Additions for the merged study
*When Does a Label-Free Structural Merge Score Help? An Empirical Study of Passive DFA Learning*

These files are **added to** the existing repository (same flat folder as `pta.py`, `tasks.py`, `exp_core.py` and the other first-paper files). Nothing in the first-paper code is changed. Python 3.10+; the learners use only the standard library. `run_ref.py` needs `pip install aalpy`; the statistics scripts need `scipy`, `numpy`, `pandas`.

## How to run
Every `run_*.py` script accepts `test` (a one-minute check that writes `*_test.csv`). Without `test` it runs the full study and writes `*_results.csv`; if it stops, run the same command again and it resumes from `*_partial.csv`. Full runs take from minutes to a few hours.

## New code
| File | What it is |
|---|---|
| `fastlearn.py`, `fasttol.py` | fast learners (RPNI, EDSM, PSM blue-fringe, strict and with tolerance rho); `equiv.py` checks them against the slow reference learners |
| `fastbs.py` | BLUE\* and RPNI\*-style learners (own reconstructions) |
| `fasthyb.py` | evidence-gated hybrid |
| `absgen.py`, `scale_probe.py` | Abbadingo-style random target DFAs and labelled strings |
| `ctlvar.py` | EDSM tie-break variants B and C used as controls for the selector |
| `make_bgl_sample.py` | builds the BGL sample from the Loghub `BGL.log` file |

## Studies, scripts and results (`results/`)
| Manuscript section | Script | Output file |
|---|---|---|
| 4.6 Check against AALpy | `run_ref.py` | `ref_results.csv`, `ref_results_agree.csv` |
| 5.2, 6 Clean and noisy labels (main study, 300 tasks x 4 noise levels) | `run_noise_study.py` | `noise_study_results.csv` |
| 6.5 BLUE\* and RPNI\*-style learners | `run_bs_study.py` | `bs_results.csv` |
| 6.6 Larger samples (300 strings) | `run_large.py` | `large_results.csv` |
| 5.3, 8 Scale study and structured languages | `run_scale_study.py`, `run_struct.py` | `scale_results.csv`, `struct_results.csv` |
| 9.1 Abbadingo-style random DFAs | `run_abb.py` | `abb_results.csv` |
| 9.2 Crossover with sample size | `run_cross.py` | `cross_results.csv` |
| 9.3 HDFS with injected noise | `real_data/run_real.py` | `hdfs_noise_results.csv` |
| 9.4 BGL with injected noise | `real_data/run_bgl.py` | `bgl_noise_results.csv` |
| 9.5 Hold-out selector | `run_sel.py` | `sel_results.csv` |
| 9.5 Selector control (Table 14) | `run_ctl.py` | `ctl_results.csv` |
| Supplement S1 | `run_struct.py` | `struct_results.csv` |
| Supplement S2 Learned ranker | `learned_ranker/` (`collect.py`, `evaluate.py`, ...) | `learned_ranker/eval_partial.csv` |
| Supplement S3 Evidence-gated hybrid | `run_hyb.py` | `hyb_results.csv` |
| Pilots that led to the main study | `run_noise.py`, `run_noise2.py`, `run_noise3.py`, `run_stage1.py`, `run_stage3.py`, `run_rep.py` | `pilot_noise*_results.csv`, `stage1_results.csv`, `stage3_results.csv`, `rep_results.csv` |

## Notes
* `real_data/` has its own copies of `fastlearn.py` and `fasttol.py` (the version used for the HDFS and BGL runs) so that it can be run from inside that folder. `hdfs_sample.txt` and `bgl_sample.txt` are the samples drawn from the Loghub HDFS and BGL logs; the original logs are not redistributed.
* `learned_ranker/` also holds its own `fastlearn.py` for the same reason. Run its scripts from inside that folder.
* All tasks use fixed seeds (see each script header), so the runs can be repeated row by row.
