Additional runs on how the training strings are drawn (Section 11 of the manuscript)
These scripts need the files already in the repository psm-dfa (fastlearn.py, fasttol.py, ens_pilot.py, tasks.py, standard_benchmarks.py).
p1_exact.py            exact sampler of the main experiments, 200 fresh tasks (results: p1_exact_results.csv)
length_study.py        length conditions on Tomita 3 to 7, 60 strings (results: length_results.csv)
protocol_study.py      four sampling protocols A to D (results: protocol_results.csv; analysis: analyze_protocol.py)
protocol_conf.py       coverage test on fresh seeds (results: conf_results.csv; analysis: analyze_conf.py; helper: coverage_lib.py, old_cov.json)
Run each script with python from the folder that holds the repository files.
