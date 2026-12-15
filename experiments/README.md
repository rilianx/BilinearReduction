# Experiments (revision 1)

`bilred.py` implements the greedy diagonal budgeting (Algorithm 1), the closed-form AF2
error (Corollary 1), the baselines (interval arithmetic, standard AF2/AA, AA with
product squares, optimal LP allocation restricted/unrestricted, spectral decomposition)
and the exact ranges computed with SCIP (`pyscipopt`).

    pip install numpy scipy pandas pyscipopt
    python run.py check --out results/check.csv --af2lib <path>/affine-arithmetic/solvers/af2.py
    python run.py old   --out results/old_generator.csv
    python run.py small --out results/small.csv
    python run.py large --out results/large.csv --instances 30

Each instance has its own seed; suites are resumable.

Note: the generator of the original notebook (`make_random_Q`) re-created its random
generator with the fixed seed 12345 at every call, so all instances of a configuration
shared the same matrix Q (only the domains varied). `make_instance` fixes this;
`make_random_Q_original` keeps the original behaviour for comparison (`old` suite).
