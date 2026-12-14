#!/usr/bin/env bash
# Rerun everything behind the report's tables and figures (about 45 minutes on one GPU; needs refs/, see README).
#   bash scripts/reproduce_report.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}; OUT=results/adaptive
BASE="lmin=3,lmax=6,tol_up=0,tol_dn=-1,tol_merge=3e-3,tol_fit=3e-3,face_mode=interp,pad=fine,init_fit=switch,sw_iters=2,merge_pred=3,cooldown_double=1"
UNI="tol_up=0,tol_dn=-1,tol_merge=0,face_mode=interp,pad=fine,init_fit=switch,sw_iters=2"
CASES=devA,devB,devC,devD
export ATREE_REFS=${LPT_REFS:-$PWD/refs}
RUN="$PY adaptive/solver/run_adaptive.py --model weights/model_k8.pkl --out $OUT --cases $CASES"

# 1. adaptive tree, decoder leaves only: looser to tighter tolerance (Tables 2 and 3). "timing" repeats two settings with the GPU otherwise idle.
$RUN --tag adaptive --repeats 2 --configs "$BASE,tol_split=0.1,dsplit_max=4;$BASE,tol_split=0.05,dsplit_max=4;$BASE,tol_split=0.05,dsplit_max=5;$BASE,tol_split=0.02,dsplit_max=5;$BASE,tol_split=0.01,dsplit_max=6"
$RUN --tag timing --repeats 3 --configs "$BASE,tol_split=0.05,dsplit_max=4;$BASE,tol_split=0.02,dsplit_max=5"
# 2. uniform trees of decoder leaves (the remark on coarse uniform trees in the limitations)
$RUN --tag uniform --repeats 2 --configs "$UNI,lmin=3,lmax=3,dsplit_max=3;$UNI,lmin=4,lmax=4,dsplit_max=4;$UNI,lmin=5,lmax=5,dsplit_max=5"
# 3. solution and tree for the figures
$PY -m adaptive.decoder_only --cases devC,devD --tol 0.02 --lmax 5 --repeats 1 --fields 1 --out $OUT --tag fields
# 4. checks of the decoder-leaf solver: derivatives, RK4 order, integral, cost per step
for w in derivatives time_order integral; do $PY -m lpt.checks $w; done
$PY -m lpt.checks throughput --levels 3,4,5,6 --single 1 --tag _gpu_single
JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 taskset -c 0 $PY -m lpt.checks throughput --levels 3,4 --single 1 --tag _cpu1_single
# 5. figures and the report source (report/main.tex) from the saved numbers
$PY report/make_figures.py && $PY report/assemble.py
