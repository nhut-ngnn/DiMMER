#!/usr/bin/env bash
# Hyper-parameter (step 1) + self-distillation (step 3) sweep for DiMMER on IEMOCAP 4-class.
# Every choice is made on the VALID WF1 (mean of 3 seeds); test session 5 is only reported.
#   A: lr x distillation loss (9 configs)     B: one change at a time on the best A (3 configs)
#   final: the best config, 5 seeds, on IEMOCAP 4-class and 6-class
#   bash scripts/run_sweep4.sh ; python scripts/summarize_runs.py runs/sweep4
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/sweep4
D4=feats/iemocap4_rft_aft.pkl
D6=feats/iemocap_rft_aft.pkl
mkdir -p "$OUT/logs"
run() {  # run <features> <tag> <seeds> [train.py args]: seeds in parallel
  local data=$1 tag=$2 seeds=$3; shift 3
  for s in $seeds; do
    ls "$OUT"/iemocap_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset iemocap --seed $s --tag $tag --out_dir "$OUT" \
      --no_last_ckpt "$@" > "$OUT/logs/${tag}_seed$s.log" 2>&1 &
  done
  wait
}
best_of() {  # best_of <tag prefix>: tag with the highest mean valid WF1
  python - "$OUT" "$1" <<'PY'
import glob, json, os, sys, collections
root, pre = sys.argv[1:]
g = collections.defaultdict(list)
for f in glob.glob(f"{root}/iemocap_{pre}*/summary.json"):
    tag = json.load(open(os.path.join(os.path.dirname(f), "config.json")))["args"]["tag"]
    g[tag].append(json.load(open(f))["select_wf1"])
print(max(g, key=lambda t: sum(g[t]) / len(g[t])))
PY
}
declare -A CFG
for lr in 3e-5 1e-4 3e-4; do
  CFG[A_lr${lr}_mutual]="--lr $lr"
  CFG[A_lr${lr}_ft2]="--lr $lr --kl_mode fused_teacher --tau 2 --tau_sq"
  CFG[A_lr${lr}_ft4]="--lr $lr --kl_mode fused_teacher --tau 4 --tau_sq"
done
for t in "${!CFG[@]}"; do run $D4 $t "0 1 2" ${CFG[$t]}; done
A=$(best_of A_); echo "BEST_A $A: ${CFG[$A]}"
CFG[B_d512]="${CFG[$A]} --d_model 512"
CFG[B_drop03]="${CFG[$A]} --dropout 0.3"
CFG[B_layers2]="${CFG[$A]} --n_layers 2"
for t in B_d512 B_drop03 B_layers2; do run $D4 $t "0 1 2" ${CFG[$t]}; done
# best of A's winner and the B variants
BEST=$(python - "$OUT" "$A" <<'PY'
import glob, json, os, sys, collections
root, a = sys.argv[1:]
g = collections.defaultdict(list)
for f in glob.glob(f"{root}/iemocap_*/summary.json"):
    tag = json.load(open(os.path.join(os.path.dirname(f), "config.json")))["args"]["tag"]
    if tag == a or tag.startswith("B_"):
        g[tag].append(json.load(open(f))["select_wf1"])
print(max(g, key=lambda t: sum(g[t]) / len(g[t])))
PY
)
echo "BEST $BEST: ${CFG[$BEST]}"
run $D4 final4 "0 1 2 3 4" ${CFG[$BEST]}
run $D6 final6 "0 1 2 3 4" ${CFG[$BEST]}
python scripts/summarize_runs.py "$OUT"
echo SWEEP_DONE
