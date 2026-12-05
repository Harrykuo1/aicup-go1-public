#!/usr/bin/env bash
# Player answers for the v2 player test set (README_player_identification_v2.md): the original 800
# questions are byte-identical to the earlier set, so their rows come unchanged from an earlier upload
# (ORIGINAL); the added 800 (pub2_ / priv2_: 1, 2, 3 or 5 query games, both colours, 600 candidates
# x 10 games) go through the C' fusion inside assign-player under relabeled ids (submit.v2), and
# submit.v2 combine joins both into one 1,600-row upload and validates it.
# Arguments (positional):
#   1 V2       the unzipped v2 folder (data/raw/test/20261108/player)
#   2 VERSION  the upload's version label (it names the output files)
#   3 MODE     assign-player's mode: auto (its switch decides), off, on
#   4 ORIGINAL the upload whose original-set rows are kept (default submissions/player/v0.5.1/player_v0.5.1.csv)
#   5 WEIGHTS  the nine members' weights as a JSON list (default [1,1,.5,.5,.5,.5,.5,.5,.5]; order pd,
#              pa, events, shapes, rhythm, tokseq, order-pairs, persona, response-pairs)
#   6 TOKSEQ   the tokseq member: one (default; the mean reader's final weights), ens16 (tokseq-ens
#              over the sixteen final-role checkpoints in ENS16), or list:<file> (tokseq-ens over a
#              list file of name=path lines, e.g. configs/tokseq_lists/v065_final.txt)
#   7 LR       the per-pool candidate classifier: none (default) or list:<file>:<weight> (tokseq-lr on
#              the listed checkpoints' game vectors, C 10, one BLAS thread; a tenth member at that weight)
#   8 LEVEL    the level member: none (default) or <checkpoint>:<weight> (level-lr on a fit-both level
#              checkpoint of the rank task, C 10, one BLAS thread; the next member at that weight)
#   9 KG       the KataGo Human SL member: none (default) or <weight> (kg-lr: rank_1k, ply < 160,
#              per pool logistic C 10, one BLAS thread; the next member at that weight)
#  10 HD       the handicap-habit member: none (default) or <weight> (hd: each record's HD from canon's
#              canon.json, since the files the members read have it taken out)
#  11 KG2      another KataGo member on the same features: none (default) or <C>:<weight>[:dev]
#              (kg-lr at that logistic C; :dev reads only the 768 dev values)
#  12 KHEAD    K-heads: none (default) or <checkpoint>:<weight>[:C<value>],... (one kg-head member each,
#              named head, head2, head3, ... in the cache, all read in the same KataGo pass; each head's
#              game vectors with a per pool logistic, C 10 unless :C<value> is given). The KataGo reading
#              is then kg_head's cache (ply < 250, the heads' vectors and kg_lr's 1,536 parts of
#              ply < 160 in one file), which the KG and KG2 members read too.
# With KG, KG2 or KHEAD the KataGo features are read first, twice, each in a process of its own; the two
# content digests must match, and the members read that file (no network inside make).
# Steps: relabel, canon (HD out), [kg features x2], submit.make --shape v2 --repeat, combine.
# Output: runs/<stamp>_player-v2/ (start.txt, logs/ with timeline.txt, kg/, submissions/, summary.txt).
# The commit is pinned at the start. Run from the repo root:
#   bash scripts/run_player_v2.sh data/raw/test/20261108/player <version>
set -uo pipefail
# WAIT_FOR (optional; tmux session names): wait for them to end before anything runs
for w in ${WAIT_FOR:-}; do
    while tmux has-session -t "=$w" 2> /dev/null; do sleep 60; done
done
export PATH="$HOME/.local/bin:$PATH" PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=${GPU:-0}
REPO=$(pwd)
export TMPDIR=$REPO/.worktrees/tmp
mkdir -p "$TMPDIR"
V2=${1:?the first argument names the unzipped v2 folder}
VERSION=${2:-v0.6.0}
MODE=${3:-auto}
ORIGINAL=${4:-submissions/player/v0.5.1/player_v0.5.1.csv}
WEIGHTS=${5:-[1, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]}
TOKSEQ=${6:-one}
LR=${7:-none}
LEVEL=${8:-none}
KG=${9:-none}
HDW=${10:-none}
KG2=${11:-none}
KHEAD=${12:-none}
commit=$(git rev-parse HEAD)
here=$REPO/.worktrees/playerv2-${commit:0:12}
if [ ! -d "$here" ]; then
    git worktree add --detach "$here" "$commit" > /dev/null
    ln -s "$REPO/data" "$here/data"
    ln -s "$REPO/runs" "$here/runs"
fi
stamp=$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)
R="$REPO/runs/${stamp}_player-v2"
mkdir -p "$R/logs"
cd "$here" || exit 1
{
    echo "commit $commit; v2 folder $V2; version $VERSION; mode $MODE; original rows $ORIGINAL; weights $WEIGHTS; tokseq $TOKSEQ; lr $LR; level $LEVEL; kg $KG; hd $HDW; kg2 $KG2; khead $KHEAD"
    echo "GPU at the start: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
} | tee "$R/start.txt"
ok=1
(cd "$REPO/$V2/.." && sha256sum -c --quiet SHA256SUMS) > "$R/logs/sha256.txt" 2>&1 \
    || { echo "FAIL the v2 files differ from SHA256SUMS"; ok=0; }
sha256sum "$REPO/$ORIGINAL" | tee -a "$R/start.txt"

step() {  # label, log name, command...
    local label=$1 name=$2 rc
    shift 2
    echo "$(date '+%H:%M:%S') start $label" >> "$R/logs/timeline.txt"
    "$@" > "$R/logs/$name.txt" 2>&1
    rc=$?
    echo "$(date '+%H:%M:%S') end($rc) $label" >> "$R/logs/timeline.txt"
    return "$rc"
}
[ "$ok" -eq 1 ] && { step relabel relabel uv run --locked python -m aicup_go.submit.v2 relabel \
    --test-dir "$REPO/$V2" --out "$R/relabeled" || { echo "FAIL relabel"; ok=0; }; }
[ "$ok" -eq 1 ] && { step "canon (HD out)" canon uv run --locked python -m aicup_go.submit.canon \
    --out "$R/canon/player" "$R"/relabeled/player_identification_*.csv \
    || { echo "FAIL canon"; ok=0; }; }

PA=runs/20260929-150607_player_pa-final-s0
TS=runs/20261007-061053_player_e0032c-mean-final-s0
NET2=runs/20261007-061740_rank_rb-net2-final-s0
# TOKSEQ=ens16: sixteen final-role checkpoints; the mean reader is TS itself, the other six runs
# are listed below
E94=runs/20261111-
ENS16="$TS/final_model.pth $TS/checkpoint_0.25.pth $TS/checkpoint_0.5.pth
${E94}223428_player_e0094-seqabs-final-s0/final_model.pth
${E94}223428_player_e0094-seqabs-final-s0/checkpoint_0.25.pth
${E94}230907_player_e0094-set-final-s0/final_model.pth
${E94}230907_player_e0094-set-final-s0/checkpoint_0.25.pth
${E94}232530_player_e0094-rel-final-s0/final_model.pth
${E94}232530_player_e0094-rel-final-s0/checkpoint_0.25.pth
${E94}224612_player_e0094-t2abs-final-s0/final_model.pth
${E94}224612_player_e0094-t2abs-final-s0/checkpoint_0.25.pth
${E94}224612_player_e0094-t2abs-final-s0/checkpoint_0.5.pth
${E94}225311_player_e0094-t2lr3e4s-final-s0/final_model.pth
${E94}225311_player_e0094-t2lr3e4s-final-s0/checkpoint_0.5.pth
${E94}230010_player_e0094-t2lr3e4l-final-s0/final_model.pth
${E94}230010_player_e0094-t2lr3e4l-final-s0/checkpoint_0.5.pth"
KGF=$R/kg/features.npz
if [ "$KHEAD" != none ]; then
    KGREAD=(uv run --locked python -m aicup_go.player.kg_head cache)
    IFS=, read -ra KHS <<< "$KHEAD"
    for i in "${!KHS[@]}"; do
        n=head
        [ "$i" -gt 0 ] && n=head$((i + 1))
        it=${KHS[$i]}
        case $it in *:C[0-9]*) it=${it%:C*} ;; esac  # an optional :C<value>
        KGREAD+=(--ckpt "$n=${it%:*}")
    done
else
    KGREAD=(uv run --locked python -m aicup_go.player.kg_lr cache)
fi
if [ "$ok" -eq 1 ] && { [ "$KG" != none ] || [ "$KG2" != none ] || [ "$KHEAD" != none ]; }; then
    for t in features again; do
        step "kg $t" "kg-$t" "${KGREAD[@]}" \
            --test-dir "$R/canon/player" --out "$R/kg/$t.npz" --processes 16 \
            || { echo "FAIL kg $t"; ok=0; break; }
    done
    if [ "$ok" -eq 1 ]; then
        if cmp -s "$R/kg/features.npz.digest" "$R/kg/again.npz.digest"; then
            rm -f "$R/kg/again.npz"
        else
            echo "FAIL the two KataGo feature reads differ"; ok=0
        fi
    fi
fi
PARAMS=$(python3 - "$PA" "$TS" "$NET2" "$MODE" "$WEIGHTS" "$TOKSEQ" "$ENS16" "$LR" "$LEVEL" \
    "$KG" "$HDW" "$R/canon/player/canon.json" "$KG2" "$KGF" "$KHEAD" <<'PY'
import json, sys
pa, ts, net, mode, weights, tokseq, ens16, lr, level, kg, hdw, canon, kg2, kgf, khead = \
    sys.argv[1:]
weights = json.loads(weights)
if len(weights) != 9 or not all(isinstance(w, (int, float)) and w >= 0 for w in weights):
    raise SystemExit(f"WEIGHTS: nine non-negative numbers, got {weights}")
if tokseq == "one":
    ts_member = {"method": "tokseq", "checkpoint": f"{ts}/final_model.pth",
                 "params": {"processes": 16}}
elif tokseq == "ens16":
    ens16 = ens16.split()
    if len(ens16) != 16:
        raise SystemExit(f"ens16: sixteen checkpoints, got {len(ens16)}")
    ts_member = {"method": "tokseq-ens", "params": {"checkpoints": ens16, "processes": 16}}
elif tokseq.startswith("list:"):  # a list file of name=path lines
    with open(tokseq[5:], encoding="utf-8") as f:
        ckpts = [ln.split("=", 1)[1].strip() for ln in f
                 if ln.strip() and not ln.lstrip().startswith("#")]
    if len(ckpts) < 2 or len(set(ckpts)) != len(ckpts):
        raise SystemExit(f"{tokseq}: two or more distinct checkpoints, got {len(ckpts)}")
    ts_member = {"method": "tokseq-ens", "params": {"checkpoints": ckpts, "processes": 16}}
else:
    raise SystemExit(f"TOKSEQ: one, ens16 or list:<file>, got {tokseq!r}")
members = [
    {"method": "pd", "params": {"order": 2, "rel_weight": 0.1, "abs_context": "opp"}},
    {"method": "pa", "checkpoint": f"{pa}/final_model.pth"},
    {"method": "events", "params": {"view": "f1"}},
    {"method": "shapes", "params": {"sizes": [3, 5, 7, 9, 11], "combine": "sum", "a": 1.0,
                                    "oov": "drop", "edge": False}},
    {"method": "rhythm", "params": {"families": ["I", "R", "T", "E"]}},
    ts_member,
    {"method": "order-pairs", "params": {"sizes": [3, 5, 7], "gaps": [1, 2, 3], "a": 1.0,
                                         "edge": False}},
    {"method": "persona", "checkpoint": f"{net}/final_model.pth",
     "params": {"processes": 16, "max_games": 20, "vector": False}},
    {"method": "response-pairs", "params": {"sizes": [3, 5], "a": 1.0}},
]
if lr != "none":  # the per-pool candidate classifier as a tenth member
    if not lr.startswith("list:") or lr.count(":") != 2:
        raise SystemExit(f"LR: none or list:<file>:<weight>, got {lr!r}")
    _, path, w = lr.split(":")
    with open(path, encoding="utf-8") as f:
        lr_ckpts = [ln.split("=", 1)[1].strip() for ln in f
                    if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lr_ckpts) < 1 or float(w) <= 0:
        raise SystemExit(f"{lr}: one or more checkpoints and a positive weight")
    members.append({"method": "tokseq-lr",
                    "params": {"checkpoints": lr_ckpts, "C": 10.0, "threads": 1, "processes": 16}})
    weights = weights + [float(w)]
if level != "none":  # the level classifier on a fit-both level checkpoint of the rank task
    ckpt, _, w = level.rpartition(":")
    if not ckpt or float(w) <= 0:
        raise SystemExit(f"LEVEL: none or <checkpoint>:<weight>, got {level!r}")
    members.append({"method": "level-lr", "checkpoint": ckpt,
                    "params": {"C": 10.0, "threads": 1, "processes": 16}})
    weights = weights + [float(w)]
if kg != "none":  # KataGo Human SL's frozen per-move reading, per pool logistic
    if float(kg) <= 0:
        raise SystemExit(f"KG: none or a positive weight, got {kg!r}")
    members.append({"method": "kg-lr", "params": {"threads": 1, "features": kgf}})
    weights = weights + [float(kg)]
if hdw != "none":  # the handicap habit; HD read back from canon's record
    if float(hdw) <= 0:
        raise SystemExit(f"HD: none or a positive weight, got {hdw!r}")
    members.append({"method": "hd", "params": {"canon": canon}})
    weights = weights + [float(hdw)]
if kg2 != "none":  # the same features at another logistic C (and parts)
    f = kg2.split(":")
    if len(f) not in (2, 3) or float(f[0]) <= 0 or float(f[1]) <= 0 \
            or (len(f) == 3 and f[2] != "dev"):
        raise SystemExit(f"KG2: none or <C>:<weight>[:dev], got {kg2!r}")
    p2 = {"threads": 1, "features": kgf, "C": float(f[0])}
    if len(f) == 3:
        p2["parts"] = ["dev_open", "dev_mid"]
    members.append({"method": "kg-lr", "params": p2})
    weights = weights + [float(f[1])]
if khead != "none":  # the K-heads' vectors from the same cache (one or more heads)
    for i, item in enumerate(khead.split(",")):
        head_c = None  # <checkpoint>:<weight>:C<value> sets the head's logistic C
        rest, _, last = item.rpartition(":")
        if last.startswith("C"):
            head_c, item = float(last[1:]), rest
        ck, _, w = item.rpartition(":")
        if not ck or float(w) <= 0 or (head_c is not None and head_c <= 0):
            raise SystemExit(f"KHEAD: none or <checkpoint>:<weight>[:C<c>][,...], got {khead!r}")
        p = {"features": kgf, "head": "head" if i == 0 else f"head{i + 1}", "checkpoint": ck,
             "threads": 1}
        if head_c is not None:  # without it the member keeps the default C 10
            p["C"] = head_c
        members.append({"method": "kg-head", "params": p})
        weights = weights + [float(w)]
fusion = {"method": "fusion-player", "params": {"members": members, "weights": weights}}
cprime = {"method": "snorm-player", "params": {"members": [fusion], "k": 10}}
print(json.dumps({"members": [cprime], "mode": mode}))
PY
)
ADDED=$R/submissions/player/$VERSION-added/player_$VERSION-added.csv
if [ "$ok" -eq 1 ]; then
    step "make $VERSION-added (C' in assign-player $MODE, --shape v2, --repeat)" make \
        /usr/bin/time -v -o "$R/time.txt" \
        uv run --locked python -m aicup_go.submit.make --task player --version "$VERSION-added" \
        --out-root "$R/submissions" --method assign-player --repeat --shape v2 \
        --test-dir "$R/canon/player" --params "$PARAMS" || { echo "FAIL make"; ok=0; }
fi
OUT=$R/submissions/player/$VERSION/player_$VERSION.csv
[ "$ok" -eq 1 ] && { step combine combine uv run --locked python -m aicup_go.submit.v2 combine \
    --test-dir "$REPO/$V2" --original "$REPO/$ORIGINAL" --added "$ADDED" --out "$OUT" \
    || { echo "FAIL combine"; ok=0; }; }
{
    echo "commit $commit; v2 folder $V2; version $VERSION; mode $MODE; weights $WEIGHTS; tokseq $TOKSEQ; lr $LR; level $LEVEL; kg $KG; hd $HDW; kg2 $KG2; khead $KHEAD"
    sed 's/^/  /' "$R/logs/timeline.txt"
    grep -h '^warning' "$R/logs/make.txt" 2> /dev/null | sort -u | head -5
    grep -h '^assignment' "$R/logs/make.txt" 2> /dev/null | sort -u
    tail -1 "$R/logs/combine.txt" 2> /dev/null
    find "$R/submissions" -name '*.csv' ! -name ledger.csv -exec sha256sum {} + 2> /dev/null
    grep -E 'Elapsed|Maximum resident' "$R/time.txt" 2> /dev/null
    if [ "$ok" -eq 1 ] && [ -f "$OUT" ]; then echo "every step ran"; else echo "FAILED"; fi
} | tee "$R/summary.txt"
echo "finished: player-v2 ($R)"
[ "$ok" -eq 1 ]
