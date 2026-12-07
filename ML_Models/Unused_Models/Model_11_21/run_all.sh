#!/usr/bin/env bash
# run_all.sh - angle classification and panel FFT for one folder of angle_to_head recordings exported with
# bagsync v13 against live tag 20 (tag_imu_to_flow_class, "tags measured against: live tag 20").
#
#   ./run_all.sh DATA_FOLDER [WINDOW ...]        e.g.  ./run_all.sh data_11_19_flow 1 4 16 32
#
#  1. fft_panels.py: spectra of the two panels by angle (fft_<data>_translation_* and _rotation_*)
#  2. motion-only copies of the data (frame-to-frame changes, rotation as rotation vectors, no seen flags):
#       <data>_diff          every whisker's own motion
#       <data>_cmdiff_panel  each whisker's motion relative to its own panel
#       <data>_cmonly_panel  only each panel's average motion (two made-up tags, 91 = right, 92 = left)
#  3. one model per copy and window length (+ an IMU-only control), evaluated on val and test:
#       results_<data>_<W>/<model>_eval.txt
#  4. plots of per-class recall vs window length (windows_<data>_*.png, confusion_<data>_*.png)
# Models already trained are skipped, so re-running only fills in what is missing.
set -euo pipefail
DATA="${1:?usage: ./run_all.sh DATA_FOLDER [WINDOW ...]}"; DATA="${DATA%/}"; shift
WINDOWS=("$@"); [ $# -eq 0 ] && WINDOWS=(1 4 16 32)
DROP_TAGS="0,7,9,16"
PANEL_GROUPS="1-9:10-18"      # right panel = tags 1-9, left panel = tags 10-18
EPOCHS="${EPOCHS:-80}"
NAME="$(basename "$DATA")"

[ -d "$DATA" ] || { echo "no folder $DATA"; exit 1; }
FIRST="$(find "$DATA" -name '*.csv' | head -1)"
[ -n "$FIRST" ] || { echo "no CSV files in $DATA"; exit 1; }
if ! head -1 "$FIRST" | grep -q 'derived/tf\[tag_20->'; then
    echo "WARNING: $FIRST has no derived/tf[tag_20->tag_N] columns - was it exported against live tag 20 (bagsync v13)?"
fi
echo "== $(find "$DATA" -name '*.csv' | wc -l) recordings in $DATA"

echo "== 1. FFT by panel"
python fft_panels.py "$DATA" --signal translation --exclude "$DROP_TAGS,20" > /dev/null
python fft_panels.py "$DATA" --signal rotation --exclude "$DROP_TAGS,20" > /dev/null
echo "   fft_${NAME}_translation_report.txt / _rotation_report.txt and their plots"

echo "== 2. motion-only copies"
make_copy () {   # suffix, mode, extra args
    local DST="${DATA}_$1" MODE="$2"; shift 2
    if [ -d "$DST" ]; then echo "   $DST exists, reusing it (delete it to rebuild)"; return; fi
    python transform_tags.py "$DATA" "$DST" --mode "$MODE" --no-seen --rotvec --exclude "$DROP_TAGS,20" "$@"
}
make_copy diff         diff
make_copy cmdiff_panel cmdiff --groups "$PANEL_GROUPS"
make_copy cmonly_panel cmonly --groups "$PANEL_GROUPS"

echo "== 3. training + evaluation"
train_eval () {   # name, window, data folder, extra args
    local NAME_="$1" SEG="$2" DIR="$3"; shift 3
    local OUT="results_${NAME}_${SEG}"
    mkdir -p "$OUT"
    if [ -s "$OUT/${NAME_}_eval.txt" ] && grep -q "=== test" "$OUT/${NAME_}_eval.txt"; then
        echo "   $NAME_ @ $SEG: done, skipping (delete $OUT/${NAME_}_eval.txt to redo)"; return
    fi
    echo "   $NAME_ @ $SEG frames"
    python train_lstm_flow.py --test angle --target angle_to_head --hidden 128 --layers 2 --dropout 0.2 \
        --in_dropout 0.1 --epochs "$EPOCHS" --patience 15 --seg_len "$SEG" \
        --data_dir "$DIR" "$@" --out "$OUT/$NAME_.pt" > "$OUT/${NAME_}_train.txt" 2>&1
    python evaluate.py --checkpoint "$OUT/$NAME_.pt" --split val test > "$OUT/${NAME_}_eval.txt" 2>&1
}
for W in "${WINDOWS[@]}"; do
    train_eval diff_whiskers "$W" "${DATA}_diff"         --inputs tags --drop_tags "$DROP_TAGS"
    train_eval cmdiff_panel  "$W" "${DATA}_cmdiff_panel" --inputs tags --drop_tags "$DROP_TAGS"
    train_eval cmonly_panel  "$W" "${DATA}_cmonly_panel" --inputs tags
    train_eval imu           "$W" "$DATA"                --inputs imu
done

echo "== 4. plots"
C=$(printf '%s\n' "${WINDOWS[@]}" | grep -qx 16 && echo 16 || echo "${WINDOWS[-1]}")
python plot_windows.py "$DATA" --windows "${WINDOWS[@]}" --confusion "$C"
python plot_windows.py "$DATA" --windows "${WINDOWS[@]}" --split val test --confusion "$C"
