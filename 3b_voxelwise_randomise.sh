#!/bin/bash
# STEP 3b: voxelwise group comparisons of binary lesion and disconnectome maps with FSL randomise (TFCE, FWE-corrected).
#   ./3b_voxelwise_randomise.sh main                      all patients
#   ./3b_voxelwise_randomise.sh sensitivity <patient ID>  without one patient (the pediatric patient in the paper)
# Paths are set in config.py. Needs FSL. Finished tests are skipped, so an interrupted run can be restarted.
# Corrected p = 1 - value in *_tfce_corrp_tstat*.nii.gz
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-}
case "$MODE" in
  main)        EXCLUDE="";                          DIR=$(python3 -c 'import config; print(config.RANDOMISE_DIR)') ;;
  sensitivity) EXCLUDE=${2:?give the patient ID to exclude}; DIR=$(python3 -c 'import config; print(config.RANDOMISE_SENS_DIR)') ;;
  *)           echo "usage: $0 main | sensitivity <patient ID>"; exit 1 ;;
esac

# ───────────── inputs ─────────────
python3 3a_voxelwise_designs.py "$DIR" $EXCLUDE
cd "$DIR"
mkdir -p bin results/masks

merge() {   # merge <modality> <fslmaths options>: binarise every map and stack them in patient order
  local mod=$1; shift
  local files=() f b
  while read -r f; do
    b=bin/$(basename "$f" .nii.gz)_bin.nii.gz
    fslmaths "$f" "$@" -bin "$b"
    files+=("$b")
  done < "${mod}_order.txt"
  fslmerge -t "all_${mod}_bin.nii.gz" "${files[@]}"
}
merge disc -thr 0.5      # disconnected = probability >= 0.5
merge lesion             # lesion = any value > 0

for mod in disc lesion; do
  for name in aud_vs_rest olf_vs_rest aud_vs_olf aud_vs_other olf_vs_other; do
    input=results/${mod}_${name}_input.nii.gz
    idx=$(cat "designs/${name}.idx")
    if [ "$idx" = "all" ]; then
      fslmaths "all_${mod}_bin.nii.gz" "$input"
    else
      fslselectvols -i "all_${mod}_bin.nii.gz" -o "$input" --vols="$idx"
    fi
    # only voxels affected in at least 5 of the analysed patients
    fslmaths "$input" -Tmean -mul "$(fslnvols "$input")" -thr 4.99 -bin "results/${mod}_${name}_mask.nii.gz"
  done
done

# ───────────── tests ─────────────
run() {     # run <modality> <test> <vol|novol> <contrast> <output name> <permutations> [extra randomise options]
  local mod=$1 name=$2 v=$3 con=$4 out=$5 n=$6; shift 6
  local last; last=$(wc -l < "designs/${con}.txt")      # number of contrasts; the last map exists only if the test finished
  if [ -f "results/${out}_tfce_corrp_tstat${last}.nii.gz" ]; then echo "SKIP $out (result exists)"; return; fi
  echo "START $out ($n permutations) $(date)"
  randomise -i "results/${mod}_${name}_input.nii.gz" -o "results/${out}" \
            -d "designs/${name}_${v}.mat" -t "designs/${con}.con" \
            -m "results/${mod}_${name}_mask.nii.gz" -n "$n" -T "$@" > "results/${out}.log" 2>&1
}

if [ "$MODE" = main ]; then
  for mod in disc lesion; do
    # both directions, 5000 permutations
    for name in aud_vs_rest olf_vs_rest olf_vs_other; do
      for v in vol novol; do run $mod $name $v con_$v ${mod}_${name}_${v} 5000 -R --uncorrp; done
    done
    for name in aud_vs_olf aud_vs_other; do run $mod $name vol con_vol ${mod}_${name}_vol 5000 -R --uncorrp; done
    # pairwise auditory tests without the volume covariate: low-variance voxels, so 5 mm variance smoothing (-v 5);
    # one direction, 1000 permutations
    run $mod aud_vs_olf   novol con_olf_gt_aud   ${mod}_olf_gt_aud_novol_1k   1000 -v 5
    run $mod aud_vs_other novol con_aud_gt_other ${mod}_aud_gt_other_novol_1k 1000 -v 5
  done
  # significant voxels (corrected p < .05) of the olfactory > all other patients contrasts
  for m in disc_olf_vs_rest_novol lesion_olf_vs_rest_novol lesion_olf_vs_rest_vol; do
    fslmaths "results/${m}_tfce_corrp_tstat1" -thr 0.95 -bin "results/masks/sig_${m}"
  done
else
  # olfactory contrasts only, 1000 permutations
  for mod in disc lesion; do
    for name in olf_vs_rest olf_vs_other; do
      for v in vol novol; do run $mod $name $v con_$v ${mod}_${name}_${v} 1000 -R --uncorrp; done
    done
    run $mod aud_vs_olf vol con_vol ${mod}_aud_vs_olf_vol 1000 -R --uncorrp
  done
  for v in vol novol; do run disc aud_vs_olf $v con_$v disc_aud_vs_olf_${v}_v5 1000 -R --uncorrp -v 5; done
fi
echo "Done: $DIR/results"
