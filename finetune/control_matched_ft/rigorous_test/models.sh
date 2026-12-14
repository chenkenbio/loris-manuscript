# csp060 rigorous_test -- the two novel arms as 5-member families (sourced, not run).
#
# family      member m1 (v1 run, read-only)          members m2..m5 (this folder)
#   novmrnaFT   ../results/novmrna/best.mrna.pt        results/novmrna/m<k>/best.mrna.pt
#   novlncFT    ../results/novlnc/best.lncrna.pt       results/novlnc/m<k>/best.lncrna.pt
# Checkpoint per arm = the csp001 rule: mRNA-FT keeps max mRNA val, lncRNA-FT max lncRNA val.
# Member k was initialised from published SpliceAI m<k> (spliceai-pangolin_FT/init/).
# Row / file label: spliceai.<family>.<m> (members) and spliceai.<family>.ens (5-member mean).
#
# m1 MPRA preds are not re-scored; V1_M1 names the v1 file each family links to
# (../mpra-eval/eval_<ds>/preds/<V1_M1>.tsv; novlnc best.lncrna == best.gmean, state_dict checked).
#
# Needs RDIR (this rigorous_test folder) set by the caller.

VDIR="$(cd "$RDIR/.." && pwd)"
MEMBERS=(m1 m2 m3 m4 m5)
FAMILIES=(novmrnaFT novlncFT)
declare -A BRANCH_OF=([novmrnaFT]=novmrna [novlncFT]=novlnc)
declare -A SEL_OF=([novmrnaFT]=mrna [novlncFT]=lncrna)
declare -A V1_M1=([novmrnaFT]=spliceai.novmrna.mrna.m1 [novlncFT]=spliceai.novlnc.gmean.m1)

# ckpt_of <family> <member> -> checkpoint path
ckpt_of() {
  local fam="$1" m="$2" br sel
  br="${BRANCH_OF[$fam]:?unknown family: $fam}"; sel="${SEL_OF[$fam]}"
  if [[ "$m" == m1 ]]; then echo "$VDIR/results/$br/best.$sel.pt"
  else echo "$RDIR/results/$br/$m/best.$sel.pt"; fi
}
