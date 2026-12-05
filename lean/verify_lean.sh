#!/usr/bin/env bash
# Usage: ./verify_lean.sh [--clean]. The clean run rebuilds from scratch and
# removes the local Lake directory on exit. Requires Lean 4.36.0 and Python 3.9.6+.
set -euo pipefail
cd -P -- "$(dirname -- "$0")"
case "$#:$*" in
  0:) ;;
  1:--clean)
    trap 'rm -rf -- .lake' EXIT
    rm -rf -- .lake
    ;;
  *) echo "Usage: $0 [--clean]" >&2; exit 2 ;;
esac

"${PYTHON:-python3}" -u - <<'PY'
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

MODULE = "TrojanFirewallProofs"
NAMESPACE = "TrojanFirewall"

# Independent of the current build output. The release has one namespace.
GROUPS = [
    ("", """
        add_zero add_right_neg mul_one right_distrib add_left_cancel zero_mul mul_zero
        neg_eq_of_add_eq_zero neg_zero neg_neg neg_add mul_neg neg_mul sub_self
        sub_zero zero_sub sub_add_cancel add_sub_cancel mul_sub sub_mul
        add_add_add_comm finSum_congr finSum_add finSum_neg finSum_sub finSum_mul_left
        finSum_mul_right castSucc_ne_last finSum_nonneg dot_comm dot_add_left
        dot_add_right normSq_nonneg frobSq_nonneg
    """),
    ("propext", """
        finSum_zero finSum_comm dot_zero_right dot_matVec_adj frobSq_matT
        frobSq_eq_sum_col_normSq frobSq_zero int_sq_nonneg
    """),
    ("propext Quot.sound", """
        finSum_ite_eq finSum_ite_eq' matVec_id matVec_zero matVec_matZero_vec
        matVec_matMul matMul_assoc matMul_id_left matMul_id_right matT_id
        proj_compl_mul_zero compl_proj_mul_zero compl_is_ortho_proj proj_compl_dot_zero
        vec_decomp_proj ortho_pythagoras benign_subspace_preservation
        benign_vector_fixed lora_excision_factor_equiv lora_benign_exact_preservation
        lora_trojan_output_annihilation lora_trojan_input_annihilation
        frob_left_energy_decomposition frob_right_energy_decomposition
        dormant_detector_clean_zero dormant_detector_adaptive_stealth_exact
        frob_excision_monotone trigger_attenuation_bound trigger_attenuation_int_ratio
    """),
    ("Quot.sound", """
        matVec_add matVec_sub matVec_vecAdd matMul_add_left matMul_add_right
        matMul_sub_left matMul_sub_right matSub_self matSub_zero matAdd_zero_left
        matAdd_zero_right matT_sub matT_matMul
    """),
]
EXPECTED = {name: frozenset(axioms.split())
            for axioms, names in GROUPS for name in names.split()}

# Preserve apostrophes within identifiers, including finSum_ite_eq'.
# Skip strings, character literals, line comments and nested block comments.
TOKEN = re.compile(r"""/-|--[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])'|[\w']+|\S""", re.S)
DELIMITER = re.compile(r"/-|-/")


def check_source(source):
    pos = 0
    previous = ""
    declarations = []
    while match := TOKEN.search(source, pos):
        word = match.group()
        pos = match.end()
        if word == "/-":
            depth = 1
            while depth:
                mark = DELIMITER.search(source, pos)
                if mark is None:
                    sys.exit("Unterminated Lean block comment")
                depth += 1 if mark.group() == "/-" else -1
                pos = mark.end()
            continue
        if word.startswith(("--", '"', "'")):
            continue
        if word in {"sorry", "admit", "axiom"}:
            line = 1 + source.count("\n", 0, match.start())
            sys.exit("{}:{}: forbidden token {}".format(MODULE + ".lean", line, word))
        if previous in {"theorem", "lemma"}:
            declarations.append(word)
        previous = word

    actual, expected = Counter(declarations), Counter(EXPECTED.keys())
    if len(EXPECTED) != 84 or actual != expected:
        sys.exit("Theorem inventory mismatch. Missing {}, unexpected {}.".format(
            list((expected - actual).elements()), list((actual - expected).elements())))


def check_axioms(output):
    result = re.compile(r"'TrojanFirewall\.([\w']+)' (?:does not depend on any axioms|"
                        r"depends on axioms: \[([^\]]+)\])")
    seen = set()
    for line in output.splitlines():
        match = result.fullmatch(line)
        if not match:
            sys.exit("Unexpected Lean output: " + line)
        name, dependencies = match.groups()
        actual = frozenset(a.strip() for a in dependencies.split(",")) if dependencies else frozenset()
        if name in seen or name not in EXPECTED or actual != EXPECTED[name]:
            sys.exit("Unexpected axiom result: " + line)
        seen.add(name)
    if seen != EXPECTED.keys():
        sys.exit("Missing axiom results: " + ", ".join(sorted(EXPECTED.keys() - seen)))


def main():
    check_source(Path(MODULE + ".lean").read_text(encoding="utf-8"))
    print("Source scan passed for 84 named theorems.")
    version = subprocess.check_output(["lean", "--version"], text=True).strip()
    if not re.search(r"\bversion 4\.36\.0[,)]", version):
        sys.exit("Expected Lean 4.36.0, found " + version)
    print(version)
    subprocess.run(["lake", "build"], check=True)
    subprocess.run(["lake", "env", "leanchecker", "-v", MODULE], check=True)

    # Query the built module, including the 69 theorems omitted by its source printout.
    queries = ["import " + MODULE] + [
        "#print axioms " + NAMESPACE + "." + name for name in EXPECTED]
    run = subprocess.run(["lake", "env", "lean", "--stdin"], input="\n".join(queries) + "\n",
                         stdout=subprocess.PIPE, text=True)
    if run.returncode:
        sys.exit(run.stdout or "Lean axiom query failed")
    check_axioms(run.stdout)
    print(run.stdout, end="")
    print("All 84 exact axiom sets matched. Kernel verification passed.")


if __name__ == "__main__":
    main()
PY
