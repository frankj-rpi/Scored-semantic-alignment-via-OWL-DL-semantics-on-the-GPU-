#!/bin/bash
identifier="${1:-owl2dlbench}"
case "$OSTYPE" in
  linux-gnu*) cmd="./.venv/bin/python" ;;
  darwin*)    cmd="./.venv/bin/python" ;;
  msys*|cygwin*|win32*) cmd="./.venv/Scripts/python.exe" ;;
  bsd*|freebsd*) cmd="./.venv/bin/python" ;;
  *) cmd="./.venv/bin/python" ;;
esac
set -x
${cmd} -m src.paper_benchmark \
  --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl \
  --datasets data/owl2bench/OWL2DL-1.owl data/owl2bench/OWL2DL-2.owl data/owl2bench/OWL2DL-5.owl data/owl2bench/OWL2DL-10.owl data/owl2bench/OWL2DL-20.owl data/owl2bench/OWL2DL-50.owl data/owl2bench/OWL2DL-100.owl data/owl2bench/OWL2DL-200.owl \
  --data-loader fastkg \
  -k 5 \
  --reasoners elk \
  --oracles konclude \
  --profiles gpu-dl \
  --devices cpu cuda \
  --engine-modes stratified \
  --csv-path ./.results/${identifier}.csv \
  --konclude-confirmation-limit 50 \
  --timeout-seconds 180 | tee -a ./.results/${identifier}-stdout.txt

set +x
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-1.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-2.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-5.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-10.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-20.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-50.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-100.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt
# ./.venv/Scripts/python.exe -m src.oracle_compare --schema data/owl2bench/UNIV-BENCH-OWL2DL.owl --data data/owl2bench/OWL2DL-200.owl --data-loader fastkg --profile gpu-dl --engine-mode stratified --target-class all-defined-classes --device cpu --oracles konclude --max-diff-items 10 --show-timing-breakdown | tee -a ./.results/coverage-log-8pm.txt