#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
B=${STRATA_BIN:-./target/x86_64-pc-windows-msvc/release/rustingstrata.exe}
M=${MODEL:-${STRATA_MODEL:?set MODEL or STRATA_MODEL to the base GGUF}}
D=${DRAFT:?set DRAFT to the DFlash2 GGUF}
P=${PROMPT_FILE:?set PROMPT_FILE to p1_code_rep.txt}
run(){ name=$1; shift; echo "=== $name START $(date +%H:%M:%S)"; "$@" > "$name.log" 2>&1; echo "=== $name EXIT=$? $(date +%H:%M:%S)"; }
run s7b_best       "$B" bench --gpu --backend cuda --model "$M" --draft-model "$D" --ctx 131072 --pp 98304 --tg 128 --reps 3 --kv q4 --chunk 4096 --spec-draft-n-max 8 --json-out s7b_best.json
run s7b_realprompt "$B" bench --gpu --backend cuda --model "$M" --draft-model "$D" --ctx 131072 --pp 98304 --tg 128 --reps 3 --kv q8 --chunk 4096 --prompt-file "$P" --json-out s7b_realprompt.json
echo ALL_S7B_DONE
