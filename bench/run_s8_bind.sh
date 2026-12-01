#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
B=${STRATA_BIN:-./target/x86_64-pc-windows-msvc/release/rustingstrata.exe}
M=${MODEL:-${STRATA_MODEL:?set MODEL or STRATA_MODEL to the base GGUF}}
D=${DRAFT:?set DRAFT to the DFlash2 GGUF}
echo "=== bind START $(date +%H:%M:%S) exe=$(sha256sum "$B" | cut -c1-16)"
"$B" bench --gpu --backend cuda --model "$M" --draft-model "$D" --ctx 131072 --pp 98304 --tg 128 --reps 5 --kv q8 --chunk 4096 --json-out s8_bind_dflash_131k.json > s8_bind.log 2>&1
echo "=== bind EXIT=$? $(date +%H:%M:%S)"
python -c "import json; d=json.load(open('s8_bind_dflash_131k.json')); r=d['results'][0]; print('BIND:', r['decode_tok_s']['mean'], f\"({r['decode_tok_s']['min']}-{r['decode_tok_s']['max']})\", '| drafts', d.get('drafts'))"
echo BIND_DONE
