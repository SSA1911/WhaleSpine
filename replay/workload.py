"""Load versioned replay inputs relative to this file, not the caller's cwd."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_workload(name):
    if name == 'smoke':
        return json.loads((HERE / 'workloads/repo-review-v1.json').read_text(encoding='utf-8'))
    if name != 'deep':
        raise ValueError(f'unknown workload: {name}')
    bench = HERE.parent / 'bench'
    base = (bench / 'replay_base_ctx.txt').read_text(encoding='utf-8')
    first = ('You are assisting an engineer in the repository shown above. Reply to the LATEST user message only.\n\n'
             + base + '\n\n(Turn 1) List every file shown above and, in one line each, what it is responsible for.')
    turns = [dict(turn='turn1', text=first, max_tokens=1, expected=None, seed=True)]
    for index in (2, 6):
        text = (bench / f'replay_turn_{index}.txt').read_text(encoding='utf-8')
        turns.append(dict(turn=f'turn{index}', text=text, max_tokens=2048, expected=None, seed=False))
    return turns
