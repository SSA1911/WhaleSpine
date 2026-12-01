"""Read WhaleSpine's archived DFlash2 warm-turn experiment; no server required."""
import argparse
import json
from pathlib import Path
import sys

PHASES = {'nd1': 'nodraft', 'nd2': 'nodraft', 'df1': 'dflash2', 'df2': 'dflash2'}
TURNS = ('turn1', 'turn2', 'turn6')


def check_measurements(row, turn):
    if 'error' in row:
        raise ValueError(f"request failed: {row['error']}")
    seconds = row['elapsed_s']
    if type(seconds) not in (float, int) or not 0 < seconds < float('inf'):
        raise ValueError('expected finite positive elapsed_s')
    for key in ('completion_tokens', 'content_chars'):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError(f'expected nonnegative integer {key}')
    if turn == 'turn1':
        if (row['completion_tokens'], row['finish']) != (1, 'length'):
            raise ValueError('expected one-token prefix seed')
        return
    check_answer(row)


def check_answer(row):
    if row['finish'] != 'stop':
        raise ValueError(f"incomplete answer: finish={row['finish']}")
    if not row['content_chars'] or not row['completion_tokens']:
        raise ValueError('no answer text or tokens')


def add_cell(cells, row):
    if not isinstance(row, dict):
        raise ValueError('expected JSON object')
    phase, turn = row['phase'], row['turn']
    if phase not in PHASES or turn not in TURNS:
        raise ValueError(f'unexpected cell {phase}/{turn}')
    if (phase, turn) in cells:
        raise ValueError(f'duplicate {phase}/{turn}')
    if row['arm'] != PHASES[phase]:
        raise ValueError(f'wrong arm for {phase}')
    try:
        check_measurements(row, turn)
    except ValueError as exc:
        raise ValueError(f'{phase}/{turn}: {exc}') from exc
    cells[phase, turn] = row


def load(path):
    cells = {}
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                add_cell(cells, json.loads(line))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'line {number}: {exc}') from exc
    missing = [f'{p}/{t}' for p in PHASES for t in TURNS if (p, t) not in cells]
    if missing:
        raise ValueError('missing ' + ', '.join(missing))
    return cells


def render(cells):
    print('Wall time in seconds (pass 1 / pass 2). Answer correctness was not graded.')
    print('| Warm turn | No draft | DFlash2 |\n|---|---:|---:|')
    for turn in TURNS[1:]:
        times = [str(cells[phase, turn]['elapsed_s']) for phase in PHASES]
        print(f'| {turn} | {times[0]} / {times[1]} | {times[2]} / {times[3]} |')
    print(f'\nPrefix seeds: {len(PHASES)} (unscored). Warm completion tokens and finish reasons:')
    for phase in PHASES:
        details = []
        for turn in TURNS[1:]:
            row = cells[phase, turn]
            details.append(f"{turn}: {row['completion_tokens']} ({row['finish']})")
        print(f"{phase}: {', '.join(details)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jsonl', type=Path)
    args = parser.parse_args()
    try:
        render(load(args.jsonl))
    except (OSError, ValueError, KeyError) as exc:
        print(f'No comparison: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
