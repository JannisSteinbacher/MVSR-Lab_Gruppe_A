"""
Combine all runs of a results folder into runs.csv and print an overview.

    ros2 run driving_evaluation summary [evaluation_results]
"""

import argparse
import csv
import json
import math
from pathlib import Path

COLUMNS = (('run', 'run', '{}'), ('seed', 'seed', '{}'),
           ('success', 'ok', '{}'), ('course_coverage', 'course', '{:.0%}'),
           ('duration_s', 'time s', '{:.0f}'),
           ('distance_m', 'dist m', '{:.1f}'),
           ('min_person_gap_m', 'min gap m', '{:.2f}'),
           ('crossings', 'crossings', '{}'),
           ('mean_wait_s', 'wait s', '{:.1f}'),
           ('emergency_stops', 'e-stops', '{}'),
           ('line_touches', 'line', '{}'),
           ('lane_offset_rms_m', 'offset m', '{:.3f}'),
           ('failed', 'failed because', '{}'))


def load_runs(results_dir):
    """Read the summary of every finished run, oldest first."""
    return [json.loads(path.read_text(encoding='utf-8'))
            for path in sorted(Path(results_dir).glob('run_*/summary.json'))]


def write_runs_csv(results_dir):
    """Write one row per run to runs.csv and return the runs."""
    runs = load_runs(results_dir)
    rows = [{key: ' '.join(value) if isinstance(value, list) else value
             for key, value in run.items() if not isinstance(value, dict)}
            for run in runs]
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with open(Path(results_dir) / 'runs.csv', 'w', newline='',
                  encoding='utf-8') as file:
            writer = csv.DictWriter(file, fields)
            writer.writeheader()
            writer.writerows(rows)
    return runs


def wilson_interval(successes, total, z=1.96):
    """Return the 95 % confidence interval of a success rate."""
    rate = successes / total
    centre = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total
                           + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - spread) / scale), \
        min(1.0, (centre + spread) / scale)


def _text(run, key, form):
    value = run.get(key)
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else 'NO'
    if isinstance(value, list):
        return ', '.join(value)
    return form.format(value)


def print_overview(runs):
    """Print a table of all runs and the numbers over all of them."""
    table = [[title for _, title, _ in COLUMNS]] + [
        [_text(run, key, form) for key, _, form in COLUMNS] for run in runs]
    widths = [max(map(len, column)) for column in zip(*table)]
    for row in table:
        print('  '.join(cell.ljust(width)
                        for cell, width in zip(row, widths)).rstrip())

    successes = sum(run['success'] for run in runs)
    low, high = wilson_interval(successes, len(runs))
    print(f'\nSuccessful runs: {successes}/{len(runs)} '
          f'(95 % confidence: {low:.0%} to {high:.0%})')
    gaps = [run['min_person_gap_m'] for run in runs
            if run['min_person_gap_m'] is not None]
    if gaps:
        print(f'Smallest distance to a person: {min(gaps):.2f} m')
    for key, title in (('collisions_robot_moving', 'Collisions, robot moving'),
                       ('collisions_robot_standing',
                        'Collisions, robot standing'),
                       ('crossings', 'Crossings'),
                       ('line_touches', 'Lines touched')):
        print(f'{title}: {sum(run[key] for run in runs)}')


def main():
    """Run the command line tool."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir', nargs='?',
                        default='evaluation_results')
    args = parser.parse_args()
    runs = write_runs_csv(args.results_dir)
    if not runs:
        raise SystemExit(f'No finished runs in {args.results_dir}')
    print_overview(runs)


if __name__ == '__main__':
    main()
