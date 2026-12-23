"""Rebind existing utility evidence; never execute kernels, models or memory writes.

An opportunity label belongs to one exact candidate/reference/problem tuple.
It is neither a selector answer key nor proof of semantic transfer knowledge.
"""
import argparse
import collections
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'runs/transfer_opportunity_ledger_20261104'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build():
    bindings = {}
    rows = []
    sessions = set()

    def bind(path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        if expected is not None and actual != expected:
            raise ValueError('Evidence changed: ' + str(path))
        bindings[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = actual
        return path

    def review(batch, filename):
        folder = ROOT / 'runs' / batch
        value = read(bind(folder / 'analysis' / filename))
        for name, expected in value.get('input_sha256', {}).items():
            path = Path(name)
            bind(path if path.is_absolute() else folder / path, expected)
        return folder, value

    def paired(name, path, parent, candidate, problem, condition, source_task,
               target_task, reference, scope, expected_ratio, expected_seed):
        m = read(bind(path))
        assert m['session_id'] not in sessions, 'Duplicate session in ledger'
        sessions.add(m['session_id'])
        bind(parent, m['parent_sha256'])
        bind(candidate, m['candidate_sha256'])
        bind(problem)
        assert m['condition_sha256'] == condition and m['seed'] == expected_seed
        assert m['semantic_passed'] is True
        assert m['evaluation_protocol'] == 'semantic-v3' and m['precision'] == 'fp32_ieee_v2'
        assert m['paired_alternating'] is True
        assert len(m['parent_samples_ms']) == len(m['candidate_samples_ms']) == 3
        assert all(math.isfinite(x) and x > 0 for x in m['parent_samples_ms'] + m['candidate_samples_ms'])
        for check in m['checks'].values():
            assert check['passed'] is True
            bind(check['log'], check['sha256'])
        ratio = statistics.median(m['parent_samples_ms']) / statistics.median(m['candidate_samples_ms'])
        assert math.isclose(ratio, expected_ratio, rel_tol=1e-12)
        label = ('measured_positive_exact_bundle' if ratio > 1.02 else
                 'measured_negative_exact_bundle' if ratio < 1 / 1.02 else 'near_parity_exact_bundle')
        rows.append(dict(name=name, scope=scope, source_task=source_task,
            target_task=target_task, reference=reference,
            reference_sha256=m['parent_sha256'], candidate_sha256=m['candidate_sha256'],
            problem_sha256=sha(problem), condition_sha256=condition,
            session_id=m['session_id'], seed=m['seed'], ratio_reference_over_candidate=ratio,
            opportunity_label=label, semantic_passed=True,
            standalone_transformation_utility='unknown', agent_use_verified=False,
            fresh_validation_eligible=False,
            note='Historical exposed/exhausted development evidence; no new draws authorized. One process, three within-session timings.'))

    folder, report = review('source54_final_target59_opportunity_20261103', 'review.json')
    plan = read(bind(folder / 'plan.json'))
    for path, expected in plan['inputs'].items():
        bind(path, expected)
    assert len(plan['trials']) == len(report['sessions']) == 6
    trials = {r['name']: r for r in plan['trials']}
    for r in report['sessions']:
        t = trials[r['name']]
        p = Path(t['folder'])
        paired(r['name'], r['output'], p / (t['control'] + '.py'), p / 'source54.py',
               p / 'problem59.py', t['condition_sha256'], 54, 59, t['control'],
               'exact_cross_task_program_on_target', r['ratio_control_over_source'], t['seed'])
    assert report['stable_opportunity_screen'] is False
    assert report['source_trajectories_improving_both_contrasts'] == [2]

    folder, report = review('source54_case_utility_20261103', 'review.json')
    plan = read(bind(folder / 'plan.json'))
    for path, expected in plan['inputs'].items():
        bind(path, expected)
    assert len(plan['trials']) == len(report['details']) == 6
    trials = {r['name']: r for r in plan['trials']}
    for r in report['details']:
        t = trials[r['name']]
        paired('source54_' + r['name'], r['output'], folder / 'sources' / (t['control'] + '.py'),
               folder / 'sources/case.py', folder / 'sources/problem.py', plan['condition_sha256'],
               54, 54, 'source_task_' + t['control'], 'local_source_only',
               r['ratio_control_over_case'], t['seed'])

    folder, analysis = review('source57_utility_20261103', 'factor_analysis.json')
    utility = read(bind(folder / 'analysis/utility_review.json'))
    assert utility['analysis_sha256'] == sha(folder / 'analysis/factor_analysis.json')
    manifest = read(bind(folder / 'manifest.json'))
    bind(manifest['problem'], manifest['problem_sha256'])
    assert analysis['complete'] and analysis['audited_valid_sessions'] == len(manifest['schedule']) == 3
    variant = analysis['variants'][0]
    for r in variant['sessions']:
        paired('source57_block_' + str(r['block']),
               folder / f"measurements/observed_no_dot_bundle/block_{r['block']:02d}.json",
               manifest['parent'], manifest['variants'][0]['candidate'], manifest['problem'],
               manifest['condition_sha256'], 57, 57, 'source_task_parent', 'local_source_only',
               r['ratio'], r['seed'])
    assert utility['local_source_utility_gate_passed'] and not utility['target_transfer_proven']

    folder, components = review('executable_source_slot_smoke_import_fix_20261103', 'review.json')
    component_rows = []
    for c in components['cases']:
        result = read(bind(folder / 'cases' / c['name'] / 'result.json'))
        a = result['metrics']['attempts'][0]
        assert a['source_execution']['outcome'] == c['outcome']
        assert a['passed_verification'] == c['target_verification_passed']
        assert a['candidate_origin'] == 'qualified_memory_source'
        component_rows.append(dict(name=c['name'], source_task=c['source_task'], target_task=c['target_task'],
            outcome=c['outcome'], returned_parent=c['returned_parent'],
            scope='functional_component_only_not_independent_utility',
            permitted_conclusion=('Reject unchanged program: observed target semantic failure; adapted source usefulness remains unknown.'
                if c['outcome'] == 'target_verification_failed' else
                'Actual source-slot accept/retain behavior observed; not independent policy benefit.'),
            fresh_validation_eligible=False))
    assert len(component_rows) == 3
    counts = collections.Counter((r['scope'], r['opportunity_label']) for r in rows)
    assert len(rows) == 15
    assert counts['exact_cross_task_program_on_target', 'measured_positive_exact_bundle'] == 2
    assert counts['exact_cross_task_program_on_target', 'measured_negative_exact_bundle'] == 4
    bind(__file__)
    return dict(version='opportunity-ledger-v1', model_calls=0, gpu_calls=0,
        historical_paired_sessions=len(rows), observations=rows, component_checks=component_rows,
        counts=[dict(scope=k[0], label=k[1], sessions=v) for k, v in sorted(counts.items())],
        comparison_unit=['candidate_sha256', 'reference_sha256', 'problem_sha256', 'condition_sha256'],
        all_reject_interpretation='Allowed. Does not prove no useful partial adaptation. Separate rejection validity, opportunity availability, selection and implementation.',
        positive_target_opportunities_exist=True,
        fresh_unexhausted_independent_positive_validation_cases_established=0,
        full_release=False,
        limitations=['Local source utility is not target utility.',
            'Negative unchanged-program utility is not uselessness of every source-derived adaptation.',
            'Positive exact-program opportunity is not causal value of source information versus local optimization.',
            'All enumerated historical states remain exposed and exhausted; no favorable repeat or replacement.',
            'Selected-case capability evidence and whole-policy 400-outcome evaluation require separate denominators.'],
        input_sha256=bindings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DEFAULT)
    p.add_argument('--verify', action='store_true', help='Compare without rewriting any result')
    args = p.parse_args()
    value = build()
    if args.verify:
        assert read(args.output / 'review.json') == value, 'Ledger differs from current evidence'
    else:
        if (args.output / 'review.json').exists():
            raise FileExistsError('Existing ledger: use --verify, never overwrite')
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'review.json').write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps({k: value[k] for k in ('model_calls', 'gpu_calls', 'historical_paired_sessions', 'counts',
        'fresh_unexhausted_independent_positive_validation_cases_established', 'full_release')}, indent=2))


if __name__ == '__main__':
    main()
