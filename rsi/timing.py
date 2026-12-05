"""Summarize editing intervals without double-counting nested or parallel calls."""
import json
from pathlib import Path


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)


def summarize_edit_timing(events_path, elapsed_seconds=None):
    path = Path(events_path)
    if not path.exists():
        return {'status': 'unavailable', 'reason': 'No event log'}
    try:
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        return {'status': 'unavailable', 'reason': f'Cannot read complete event log: {exc}'}
    waits, actions, per_name = [], [], {}
    pending_decisions, pending_actions = {}, {}
    incomplete = False
    for item in events:
        kind = item.get('kind')
        if kind in ('evaluation_start', 'improvement_start'):
            break
        if item.get('phase') not in (None, 'editing'):
            continue
        t = item.get('time')
        if not isinstance(t, (int, float)):
            continue
        if kind == 'decision_start':
            pending_decisions[item.get('step')] = t
        elif kind == 'decision':
            start = pending_decisions.pop(item.get('step'), None)
            if start is not None:
                waits.append((start, t))
        elif kind == 'action_start':
            name = item.get('name')
            if name not in ('finalize_gaussian', 'fail_editing'):
                pending_actions.setdefault(item.get('tool_call_id') or name, []).append(t)
        elif kind == 'action_end':
            name = item.get('name')
            queue = pending_actions.get(item.get('tool_call_id') or name, [])
            if queue:
                start = queue.pop(0)
                actions.append((start, t))
                info = per_name.setdefault(name, {'calls': 0, 'failed_calls': 0, 'seconds_sum': 0.0})
                info['calls'] += 1
                info['seconds_sum'] += max(0, t-start)
                result = item.get('result') or {}
                if result.get('status') in ('error', 'failed') or result.get('returncode', 0) not in (0, None):
                    info['failed_calls'] += 1
    incomplete = bool(pending_decisions or any(pending_actions.values()))
    return {'status': 'partial' if incomplete else 'measured',
            'edit_elapsed_seconds': elapsed_seconds,
            'decision_wait_seconds': _union(waits),
            'execution_wall_seconds': _union(actions),
            'decision_calls': len(waits), 'actions': per_name,
            'note': ('Execution is the union of completed top-level editing actions, excluding final evaluation; '
                     'nested calls are not added twice. Per-action sums may overlap. Tool-internal API/model '
                     'waiting is included because it is not separately measured. Incomplete intervals are excluded.')}
