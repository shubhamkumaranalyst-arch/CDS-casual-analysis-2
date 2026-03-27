from collections import defaultdict, deque
from typing import Any, Dict, List

import networkx as nx


class SimulationEngine:
    """Simulate KPI interventions with constrained multi-source propagation."""

    MECHANISM_FACTOR = {
        'clinical': 1.0,
        'operational': 0.85,
        'statistical': 0.75,
    }

    def __init__(self, causal_graph: nx.DiGraph, kpis: Dict[str, Dict[str, Any]]):
        self.graph = causal_graph
        self.kpis = kpis
        self.decay_factor = 0.82
        self.max_depth = 6
        self.max_abs_impact = 100.0

    def simulate(self, changes: Dict[str, float]) -> Dict[str, Any]:
        affected: Dict[str, Dict[str, Any]] = {}
        contributions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        queue = deque()

        for kpi_id, new_value in changes.items():
            if kpi_id not in self.kpis:
                continue
            current_value = self.kpis[kpi_id].get('current_value', 0) or 0
            delta = float(new_value) - float(current_value)
            queue.append((kpi_id, delta, 0, [kpi_id]))

        while queue:
            node_id, delta, level, path = queue.popleft()
            if level >= self.max_depth:
                continue

            for successor in self.graph.successors(node_id):
                edge = self.graph.edges[node_id, successor]
                interaction_factor = self._interaction_factor(node_id, successor)
                mechanism_factor = self.MECHANISM_FACTOR.get(edge.get('mechanism', 'clinical'), 0.8)
                weight = edge.get('weight', 0.5)
                relationship_multiplier = 1.0 if edge.get('relationship') == 'increase' else -1.0
                decay = self.decay_factor ** level

                impact = delta * weight * decay * interaction_factor * mechanism_factor * relationship_multiplier
                impact = self._saturate_impact(successor, impact)

                if abs(impact) < 1e-4:
                    continue

                if successor not in affected:
                    affected[successor] = {
                        'kpi_id': successor,
                        'change': 0.0,
                        'direction': 'increase',
                        'level': level + 1,
                        'confidence': 0.0,
                    }

                affected[successor]['change'] += impact
                affected[successor]['direction'] = 'increase' if affected[successor]['change'] >= 0 else 'decrease'
                affected[successor]['level'] = min(affected[successor]['level'], level + 1)
                affected[successor]['confidence'] = max(
                    affected[successor]['confidence'],
                    edge.get('confidence', 0.5) * interaction_factor,
                )

                contributions[successor].append(
                    {
                        'source': node_id,
                        'path': path + [successor],
                        'impact': impact,
                        'mechanism': edge.get('mechanism', 'clinical'),
                    }
                )

                next_delta = self._bounded_delta(affected[successor]['change'])
                queue.append((successor, next_delta, level + 1, path + [successor]))

        affected_kpis = sorted(affected.values(), key=lambda item: abs(item['change']), reverse=True)
        causal_paths = self._collapse_paths(contributions)

        return {
            'changes': changes,
            'affected_kpis': affected_kpis,
            'causal_paths': causal_paths,
            'contributions': dict(contributions),
        }

    def _interaction_factor(self, source: str, target: str) -> float:
        indegree = max(self.graph.in_degree(target), 1)
        outdegree = max(self.graph.out_degree(source), 1)
        source_group = self.kpis.get(source, {}).get('system_group')
        target_group = self.kpis.get(target, {}).get('system_group')
        group_factor = 1.12 if source_group == target_group else 0.93
        network_factor = 1.0 + min((indegree + outdegree) / 20, 0.25)
        return round(group_factor * network_factor, 4)

    def _saturate_impact(self, target: str, impact: float) -> float:
        current = self.kpis.get(target, {}).get('current_value', 0) or 0
        target_value = self.kpis.get(target, {}).get('target', 0)
        if isinstance(target_value, str):
            target_value = 0

        magnitude_base = max(abs(current), abs(target_value), 1.0)
        normalized = impact / magnitude_base
        saturated = (normalized / (1 + abs(normalized))) * magnitude_base
        return max(min(saturated, self.max_abs_impact), -self.max_abs_impact)

    def _bounded_delta(self, delta: float) -> float:
        return max(min(delta, self.max_abs_impact), -self.max_abs_impact)

    def _collapse_paths(self, contributions: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        path_map: Dict[str, Dict[str, Any]] = {}
        for target, items in contributions.items():
            for item in items:
                path_key = ' -> '.join(item['path'])
                if path_key not in path_map:
                    path_map[path_key] = {
                        'target': target,
                        'path': item['path'],
                        'combined_impact': 0.0,
                        'mechanisms': set(),
                    }
                path_map[path_key]['combined_impact'] += item['impact']
                path_map[path_key]['mechanisms'].add(item['mechanism'])

        collapsed = []
        for value in path_map.values():
            collapsed.append(
                {
                    'target': value['target'],
                    'path': value['path'],
                    'combined_impact': value['combined_impact'],
                    'mechanisms': sorted(value['mechanisms']),
                }
            )

        return sorted(collapsed, key=lambda x: abs(x['combined_impact']), reverse=True)[:50]

    def set_decay_factor(self, factor: float):
        self.decay_factor = min(max(factor, 0.1), 0.99)
