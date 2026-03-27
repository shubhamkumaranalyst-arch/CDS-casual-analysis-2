from collections import defaultdict
from typing import Any, Dict, List

import networkx as nx


class SimulationEngine:
    """Run single and multi-KPI interventions with interaction-aware propagation."""

    def __init__(self, causal_graph: nx.DiGraph, kpis: Dict[str, Dict[str, Any]]):
        self.graph = causal_graph
        self.kpis = kpis
        self.decay_factor = 0.82
        self.max_depth = 5
        self.max_abs_impact = 100.0

    def simulate(self, changes: Dict[str, float]) -> Dict[str, Any]:
        affected = defaultdict(lambda: {'change': 0.0, 'confidence': 0.6})
        causal_paths: List[Dict[str, Any]] = []

        frontier = {
            kpi_id: float(value) - float(self.kpis.get(kpi_id, {}).get('current_value', 0) or 0)
            for kpi_id, value in changes.items()
            if kpi_id in self.kpis
        }

        for depth in range(self.max_depth):
            if not frontier:
                break

            raw_impacts = defaultdict(list)
            next_frontier = defaultdict(float)

            for source, delta in frontier.items():
                for target in self.graph.successors(source):
                    edge = self.graph.edges[source, target]
                    interaction_factor = self._interaction_factor(source, target)
                    impact = (
                        delta
                        * edge.get('weight', 0.5)
                        * (self.decay_factor ** depth)
                        * interaction_factor
                        * (1 if edge.get('relationship', 'increase') == 'increase' else -1)
                    )
                    raw_impacts[target].append(
                        {
                            'source': source,
                            'impact': impact,
                            'confidence': edge.get('confidence', 0.6),
                        }
                    )

            for target, impacts in raw_impacts.items():
                combined = sum(item['impact'] for item in impacts)
                source_count = len(impacts)

                # Mode 2 interaction handling: multi-source target amplification with cap
                interaction_boost = 1 + 0.08 * max(source_count - 1, 0)
                combined *= interaction_boost
                combined = self._saturate_impact(target, combined)

                if abs(combined) < 1e-5:
                    continue

                affected[target]['change'] += combined
                boosted_confidence = max(item.get('confidence', 0.6) for item in impacts)
                boosted_confidence = min(0.95, boosted_confidence + 0.02 * max(source_count - 1, 0))
                affected[target]['confidence'] = max(affected[target]['confidence'], boosted_confidence)

                next_frontier[target] += combined

                for impact_item in impacts:
                    source = impact_item['source']
                    path = [source, target]
                    if source in self.graph and target in self.graph:
                        try:
                            path = nx.shortest_path(self.graph, source=source, target=target)
                        except nx.NetworkXNoPath:
                            path = [source, target]
                    causal_paths.append(
                        {
                            'path': path,
                            'source': source,
                            'target': target,
                            'impact': impact_item['impact'],
                        }
                    )

            frontier = {node: self._bounded_delta(delta) for node, delta in next_frontier.items()}

        affected_kpis = [
            {
                'kpi_id': kpi_id,
                'change': stats['change'],
                'direction': 'increase' if stats['change'] > 0 else 'decrease',
                'confidence': stats.get('confidence', 0.6),
            }
            for kpi_id, stats in affected.items()
        ]

        affected_kpis.sort(key=lambda item: abs(item['change']), reverse=True)
        return {'affected_kpis': affected_kpis, 'causal_paths': causal_paths}

    def _interaction_factor(self, source: str, target: str) -> float:
        source_group = self.kpis.get(source, {}).get('system_group')
        target_group = self.kpis.get(target, {}).get('system_group')
        if source_group == target_group:
            return 1.05
        return 0.9

    def _saturate_impact(self, target: str, impact: float) -> float:
        current = float(self.kpis.get(target, {}).get('current_value', 0) or 0)
        target_value = self.kpis.get(target, {}).get('target', 0)
        if isinstance(target_value, str):
            target_value = 0
        base = max(abs(current), abs(float(target_value or 0)), 1.0)
        normalized = impact / base
        constrained = (normalized / (1 + abs(normalized))) * base
        return max(min(constrained, self.max_abs_impact), -self.max_abs_impact)

    def _bounded_delta(self, delta: float) -> float:
        return max(min(delta, self.max_abs_impact), -self.max_abs_impact)

    def set_decay_factor(self, factor: float):
        self.decay_factor = min(max(factor, 0.1), 0.99)
