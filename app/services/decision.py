from typing import Any, Dict, List

import networkx as nx


class DecisionEngine:
    """Stable causal decision engine consuming `/simulate` output contracts."""

    def __init__(self, kpis: Dict[str, Dict[str, Any]], graph: nx.DiGraph):
        self.kpis = kpis
        self.graph = graph

    def generate_decision(self, simulation_result: Dict[str, Any]) -> Dict[str, Any]:
        affected_kpis = simulation_result.get('affected_kpis', []) or []
        top_affected = sorted(affected_kpis, key=lambda k: abs(k.get('change', 0.0)), reverse=True)[:10]

        root_causes = self._identify_root_causes(top_affected)
        causal_paths = self._trace_causal_paths(root_causes, top_affected)
        recommended_actions = self._generate_actions(root_causes)

        expected_impact = [
            {
                'kpi_id': item.get('kpi_id'),
                'expected_change': item.get('change', 0.0),
                'direction': item.get('direction', 'decrease'),
                'confidence': item.get('confidence', 0.6),
            }
            for item in top_affected[:5]
        ]

        return {
            'root_causes': root_causes,
            'causal_paths': causal_paths,
            'recommended_actions': recommended_actions,
            'expected_impact': expected_impact,
        }

    def _identify_root_causes(self, affected_kpis: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        influence = {}
        for affected in affected_kpis:
            target_id = affected.get('kpi_id')
            target_change = abs(affected.get('change', 0.0))
            if not target_id or target_id not in self.graph:
                continue

            for upstream in nx.ancestors(self.graph, target_id):
                if upstream == target_id:
                    continue
                path = self._safe_shortest_path(upstream, target_id)
                if not path:
                    continue
                path_weight = self._path_weight(path)
                influence[upstream] = influence.get(upstream, 0.0) + target_change * path_weight

        ranked = sorted(influence.items(), key=lambda item: item[1], reverse=True)
        root_causes = []

        for kpi_id, score in ranked[:8]:
            kpi = self.kpis.get(kpi_id, {})
            root_causes.append(
                {
                    'kpi_id': kpi_id,
                    'kpi_name': kpi.get('name', ''),
                    'kpi_type': kpi.get('kpi_type', 'unknown'),
                    'system_group': kpi.get('system_group', 'unknown'),
                    'influence_score': round(score, 4),
                }
            )

        return root_causes

    def _trace_causal_paths(self, root_causes: List[Dict[str, Any]], affected_kpis: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chains: List[Dict[str, Any]] = []
        targets = [item.get('kpi_id') for item in affected_kpis if item.get('kpi_id')]

        for root in root_causes[:5]:
            source = root.get('kpi_id')
            if not source:
                continue
            for target in targets[:6]:
                path = self._safe_shortest_path(source, target)
                if not path or len(path) < 2:
                    continue
                chains.append(
                    {
                        'root_cause': source,
                        'target': target,
                        'path': path,
                        'path_length': len(path) - 1,
                    }
                )

        return chains[:30]

    def _generate_actions(self, root_causes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        actions = []
        for root in root_causes:
            kpi = self.kpis.get(root.get('kpi_id', ''), {})
            if kpi.get('kpi_type') != 'process':
                continue

            actions.append(
                {
                    'kpi_id': root.get('kpi_id'),
                    'kpi_name': kpi.get('name', ''),
                    'owner': kpi.get('kpi_owner', 'N/A'),
                    'system_group': kpi.get('system_group', 'unknown'),
                    'priority': self._action_priority(root.get('influence_score', 0.0)),
                    'action': 'Review process variance, close compliance gaps, and enforce owner-led corrective bundle.',
                }
            )

        return actions[:10]


    def build_goal_decision(self, goal_result: Dict[str, Any]) -> Dict[str, Any]:
        required_changes = goal_result.get('required_changes', [])
        ranked = sorted(required_changes, key=lambda item: abs(item.get('required_change', 0.0)), reverse=True)

        recommendations = []
        for item in ranked[:10]:
            kpi_id = item.get('kpi_id')
            kpi = self.kpis.get(kpi_id, {})
            kpi_type = kpi.get('kpi_type', 'unknown')
            priority = 'high' if item.get('confidence', 0.6) > 0.8 else 'medium'
            recommendations.append(
                {
                    'kpi_id': kpi_id,
                    'kpi_name': kpi.get('name', ''),
                    'required_change': item.get('required_change', 0.0),
                    'kpi_type': kpi_type,
                    'owner': kpi.get('kpi_owner', 'N/A'),
                    'priority': priority,
                    'action': self._goal_action(kpi_type),
                }
            )

        return {
            'goal': goal_result.get('goal', {}),
            'required_changes': required_changes,
            'causal_paths': goal_result.get('causal_paths', []),
            'recommendations': recommendations,
        }

    def _goal_action(self, kpi_type: str) -> str:
        if kpi_type == 'process':
            return 'Adjust process compliance controls first; monitor daily drift against target.'
        if kpi_type == 'exposure':
            return 'Reduce exposure drivers through workload/device utilization controls.'
        return 'Coordinate upstream mitigations with KPI owner and reassess after intervention cycle.'

    def _safe_shortest_path(self, source: str, target: str) -> List[str]:
        if source not in self.graph or target not in self.graph:
            return []
        try:
            return nx.shortest_path(self.graph, source=source, target=target)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def _path_weight(self, path: List[str]) -> float:
        if len(path) < 2:
            return 0.0
        score = 1.0
        for i in range(len(path) - 1):
            edge = self.graph.edges.get((path[i], path[i + 1]), {})
            score *= edge.get('weight', 0.5) * edge.get('confidence', 0.6)
        return score

    def _action_priority(self, influence_score: float) -> str:
        if influence_score >= 20:
            return 'high'
        if influence_score >= 7:
            return 'medium'
        return 'low'
