from typing import Any, Dict, List

import networkx as nx


class DecisionEngine:
    """Derive root causes, causal chains, and process-focused actions."""

    def __init__(self, kpis: Dict[str, Dict[str, Any]], graph: nx.DiGraph):
        self.kpis = kpis
        self.graph = graph

    def generate_decision(self, simulation_result: Dict[str, Any]) -> Dict[str, Any]:
        affected_kpis = simulation_result.get('affected_kpis', [])
        contributions = simulation_result.get('contributions', {})

        root_causes = self._identify_root_causes(contributions)
        causal_paths = self._trace_causal_paths(root_causes, affected_kpis)
        recommended_actions = self._generate_actions(root_causes)
        expected_impact = self._project_impact(root_causes, affected_kpis)

        return {
            'root_causes': root_causes,
            'causal_paths': causal_paths,
            'recommended_actions': recommended_actions,
            'expected_impact': expected_impact,
        }

    def _identify_root_causes(self, contributions: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        influence: Dict[str, float] = {}

        for _target, paths in contributions.items():
            for path_info in paths:
                src = path_info.get('source')
                impact = abs(path_info.get('impact', 0.0))
                if not src:
                    continue
                influence[src] = influence.get(src, 0.0) + impact

        ranked = sorted(influence.items(), key=lambda item: item[1], reverse=True)
        root_causes = []
        for kpi_id, score in ranked[:8]:
            kpi = self.kpis.get(kpi_id, {})
            if kpi.get('kpi_type') not in {'process', 'exposure', 'confounder'}:
                continue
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
        top_targets = [item['kpi_id'] for item in affected_kpis[:6]]
        chains: List[Dict[str, Any]] = []

        for root in root_causes[:5]:
            source = root['kpi_id']
            for target in top_targets:
                if source == target or source not in self.graph or target not in self.graph:
                    continue
                try:
                    for path in nx.all_simple_paths(self.graph, source=source, target=target, cutoff=5):
                        chains.append(
                            {
                                'root_cause': source,
                                'target': target,
                                'path': path,
                                'path_length': len(path) - 1,
                            }
                        )
                except nx.NetworkXNoPath:
                    continue

        return sorted(chains, key=lambda item: item['path_length'])[:25]

    def _generate_actions(self, root_causes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        actions: List[Dict[str, Any]] = []

        for root in root_causes:
            if root['kpi_type'] != 'process':
                continue
            kpi = self.kpis.get(root['kpi_id'], {})
            actions.append(
                {
                    'kpi_id': root['kpi_id'],
                    'kpi_name': kpi.get('name', ''),
                    'owner': kpi.get('kpi_owner', 'N/A'),
                    'system_group': kpi.get('system_group', 'unknown'),
                    'action': self._compose_process_action(kpi),
                    'priority': self._action_priority(root['influence_score']),
                }
            )

        return actions[:10]

    def _project_impact(self, root_causes: List[Dict[str, Any]], affected_kpis: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        impact_map = {item['kpi_id']: item for item in affected_kpis}
        projection: List[Dict[str, Any]] = []

        for root in root_causes[:5]:
            downstream = []
            for target in list(self.graph.successors(root['kpi_id']))[:5]:
                if target in impact_map:
                    downstream.append(
                        {
                            'kpi_id': target,
                            'expected_change': impact_map[target]['change'],
                            'confidence': impact_map[target]['confidence'],
                        }
                    )
            projection.append(
                {
                    'root_cause': root['kpi_id'],
                    'influence_score': root['influence_score'],
                    'downstream_expectation': downstream,
                }
            )

        return projection

    def _compose_process_action(self, kpi: Dict[str, Any]) -> str:
        group = kpi.get('system_group', 'clinical')
        if group == 'medication_safety':
            return 'Tighten medication reconciliation and audit high-risk prescriptions per shift.'
        if group == 'infection_control':
            return 'Enforce bundle compliance checks and close hygiene protocol gaps daily.'
        if group == 'surgical':
            return 'Standardize perioperative checklist adherence and monitor theatre turnaround variance.'
        if group == 'system_load':
            return 'Rebalance staffing and throughput controls to reduce overload-driven process drift.'
        return 'Implement targeted process control plan and weekly variance review with KPI owner.'

    def _action_priority(self, influence_score: float) -> str:
        if influence_score >= 30:
            return 'high'
        if influence_score >= 10:
            return 'medium'
        return 'low'
