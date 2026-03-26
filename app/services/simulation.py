from typing import Any, Dict

import networkx as nx


class SimulationEngine:
    """
    Simulate impact of KPI changes through DAG
    """

    def __init__(self, causal_graph: nx.DiGraph, kpis: Dict):
        self.graph = causal_graph
        self.kpis = kpis
        self.decay_factor = 0.8  # Impact decay across levels

    def simulate(self, changes: Dict[str, float]) -> Dict[str, Any]:
        """
        Simulate impact of changing KPIs

        Args:
            changes: {kpi_id: new_value}

        Returns:
            affected_kpis with calculated changes
        """
        affected = {}
        visited = set()

        for kpi_id, new_value in changes.items():
            if kpi_id not in self.kpis:
                continue

            current_value = self.kpis[kpi_id].get('current_value', 0)
            delta = new_value - current_value if current_value else new_value

            # Propagate through DAG
            self._propagate(kpi_id, delta, affected, visited, level=0)

        return {
            'changes': changes,
            'affected_kpis': [
                {
                    'kpi_id': kpi_id,
                    'change': impact['change'],
                    'direction': impact['direction'],
                    'level': impact['level'],
                    'confidence': impact['confidence']
                }
                for kpi_id, impact in affected.items()
            ]
        }

    def _propagate(self, kpi_id: str, delta: float, affected: Dict, visited: set, level: int = 0, decay: float = 1.0):
        """
        Recursively propagate changes through DAG
        """
        if kpi_id in visited or level > 5:  # Prevent cycles and deep propagation
            return

        visited.add(kpi_id)

        # Get downstream KPIs
        successors = list(self.graph.successors(kpi_id))

        for successor in successors:
            edge_data = self.graph.edges[kpi_id, successor]
            weight = edge_data.get('weight', 0.5)
            relationship = edge_data.get('relationship', 'increase')
            confidence = edge_data.get('confidence', 0.5)

            # Calculate impact
            if relationship == 'increase':
                impact = delta * weight * decay
            else:  # decrease
                impact = -delta * weight * decay

            # Store impact
            if successor not in affected:
                affected[successor] = {
                    'change': 0,
                    'direction': 'increase' if impact > 0 else 'decrease',
                    'level': level + 1,
                    'confidence': confidence * decay
                }

            affected[successor]['change'] += impact

            # Recursively propagate
            new_decay = decay * self.decay_factor
            self._propagate(successor, impact, affected, visited, level + 1, new_decay)

    def set_decay_factor(self, factor: float):
        """Set impact decay factor"""
        self.decay_factor = factor
