from typing import Any, Dict, List, Tuple

import networkx as nx


class CausalGraphEngine:
    """
    Build and manage causal DAG for KPIs
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.kpis = {}

    def build_graph(self, kpis: List[Dict[str, Any]]) -> nx.DiGraph:
        """
        Build causal DAG dynamically from KPIs
        """
        self.kpis = {kpi['kpi_id']: kpi for kpi in kpis}
        self.graph.clear()

        # Add all KPIs as nodes
        for kpi in kpis:
            self.graph.add_node(kpi['kpi_id'], **kpi)

        # Infer relationships using rules
        edges = self._infer_relationships(kpis)

        # Add edges with weights
        for source, target, relationship, weight, confidence in edges:
            self.graph.add_edge(
                source, target,
                relationship=relationship,
                weight=weight,
                confidence=confidence
            )

        return self.graph

    def _infer_relationships(self, kpis: List[Dict]) -> List[Tuple]:
        """
        Infer causal relationships using rules
        """
        edges = []

        for i, source_kpi in enumerate(kpis):
            for target_kpi in kpis[i + 1:]:
                relationship, weight, confidence = self._infer_edge(source_kpi, target_kpi)

                if relationship:
                    edges.append((
                        source_kpi['kpi_id'],
                        target_kpi['kpi_id'],
                        relationship,
                        weight,
                        confidence
                    ))

        return edges

    def _infer_edge(self, source: Dict, target: Dict) -> Tuple:
        """
        Infer relationship between two KPIs

        Rules:
        1. Process → Outcome (negative: better process → better outcome)
        2. Exposure → Outcome (positive: higher exposure → higher outcome risk)
        3. Confounder → multiple
        """

        source_type = source.get('kpi_type', 'unknown')
        target_type = target.get('kpi_type', 'unknown')

        # Rule 1: Process → Outcome
        if source_type == 'process' and target_type == 'outcome':
            return ('decrease', 0.7, 0.8)  # Improved process decreases negative outcome

        # Rule 2: Exposure → Outcome
        if source_type == 'exposure' and target_type == 'outcome':
            return ('increase', 0.6, 0.7)  # Higher exposure increases outcome risk

        # Rule 3: Confounder → Outcome
        if source_type == 'confounder' and target_type == 'outcome':
            return ('increase', 0.5, 0.6)

        # Rule 4: Outcome → Outcome (related outcomes)
        if source_type == 'outcome' and target_type == 'outcome':
            # Check domain similarity
            source_domain = source.get('category', '')
            target_domain = target.get('category', '')
            if source_domain == target_domain or any(s in target.get('name', '') for s in source.get('name', '').split()):
                return ('increase', 0.4, 0.5)

        return (None, 0, 0)

    def get_graph(self) -> nx.DiGraph:
        """Return the DAG"""
        return self.graph

    def get_neighbors(self, kpi_id: str, direction: str = 'out') -> List[str]:
        """Get neighbors of a KPI"""
        if direction == 'out':
            return list(self.graph.successors(kpi_id))
        else:
            return list(self.graph.predecessors(kpi_id))

    def get_path(self, source: str, target: str) -> List[str]:
        """Get causal path between two KPIs"""
        try:
            return nx.shortest_path(self.graph, source, target)
        except nx.NetworkXNoPath:
            return []

    def serialize(self) -> Dict:
        """Serialize graph to JSON-compatible format"""
        nodes = [
            {
                'id': node,
                'label': self.kpis[node].get('name', node),
                'type': self.kpis[node].get('kpi_type', 'unknown')
            }
            for node in self.graph.nodes()
        ]

        edges = [
            {
                'source': source,
                'target': target,
                'relationship': data['relationship'],
                'weight': data['weight'],
                'confidence': data['confidence']
            }
            for source, target, data in self.graph.edges(data=True)
        ]

        return {'nodes': nodes, 'edges': edges}
