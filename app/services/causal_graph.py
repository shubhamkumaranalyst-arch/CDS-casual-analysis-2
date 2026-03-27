from collections import defaultdict
from typing import Any, Dict, List, Tuple

import networkx as nx


class CausalGraphEngine:
    """Build and manage domain-aware causal DAG for KPIs."""

    TYPE_PRIORITY = {'confounder': 0, 'exposure': 1, 'process': 2, 'outcome': 3, 'unknown': 4}

    def __init__(self):
        self.graph = nx.DiGraph()
        self.kpis: Dict[str, Dict[str, Any]] = {}
        self.grouped_systems: Dict[str, List[str]] = defaultdict(list)
        self.confounder_links: Dict[str, List[str]] = defaultdict(list)

    def build_graph(self, kpis: List[Dict[str, Any]]) -> nx.DiGraph:
        """Build causal DAG from grouped KPIs and rule-based mechanisms."""
        self.kpis = {kpi['kpi_id']: kpi for kpi in kpis}
        self.graph.clear()
        self.grouped_systems.clear()
        self.confounder_links.clear()

        ordered = sorted(
            kpis,
            key=lambda item: (
                self.TYPE_PRIORITY.get(item.get('kpi_type', 'unknown'), 99),
                item.get('system_group', ''),
                str(item.get('kpi_id', '')),
            ),
        )

        for kpi in ordered:
            system_group = kpi.get('system_group', 'nursing_care')
            self.grouped_systems[system_group].append(kpi['kpi_id'])
            self.graph.add_node(kpi['kpi_id'], **kpi)

        edges = self._infer_relationships(ordered)
        for source, target, payload in edges:
            if source == target:
                continue
            if self._creates_cycle(source, target):
                continue
            self.graph.add_edge(source, target, **payload)
            if self.kpis.get(source, {}).get('is_confounder'):
                self.confounder_links[source].append(target)

        return self.graph

    def _infer_relationships(self, kpis: List[Dict[str, Any]]) -> List[Tuple[str, str, Dict[str, Any]]]:
        edges: List[Tuple[str, str, Dict[str, Any]]] = []

        for i, source_kpi in enumerate(kpis):
            for target_kpi in kpis[i + 1:]:
                edges.extend(self._infer_pairwise_edges(source_kpi, target_kpi))

        edges.extend(self._infer_cross_system_edges(kpis))
        edges.extend(self._infer_confounder_edges(kpis))
        return edges

    def _infer_pairwise_edges(self, source: Dict[str, Any], target: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any]]]:
        src_type = source.get('kpi_type', 'unknown')
        tgt_type = target.get('kpi_type', 'unknown')
        src_group = source.get('system_group')
        tgt_group = target.get('system_group')

        edges: List[Tuple[str, str, Dict[str, Any]]] = []

        # Rule 1: Process -> Outcome (same system)
        if src_type == 'process' and tgt_type == 'outcome' and src_group == tgt_group:
            edges.append((source['kpi_id'], target['kpi_id'], self._edge_payload(0.72, 0.82, 'clinical', 'decrease')))

        # Rule 2: Exposure -> Outcome (same system)
        if src_type == 'exposure' and tgt_type == 'outcome' and src_group == tgt_group:
            edges.append((source['kpi_id'], target['kpi_id'], self._edge_payload(0.78, 0.86, 'clinical', 'increase')))

        # Rule 3: Outcome -> downstream Outcome (clinical progression)
        if src_type == 'outcome' and tgt_type == 'outcome':
            if src_group == tgt_group:
                edges.append((source['kpi_id'], target['kpi_id'], self._edge_payload(0.52, 0.7, 'clinical', 'increase')))

        return edges

    def _infer_cross_system_edges(self, kpis: List[Dict[str, Any]]) -> List[Tuple[str, str, Dict[str, Any]]]:
        edges: List[Tuple[str, str, Dict[str, Any]]] = []
        medication_nodes = [k for k in kpis if k.get('system_group') == 'medication_safety']
        infection_nodes = [k for k in kpis if k.get('system_group') == 'infection_control']
        complication_nodes = [
            k for k in kpis
            if k.get('kpi_type') == 'outcome' and any(word in k.get('name', '').lower() for word in ['complication', 'mortality', 'readmission'])
        ]
        workload_nodes = [k for k in kpis if k.get('system_group') == 'system_load' or k.get('is_confounder')]

        # medication -> infection
        for src in medication_nodes:
            for tgt in infection_nodes:
                if src.get('kpi_type') in {'process', 'exposure', 'confounder'} and tgt.get('kpi_type') == 'outcome':
                    edges.append((src['kpi_id'], tgt['kpi_id'], self._edge_payload(0.66, 0.76, 'clinical', 'increase')))

        # infection -> complications
        for src in infection_nodes:
            if src.get('kpi_type') != 'outcome':
                continue
            for tgt in complication_nodes:
                if src['kpi_id'] != tgt['kpi_id']:
                    edges.append((src['kpi_id'], tgt['kpi_id'], self._edge_payload(0.68, 0.79, 'clinical', 'increase')))

        # workload -> all systems
        for src in workload_nodes:
            for tgt in kpis:
                if src['kpi_id'] == tgt['kpi_id']:
                    continue
                if tgt.get('kpi_type') in {'process', 'outcome', 'exposure'}:
                    edges.append((src['kpi_id'], tgt['kpi_id'], self._edge_payload(0.55, 0.74, 'operational', 'increase')))

        return edges

    def _infer_confounder_edges(self, kpis: List[Dict[str, Any]]) -> List[Tuple[str, str, Dict[str, Any]]]:
        edges: List[Tuple[str, str, Dict[str, Any]]] = []
        confounders = [k for k in kpis if k.get('is_confounder')]
        targets = [k for k in kpis if not k.get('is_confounder')]

        for src in confounders:
            for tgt in targets:
                if src['kpi_id'] == tgt['kpi_id']:
                    continue
                mechanism = 'statistical' if tgt.get('kpi_type') == 'outcome' else 'operational'
                edges.append((src['kpi_id'], tgt['kpi_id'], self._edge_payload(0.48, 0.69, mechanism, 'increase')))

        return edges

    def _edge_payload(self, weight: float, confidence: float, mechanism: str, relationship: str) -> Dict[str, Any]:
        return {
            'relationship': relationship,
            'weight': round(min(max(weight, 0.05), 0.95), 3),
            'confidence': round(min(max(confidence, 0.05), 0.99), 3),
            'mechanism': mechanism,
        }

    def _creates_cycle(self, source: str, target: str) -> bool:
        if self.graph.has_edge(source, target):
            return True
        self.graph.add_edge(source, target)
        cycle_exists = not nx.is_directed_acyclic_graph(self.graph)
        self.graph.remove_edge(source, target)
        return cycle_exists

    def get_graph(self) -> nx.DiGraph:
        return self.graph

    def get_neighbors(self, kpi_id: str, direction: str = 'out') -> List[str]:
        if direction == 'out':
            return list(self.graph.successors(kpi_id))
        return list(self.graph.predecessors(kpi_id))

    def get_path(self, source: str, target: str) -> List[str]:
        try:
            return nx.shortest_path(self.graph, source, target)
        except nx.NetworkXNoPath:
            return []

    def get_causal_paths(self, source: str, max_depth: int = 4) -> List[List[str]]:
        paths: List[List[str]] = []
        for target in self.graph.nodes:
            if target == source:
                continue
            try:
                for path in nx.all_simple_paths(self.graph, source=source, target=target, cutoff=max_depth):
                    if len(path) > 1:
                        paths.append(path)
            except nx.NetworkXNoPath:
                continue
        return paths

    def serialize(self) -> Dict[str, Any]:
        nodes = [
            {
                'id': node,
                'label': self.kpis[node].get('name', node),
                'type': self.kpis[node].get('kpi_type', 'unknown'),
                'system_group': self.kpis[node].get('system_group', 'nursing_care'),
                'is_confounder': self.kpis[node].get('is_confounder', False),
            }
            for node in self.graph.nodes()
        ]

        edges = [
            {
                'source': source,
                'target': target,
                'relationship': data['relationship'],
                'weight': data['weight'],
                'confidence': data['confidence'],
                'mechanism': data.get('mechanism', 'clinical'),
            }
            for source, target, data in self.graph.edges(data=True)
        ]

        return {
            'nodes': nodes,
            'edges': edges,
            'grouped_systems': dict(self.grouped_systems),
            'confounders': dict(self.confounder_links),
        }
