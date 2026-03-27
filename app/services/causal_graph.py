from collections import defaultdict
from typing import Any, Dict, List, Tuple

import networkx as nx


class CausalGraphEngine:
    """Build and manage a constrained, domain-aware causal DAG for KPIs."""

    TYPE_PRIORITY = {'confounder': 0, 'exposure': 1, 'process': 2, 'outcome': 3, 'unknown': 4}
    CLINICAL_DOWNSTREAM_HINTS = ('complication', 'mortality', 'sepsis', 'readmission', 'adverse')

    def __init__(self):
        self.graph = nx.DiGraph()
        self.kpis: Dict[str, Dict[str, Any]] = {}
        self.grouped_systems: Dict[str, List[str]] = defaultdict(list)
        self.confounder_links: Dict[str, List[str]] = defaultdict(list)

    def build_graph(self, kpis: List[Dict[str, Any]]) -> nx.DiGraph:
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
            group = kpi.get('system_group', 'nursing_care')
            self.grouped_systems[group].append(kpi['kpi_id'])
            self.graph.add_node(kpi['kpi_id'], **kpi)

        for source, target, payload in self._infer_relationships(ordered):
            if source == target or self.graph.has_edge(source, target):
                continue
            if self._creates_cycle(source, target):
                continue
            self.graph.add_edge(source, target, **payload)
            if self.kpis.get(source, {}).get('is_confounder'):
                self.confounder_links[source].append(target)

        return self.graph

    def _infer_relationships(self, kpis: List[Dict[str, Any]]) -> List[Tuple[str, str, Dict[str, Any]]]:
        edges: List[Tuple[str, str, Dict[str, Any]]] = []

        for i, source in enumerate(kpis):
            for target in kpis[i + 1:]:
                edges.extend(self._infer_pairwise_edges(source, target))

        edges.extend(self._infer_confounder_edges(kpis))
        return edges

    def _infer_pairwise_edges(self, source: Dict[str, Any], target: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any]]]:
        src_type = source.get('kpi_type', 'unknown')
        tgt_type = target.get('kpi_type', 'unknown')
        src_group = source.get('system_group')
        tgt_group = target.get('system_group')

        edges: List[Tuple[str, str, Dict[str, Any]]] = []

        # Process -> Outcome (same group only)
        if src_type == 'process' and tgt_type == 'outcome' and src_group == tgt_group:
            edges.append((source['kpi_id'], target['kpi_id'], self._edge_payload(0.68, 0.82, 'clinical', 'decrease')))

        # Exposure -> Outcome (same group only)
        if src_type == 'exposure' and tgt_type == 'outcome' and src_group == tgt_group:
            edges.append((source['kpi_id'], target['kpi_id'], self._edge_payload(0.73, 0.84, 'clinical', 'increase')))

        # Outcome -> downstream Outcome (narrow clinical progression)
        if src_type == 'outcome' and tgt_type == 'outcome':
            if src_group == tgt_group and self._is_downstream_clinical(source, target):
                edges.append((source['kpi_id'], target['kpi_id'], self._edge_payload(0.5, 0.72, 'clinical', 'increase')))

        return edges

    def _infer_confounder_edges(self, kpis: List[Dict[str, Any]]) -> List[Tuple[str, str, Dict[str, Any]]]:
        edges: List[Tuple[str, str, Dict[str, Any]]] = []
        confounders = [k for k in kpis if k.get('is_confounder')]

        for conf in confounders:
            touched_groups = set()
            for target in kpis:
                if target['kpi_id'] == conf['kpi_id']:
                    continue
                if target.get('kpi_type') not in {'process', 'outcome', 'exposure'}:
                    continue

                # Confounders can span multiple groups, but keep one strongest link per group/type pair
                group_key = (target.get('system_group'), target.get('kpi_type'))
                if group_key in touched_groups and target.get('kpi_type') != 'outcome':
                    continue

                mechanism = 'statistical' if target.get('kpi_type') == 'outcome' else 'operational'
                edges.append((conf['kpi_id'], target['kpi_id'], self._edge_payload(0.44, 0.69, mechanism, 'increase')))
                touched_groups.add(group_key)

        return edges

    def _is_downstream_clinical(self, source: Dict[str, Any], target: Dict[str, Any]) -> bool:
        src_text = f"{source.get('name', '')} {source.get('description', '')}".lower()
        tgt_text = f"{target.get('name', '')} {target.get('description', '')}".lower()

        src_score = sum(1 for hint in self.CLINICAL_DOWNSTREAM_HINTS if hint in src_text)
        tgt_score = sum(1 for hint in self.CLINICAL_DOWNSTREAM_HINTS if hint in tgt_text)

        if src_score == 0 and tgt_score == 0:
            # avoid over-connecting bland outcomes
            overlap_terms = set(src_text.split()) & set(tgt_text.split())
            return len([term for term in overlap_terms if len(term) > 5]) >= 2

        return tgt_score >= src_score

    def _edge_payload(self, weight: float, confidence: float, mechanism: str, relationship: str) -> Dict[str, Any]:
        return {
            'relationship': relationship,
            'weight': round(min(max(weight, 0.05), 0.95), 3),
            'confidence': round(min(max(confidence, 0.05), 0.99), 3),
            'mechanism': mechanism,
        }

    def _creates_cycle(self, source: str, target: str) -> bool:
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


    def get_upstream_nodes(self, target_kpi_id: str) -> List[str]:
        if target_kpi_id not in self.graph:
            return []
        reverse_graph = self.graph.reverse(copy=True)
        return sorted(nx.descendants(reverse_graph, target_kpi_id))

    def get_upstream_paths(self, target_kpi_id: str, max_depth: int = 5) -> List[List[str]]:
        if target_kpi_id not in self.graph:
            return []

        reverse_graph = self.graph.reverse(copy=True)
        upstream_nodes = nx.descendants(reverse_graph, target_kpi_id)
        paths: List[List[str]] = []

        for upstream in upstream_nodes:
            try:
                for path in nx.all_simple_paths(self.graph, source=upstream, target=target_kpi_id, cutoff=max_depth):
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
