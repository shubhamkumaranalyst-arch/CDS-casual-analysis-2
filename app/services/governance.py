from typing import Any, Dict, List

import networkx as nx


class GovernanceIntelligence:
    """Governance compliance and causal risk impact assessment."""

    def __init__(self, kpis: Dict[str, Dict[str, Any]], graph: nx.DiGraph):
        self.kpis = kpis
        self.graph = graph

    def check_compliance(self) -> Dict[str, Any]:
        compliant, at_risk, non_compliant = [], [], []
        details = {}

        for kpi_id, kpi in self.kpis.items():
            status = self._assess_kpi_compliance(kpi)
            details[kpi_id] = status
            if status['status'] == 'compliant':
                compliant.append(kpi_id)
            elif status['status'] == 'at_risk':
                at_risk.append(kpi_id)
            else:
                non_compliant.append(kpi_id)

        compliance_rate = len(compliant) / len(self.kpis) if self.kpis else 0
        impact = self._assess_governance_causal_impact(details)

        return {
            'compliant': compliant,
            'at_risk': at_risk,
            'non_compliant': non_compliant,
            'compliance_rate': compliance_rate,
            'kpi_details': details,
            'causal_impact': impact,
        }

    def _assess_kpi_compliance(self, kpi: Dict[str, Any]) -> Dict[str, Any]:
        current = kpi.get('current_value', 0) or 0
        target = kpi.get('target', 0)
        if isinstance(target, str):
            target = 0

        if current == 0 and target == 0:
            return {'status': 'unknown', 'gap': 0.0, 'gap_percentage': 0.0, 'risk_score': 0.0}

        gap = float(abs(current - target))
        gap_percentage = (gap / abs(target) * 100) if target else 0

        if gap_percentage <= 5:
            status = 'compliant'
            risk_score = 0.1
        elif gap_percentage <= 15:
            status = 'at_risk'
            risk_score = 0.45
        else:
            status = 'non_compliant'
            risk_score = 0.9

        return {
            'status': status,
            'gap': round(gap, 4),
            'gap_percentage': round(gap_percentage, 4),
            'risk_score': risk_score,
        }

    def _assess_governance_causal_impact(self, details: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        impact_summary = []
        for kpi_id, detail in details.items():
            if detail['status'] not in {'at_risk', 'non_compliant'}:
                continue

            downstream_impacts = []
            for successor in self.graph.successors(kpi_id):
                edge = self.graph.edges[kpi_id, successor]
                propagated_risk = detail['risk_score'] * edge.get('weight', 0.4) * edge.get('confidence', 0.5)
                downstream_impacts.append(
                    {
                        'target_kpi_id': successor,
                        'mechanism': edge.get('mechanism', 'clinical'),
                        'relationship': edge.get('relationship', 'increase'),
                        'risk_impact': round(propagated_risk, 4),
                    }
                )

            impact_summary.append(
                {
                    'source_kpi_id': kpi_id,
                    'source_kpi_name': self.kpis.get(kpi_id, {}).get('name', ''),
                    'source_status': detail['status'],
                    'risk_score': detail['risk_score'],
                    'downstream_impacts': sorted(downstream_impacts, key=lambda x: x['risk_impact'], reverse=True)[:10],
                }
            )

        top_risk = sorted(
            impact_summary,
            key=lambda item: sum(d['risk_impact'] for d in item['downstream_impacts']),
            reverse=True,
        )
        return {
            'risk_chains': top_risk,
            'risk_hotspots': top_risk[:5],
        }

    def get_kpi_risk_level(self, kpi_id: str) -> str:
        kpi = self.kpis.get(kpi_id, {})
        status = self._assess_kpi_compliance(kpi)
        if status['status'] == 'compliant':
            return 'low'
        if status['status'] == 'at_risk':
            return 'medium'
        return 'high'

    def flag_violations(self) -> List[Dict[str, Any]]:
        violations = []
        for kpi_id, kpi in self.kpis.items():
            risk_level = self.get_kpi_risk_level(kpi_id)
            if risk_level != 'high':
                continue
            violations.append(
                {
                    'kpi_id': kpi_id,
                    'kpi_name': kpi.get('name', ''),
                    'owner': kpi.get('kpi_owner', ''),
                    'category': kpi.get('category', ''),
                    'current': kpi.get('current_value'),
                    'target': kpi.get('target'),
                    'risk_level': risk_level,
                }
            )
        return violations
