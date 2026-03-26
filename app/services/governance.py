from typing import Any, Dict, List


class GovernanceIntelligence:
    """
    Governance compliance and risk assessment
    """

    def __init__(self, kpis: Dict):
        self.kpis = kpis

    def check_compliance(self) -> Dict[str, Any]:
        """
        Check compliance status for all KPIs
        """
        compliant = []
        at_risk = []
        non_compliant = []

        for kpi_id, kpi in self.kpis.items():
            status = self._assess_kpi_compliance(kpi)

            if status['status'] == 'compliant':
                compliant.append(kpi_id)
            elif status['status'] == 'at_risk':
                at_risk.append(kpi_id)
            else:
                non_compliant.append(kpi_id)

        return {
            'compliant': compliant,
            'at_risk': at_risk,
            'non_compliant': non_compliant,
            'compliance_rate': len(compliant) / len(self.kpis) if self.kpis else 0
        }

    def _assess_kpi_compliance(self, kpi: Dict) -> Dict[str, Any]:
        """Assess single KPI compliance"""
        current = kpi.get('current_value', 0)
        target = kpi.get('target', 0)

        if isinstance(target, str):
            target = 0

        if current == 0 and target == 0:
            return {'status': 'unknown', 'gap': 0}

        gap = abs(current - target)
        gap_percentage = (gap / target * 100) if target != 0 else 0

        if gap_percentage <= 5:
            status = 'compliant'
        elif gap_percentage <= 15:
            status = 'at_risk'
        else:
            status = 'non_compliant'

        return {
            'status': status,
            'gap': gap,
            'gap_percentage': gap_percentage
        }

    def get_kpi_risk_level(self, kpi_id: str) -> str:
        """Get risk level for specific KPI"""
        kpi = self.kpis.get(kpi_id, {})
        status = self._assess_kpi_compliance(kpi)

        if status['status'] == 'compliant':
            return 'low'
        elif status['status'] == 'at_risk':
            return 'medium'
        else:
            return 'high'

    def flag_violations(self) -> List[Dict]:
        """Flag regulatory violations"""
        violations = []

        for kpi_id, kpi in self.kpis.items():
            if self.get_kpi_risk_level(kpi_id) == 'high':
                violations.append({
                    'kpi_id': kpi_id,
                    'kpi_name': kpi.get('name', ''),
                    'owner': kpi.get('kpi_owner', ''),
                    'category': kpi.get('category', ''),
                    'current': kpi.get('current_value'),
                    'target': kpi.get('target')
                })

        return violations
