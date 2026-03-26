from typing import Any, Dict, List


class DecisionEngine:
    """
    Convert simulation results into actionable decisions
    """

    def __init__(self, kpis: Dict):
        self.kpis = kpis

    def generate_decision(self, simulation_result: Dict) -> Dict[str, Any]:
        """
        Generate decision support from simulation
        """
        affected_kpis = simulation_result['affected_kpis']

        # Identify drivers (most impactful KPIs)
        drivers = sorted(
            affected_kpis,
            key=lambda x: abs(x['change']),
            reverse=True
        )[:3]

        # Generate recommendations
        recommendations = self._generate_recommendations(drivers)

        # Calculate priority
        priority = self._calculate_priority(drivers)

        # Expected outcomes
        expected_outcomes = self._project_outcomes(affected_kpis)

        return {
            'drivers': drivers,
            'recommendations': recommendations,
            'priority': priority,
            'expected_outcomes': expected_outcomes
        }

    def _generate_recommendations(self, drivers: List[Dict]) -> List[Dict]:
        """Generate actionable recommendations"""
        recommendations = []

        for driver in drivers:
            kpi_id = driver['kpi_id']
            kpi = self.kpis.get(kpi_id, {})
            direction = driver['direction']

            # Get KPI owner and category
            owner = kpi.get('kpi_owner', 'N/A')
            category = kpi.get('category', 'N/A')

            recommendation = {
                'kpi_id': kpi_id,
                'kpi_name': kpi.get('name', ''),
                'action': self._suggest_action(kpi, direction),
                'owner': owner,
                'category': category,
                'impact_magnitude': abs(driver['change']),
                'expected_improvement': driver['change']
            }

            recommendations.append(recommendation)

        return recommendations

    def _suggest_action(self, kpi: Dict, direction: str) -> str:
        """Suggest specific action based on KPI and direction"""
        category = kpi.get('category', '')

        if direction == 'increase' and 'negative' in kpi.get('name', '').lower():
            return f"Implement corrective measures to reduce {category} risk"
        elif direction == 'decrease' and 'positive' in kpi.get('name', '').lower():
            return f"Enhance {category} practices and protocols"
        else:
            return f"Review and optimize {category} operations"

    def _calculate_priority(self, drivers: List[Dict]) -> str:
        """Calculate overall priority"""
        avg_confidence = sum(d['confidence'] for d in drivers) / len(drivers) if drivers else 0
        avg_impact = sum(abs(d['change']) for d in drivers) / len(drivers) if drivers else 0

        if avg_confidence > 0.7 and avg_impact > 10:
            return 'high'
        elif avg_confidence > 0.5 or avg_impact > 5:
            return 'medium'
        else:
            return 'low'

    def _project_outcomes(self, affected_kpis: List[Dict]) -> List[Dict]:
        """Project expected outcomes"""
        outcomes = []

        for kpi_info in affected_kpis[:5]:  # Top 5 affected
            kpi_id = kpi_info['kpi_id']
            kpi = self.kpis.get(kpi_id, {})
            target = kpi.get('target', 'N/A')

            outcome = {
                'kpi_id': kpi_id,
                'expected_change': kpi_info['change'],
                'target_value': target,
                'confidence': kpi_info['confidence']
            }

            outcomes.append(outcome)

        return outcomes
