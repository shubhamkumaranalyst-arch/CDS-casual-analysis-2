import json
from typing import Any, Dict, List

import pandas as pd


class KpiLoader:
    """
    Load and normalize KPIs from JSON and Excel files
    """

    def __init__(self):
        self.kpis = []

    def load_json(self, file_path: str) -> List[Dict[str, Any]]:
        """Load KPIs from JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list):
            return self._normalize_kpis(data)
        else:
            return self._normalize_kpis([data])

    def load_excel(self, file_path: str, sheet_name: str = 0) -> List[Dict[str, Any]]:
        """Load KPIs from Excel file"""
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        return self._normalize_kpis(df.to_dict(orient='records'))

    def _normalize_kpis(self, raw_kpis: List[Dict]) -> List[Dict[str, Any]]:
        """
        Normalize KPIs to unified schema
        """
        normalized = []

        for kpi in raw_kpis:
            # Handle both client_kpis.json and jawda_kpis.json formats
            normalized_kpi = {
                'kpi_id': kpi.get('kpi_number') or kpi.get('KPI Number') or str(len(normalized) + 1),
                'name': kpi.get('kpi_description_title') or kpi.get('KPI Description') or '',
                'type': kpi.get('kpi_type') or kpi.get('Indicator Type') or 'unknown',
                'category': kpi.get('domain') or kpi.get('Domain') or kpi.get('selection_criteria', ['General'])[0],
                'numerator': kpi.get('numerator') or kpi.get('Numerator') or '',
                'denominator': kpi.get('denominator') or kpi.get('Denominator') or '',
                'current_value': None,
                'target': kpi.get('target') or kpi.get('desired_direction'),
                'monthly_data': kpi.get('monthly_data_aggregation') or [],
                'quarterly_performance': kpi.get('quarterly_performance') or [],
                'kpi_owner': kpi.get('kpi_owner') or '',
                'metadata': {
                    'inclusions': kpi.get('numerator_inclusions') or [],
                    'exclusions': kpi.get('numerator_exclusions') or [],
                    'reporting_frequency': kpi.get('Reporting Frequency', 'Quarterly')
                }
            }

            # Extract current value from monthly/quarterly data
            if normalized_kpi['monthly_data']:
                latest = normalized_kpi['monthly_data'][-1]
                normalized_kpi['current_value'] = latest.get('indicator_rate') or latest.get('numerator')

            normalized.append(normalized_kpi)

        self.kpis = normalized
        return normalized

    def get_kpi_by_id(self, kpi_id: str) -> Dict:
        """Get single KPI by ID"""
        for kpi in self.kpis:
            if kpi['kpi_id'] == kpi_id:
                return kpi
        return None

    def get_all_kpis(self) -> List[Dict]:
        """Get all KPIs"""
        return self.kpis
