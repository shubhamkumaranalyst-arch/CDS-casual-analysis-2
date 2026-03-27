import json
from typing import Any, Dict, List

import pandas as pd


class KpiLoader:
    """Load and normalize KPIs from JSON and Excel files."""

    def __init__(self):
        self.kpis: List[Dict[str, Any]] = []

    def load_json(self, file_path: str) -> List[Dict[str, Any]]:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        payload = data if isinstance(data, list) else [data]
        return self._normalize_kpis(payload)

    def load_excel(self, file_path: str, sheet_name: str = 0) -> List[Dict[str, Any]]:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        return self._normalize_kpis(df.to_dict(orient='records'))

    def _normalize_kpis(self, raw_kpis: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []

        for kpi in raw_kpis:
            selection_criteria = kpi.get('selection_criteria') or ['General']
            if isinstance(selection_criteria, str):
                selection_criteria = [selection_criteria]

            normalized_kpi: Dict[str, Any] = {
                'kpi_id': str(kpi.get('kpi_number') or kpi.get('KPI Number') or len(normalized) + 1),
                'name': kpi.get('kpi_description_title') or kpi.get('KPI Description') or '',
                'description': kpi.get('kpi_description') or kpi.get('Description') or '',
                'type': kpi.get('kpi_type') or kpi.get('Indicator Type') or 'unknown',
                'category': kpi.get('domain') or kpi.get('Domain') or selection_criteria[0],
                'numerator': kpi.get('numerator') or kpi.get('Numerator') or '',
                'denominator': kpi.get('denominator') or kpi.get('Denominator') or '',
                'current_value': None,
                'target': kpi.get('target') or kpi.get('desired_direction') or 0,
                'monthly_data': kpi.get('monthly_data_aggregation') or [],
                'quarterly_performance': kpi.get('quarterly_performance') or [],
                'kpi_owner': kpi.get('kpi_owner') or kpi.get('KPI Owner') or '',
                'metadata': {
                    'inclusions': kpi.get('numerator_inclusions') or [],
                    'exclusions': kpi.get('numerator_exclusions') or [],
                    'reporting_frequency': kpi.get('Reporting Frequency', 'Quarterly'),
                },
            }

            if normalized_kpi['monthly_data']:
                latest = normalized_kpi['monthly_data'][-1]
                normalized_kpi['current_value'] = latest.get('indicator_rate') or latest.get('numerator')
            elif normalized_kpi['quarterly_performance']:
                latest_q = normalized_kpi['quarterly_performance'][-1]
                normalized_kpi['current_value'] = latest_q.get('indicator_rate') or latest_q.get('value')
            else:
                normalized_kpi['current_value'] = kpi.get('current_value') or kpi.get('Current Value') or 0

            normalized.append(normalized_kpi)

        self.kpis = normalized
        return normalized

    def get_kpi_by_id(self, kpi_id: str) -> Dict[str, Any] | None:
        for kpi in self.kpis:
            if kpi['kpi_id'] == kpi_id:
                return kpi
        return None

    def get_all_kpis(self) -> List[Dict[str, Any]]:
        return self.kpis
