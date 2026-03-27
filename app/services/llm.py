import json
from typing import Any, Dict

import requests


class LlmExplainer:
    """Ollama-only layer for intent extraction and explanation over structured outputs."""

    def __init__(self, ollama_url: str = 'http://ollama-mobius-sales.mobiusdtaas.ai/'):
        self.ollama_url = ollama_url
        self.model = 'llama2'

    def explain_simulation(self, context: Dict[str, Any]) -> str:
        return self._call_ollama(self._build_explain_prompt('simulation', context))

    def explain_decision(self, context: Dict[str, Any]) -> str:
        return self._call_ollama(self._build_explain_prompt('decision', context))

    def explain_governance(self, context: Dict[str, Any]) -> str:
        return self._call_ollama(self._build_explain_prompt('governance', context))

    def extract_scenario_intent(self, query: str, kpi_catalog: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        catalog_snapshot = [
            {
                'kpi_id': kpi_id,
                'name': data.get('name', ''),
                'kpi_type': data.get('kpi_type', 'unknown'),
                'system_group': data.get('system_group', 'unknown'),
            }
            for kpi_id, data in list(kpi_catalog.items())[:300]
        ]

        prompt = (
            'Convert user scenario text into structured KPI deltas.\n'
            'Return JSON ONLY with keys: relevant_kpis (array), suggested_changes (object).\n'
            'Do not invent KPI IDs not present in catalog.\n\n'
            f"Scenario: {query}\n\n"
            f"KPI_CATALOG: {json.dumps(catalog_snapshot)}"
        )

        raw = self._call_ollama(prompt)
        parsed = self._safe_json_parse(raw)
        if not isinstance(parsed, dict):
            return {'relevant_kpis': [], 'suggested_changes': {}}

        return {
            'relevant_kpis': parsed.get('relevant_kpis', []) if isinstance(parsed.get('relevant_kpis', []), list) else [],
            'suggested_changes': parsed.get('suggested_changes', {}) if isinstance(parsed.get('suggested_changes', {}), dict) else {},
        }

    def explain_scenario(self, payload: Dict[str, Any]) -> str:
        prompt = (
            'You are a causal scenario explainer. Use only provided structured outputs.\n'
            'Explain: what is happening, why (causal chain), what to do, expected outcome.\n\n'
            f"INPUT_JSON:\n{json.dumps(payload, indent=2)}"
        )
        return self._call_ollama(prompt)

    def _build_explain_prompt(self, explanation_type: str, context: Dict[str, Any]) -> str:
        payload = {
            'type': explanation_type,
            'kpi_id': context.get('kpi_id', ''),
            'affected_kpis': context.get('affected_kpis', []),
            'root_causes': context.get('root_causes', []),
            'recommended_actions': context.get('recommended_actions', []),
        }

        return (
            'You are a causal KPI explainer. Do NOT infer new logic or KPI relationships.\n\n'
            f"INPUT_JSON:\n{json.dumps(payload, indent=2)}\n\n"
            'Provide:\n'
            '1) What changed.\n'
            '2) Why it changed based on causal paths/root causes.\n'
            '3) What action to take.\n'
            '4) Expected outcome.\n'
            'Max 180 words.'
        )

    def _safe_json_parse(self, text: str) -> Any:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    return {}
            return {}

    def _call_ollama(self, prompt: str) -> str:
        try:
            response = requests.post(
                f'{self.ollama_url}api/generate',
                json={
                    'model': self.model,
                    'prompt': prompt,
                    'stream': False,
                    'temperature': 0.2,
                },
                headers={'Content-Type': 'application/json'},
                timeout=45,
            )
            if response.status_code == 200:
                return response.json().get('response', 'Unable to generate explanation')
            return f'Error calling Ollama: {response.status_code}'
        except Exception as exc:
            return f'Error: {exc}'
