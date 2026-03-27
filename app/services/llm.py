import json
from typing import Any, Dict

import requests


class LlmExplainer:
    """Ollama-only explanation layer. Explains structured engine outputs only."""

    def __init__(self, ollama_url: str = 'http://ollama-mobius-sales.mobiusdtaas.ai/'):
        self.ollama_url = ollama_url
        self.model = 'llama2'

    def explain_simulation(self, context: Dict[str, Any]) -> str:
        return self._call_ollama(self._build_prompt('simulation', context))

    def explain_decision(self, context: Dict[str, Any]) -> str:
        return self._call_ollama(self._build_prompt('decision', context))

    def explain_governance(self, context: Dict[str, Any]) -> str:
        return self._call_ollama(self._build_prompt('governance', context))

    def _build_prompt(self, explanation_type: str, context: Dict[str, Any]) -> str:
        payload = {
            'type': explanation_type,
            'kpi_id': context.get('kpi_id', ''),
            'affected_kpis': context.get('affected_kpis', []),
            'root_causes': context.get('root_causes', []),
            'recommended_actions': context.get('recommended_actions', []),
        }

        return (
            'You are a causal KPI explainer. Do NOT infer new logic or new KPIs. '
            'Only explain the provided structured outputs.\n\n'
            f"INPUT_JSON:\n{json.dumps(payload, indent=2)}\n\n"
            'Provide:\n'
            '1) What changed.\n'
            '2) Why it changed using explicit causal paths/root causes.\n'
            '3) What action should be taken.\n'
            '4) Expected outcome after action.\n'
            'Use concise operational language (max 180 words).'
        )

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
                timeout=30,
            )
            if response.status_code == 200:
                return response.json().get('response', 'Unable to generate explanation')
            return f'Error calling Ollama: {response.status_code}'
        except Exception as exc:
            return f'Error: {exc}'
