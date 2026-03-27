import json
from typing import Any, Dict

import requests


class LlmExplainer:
    """Ollama-only explanation layer with structured causal prompts."""

    def __init__(self, ollama_url: str = "http://ollama-mobius-sales.mobiusdtaas.ai/"):
        self.ollama_url = ollama_url
        self.model = "llama2"

    def explain_simulation(self, context: Dict[str, Any]) -> str:
        prompt = self._build_structured_prompt('simulation', context)
        return self._call_ollama(prompt)

    def explain_decision(self, context: Dict[str, Any]) -> str:
        prompt = self._build_structured_prompt('decision', context)
        return self._call_ollama(prompt)

    def explain_governance(self, context: Dict[str, Any]) -> str:
        prompt = self._build_structured_prompt('governance', context)
        return self._call_ollama(prompt)

    def _build_structured_prompt(self, mode: str, context: Dict[str, Any]) -> str:
        payload = {
            'kpi': context.get('kpi', {}),
            'causal_paths': context.get('causal_paths', []),
            'decision': context.get('decision', {}),
            'governance': context.get('governance', {}),
            'simulation': context.get('simulation', {}),
            'mode': mode,
        }

        return (
            'You are a clinical causal intelligence assistant. '\
            'Use only the structured data below and provide explicit causal reasoning.\n\n'
            f"INPUT(JSON):\n{json.dumps(payload, indent=2)}\n\n"
            'Explain in this order:\n'
            '1) Why the KPI trend is changing.\n'
            '2) Root causes with strongest evidence from causal paths.\n'
            '3) Concrete process actions and ownership.\n'
            '4) Expected outcome if actions are executed.\n'
            '5) Governance/compliance implications and risks.\n\n'
            'Constraints: concise, factual, no hallucinated KPIs, max 220 words.'
        )

    def _call_ollama(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.ollama_url}api/generate",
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
            return f"Error calling Ollama: {response.status_code}"
        except Exception as exc:
            return f"Error: {exc}"
