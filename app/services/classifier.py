from typing import Any, Dict, List


class KpiClassifier:
    """Rule-based KPI classifier with domain system grouping."""

    SYSTEM_KEYWORDS = {
        'medication_safety': [
            'medication', 'antimicrobial', 'antibiotic', 'drug', 'dose',
            'prescribing', 'pharmacy', 'reconciliation', 'transfusion'
        ],
        'infection_control': [
            'infection', 'clabsi', 'cauti', 'ssi', 'vae', 'sepsis', 'hand hygiene',
            'mdro', 'isolation', 'steril', 'disinfection'
        ],
        'surgical': [
            'surgery', 'operative', 'procedure', 'post-op', 'anesthesia',
            'incision', 'theatre', 'or '
        ],
        'nursing_care': [
            'nursing', 'falls', 'pressure ulcer', 'catheter care', 'assessment',
            'vital', 'bedside', 'care bundle'
        ],
        'system_load': [
            'occupancy', 'inpatient days', 'patient load', 'throughput', 'wait',
            'length of stay', 'census', 'admissions', 'discharges', 'encounters'
        ],
    }

    def __init__(self):
        self.keywords = {
            'process': [
                'compliance', 'reconciliation', 'documented', 'assessment',
                'monitoring', 'screening', 'evaluation', 'time', 'door',
                'wait', 'appointment', 'registration', 'checked', 'verified',
                'percentage', 'rate of', 'proportion', 'bundle'
            ],
            'outcome': [
                'rate', 'infection', 'error', 'mortality', 'morbidity',
                'complication', 'readmission', 'falls', 'sepsis', 'injury',
                'pneumonia', 'utis', 'clabsi', 'cauti', 'vae', 'ssi',
                'death', 'adverse', 'reaction', 'transfusion', 'survival',
                'per 1000', 'per 100', 'incidence'
            ],
            'exposure': [
                'days', 'volume', 'encounters', 'ventilator', 'central line',
                'catheter', 'patient', 'inpatient', 'census', 'bed',
                'visits', 'admissions', 'discharges', 'procedures',
                'denominator', 'total number', 'utilization'
            ],
            'confounder': [
                'patient load', 'inpatient days', 'acuity', 'severity',
                'case mix', 'demographics', 'age', 'comorbidity',
                'baseline', 'pre-existing', 'risk factors', 'occupancy',
                'utilization', 'staffing', 'workload'
            ],
        }

    def classify(self, kpi: Dict[str, Any]) -> Dict[str, Any]:
        """Classify a single KPI by type and system."""
        full_text = (
            f"{kpi.get('name', '')} "
            f"{kpi.get('numerator', '')} "
            f"{kpi.get('denominator', '')} "
            f"{kpi.get('category', '')}"
        ).lower()

        scores = {
            category: sum(1 for keyword in keywords if keyword in full_text)
            for category, keywords in self.keywords.items()
        }

        if max(scores.values(), default=0) == 0:
            classification = 'unknown'
            confidence = 0.0
        else:
            classification = max(scores, key=scores.get)
            total = sum(scores.values())
            confidence = scores[classification] / total if total > 0 else 0.0

        kpi['kpi_type'] = classification
        kpi['classification_confidence'] = min(confidence, 1.0)
        kpi['system_group'] = self._infer_system_group(full_text)
        kpi['is_confounder'] = classification == 'confounder' or kpi['system_group'] == 'system_load'
        return kpi

    def _infer_system_group(self, full_text: str) -> str:
        system_scores = {
            system: sum(1 for keyword in keywords if keyword in full_text)
            for system, keywords in self.SYSTEM_KEYWORDS.items()
        }
        best_system, best_score = max(system_scores.items(), key=lambda item: item[1])
        return best_system if best_score > 0 else 'nursing_care'

    def batch_classify(self, kpis: List[Dict]) -> List[Dict]:
        """Classify multiple KPIs."""
        return [self.classify(kpi) for kpi in kpis]
