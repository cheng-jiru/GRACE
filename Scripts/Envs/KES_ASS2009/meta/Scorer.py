"""
@File: Scorer.py
"""
import random
from Scripts.Envs.meta import TraitScorer
import json


class KESScorer(TraitScorer):
    def __init__(self, kc_2_exercise_map_path):
        super().__init__()
        with open(kc_2_exercise_map_path, "r", encoding="utf-8") as f:
            self.kc_2_exercise_map = json.load(f)

    def response_concept_function(self, user_trait, item_trait, user_trait_logs, N=3, state_threshold=0.6, *args,
                                  **kwargs):

        exercise_list = self.kc_2_exercise_map.get(str(item_trait), [])
        required_consecutive = min(N, len(exercise_list))
        state_val = user_trait[item_trait]
        if state_val >= state_threshold:
            return 1

        if "init_log_len" in kwargs:
            init_log_len = kwargs["init_log_len"]
            user_trait_logs = user_trait_logs[init_log_len:]
        relevant_logs = [log for log in user_trait_logs if item_trait in log[2]]
        recent_logs = relevant_logs[-required_consecutive:] if relevant_logs else []
        if recent_logs and all(log[1] == 1 for log in recent_logs):
            return 1

        if len(relevant_logs) >= 2:
            if (sum(log[1] for log in relevant_logs) / len(relevant_logs)) >= 0.8:
                return 1
        return 0


