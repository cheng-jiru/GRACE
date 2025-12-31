"""
@File: Learner.py
"""
import json
import copy
import os
import numpy as np
from Scripts.Envs.meta import MetaLearner, MetaInfinityLearnerGroup
from utils.graph import build_learning_chains_best_cover, build_graph, get_all_paths_to_targets
from Scripts.Envs.KES_ASS2009.meta.ChainTracker import ChainTracker

__all__ = ["Learner", "LearnerGroup"]
# Absolute path of the current file
file_path = os.path.abspath(__file__)

# Directory of the current file
dir_path = os.path.dirname(file_path)


class Learner(MetaLearner):
    def __init__(self,
                 initial_log,
                 learning_target: set,
                 _id=None,
                 seed=None):
        super(Learner, self).__init__(user_id=_id)

        # Learning target
        self._target = learning_target
        self._logs = initial_log
        self._state = []  # Mastery state vector, maintained and updated in external reinforcement learning
        self.random_state = np.random.RandomState(seed)
        self.init_len = len(initial_log)
        # Initial length of logs, needs to be recorded and not modified afterwards
        self.initial_log_len = len(initial_log)
        # ===== Add chain structure recommendation module =====
        concept_graph = build_graph()
        # self._chains = build_learning_chains_best_cover(concept_graph, learning_target)
        self._chains = get_all_paths_to_targets(concept_graph, learning_target)
        self._chain_tracker = ChainTracker(self._chains)

    def update_logs(self, logs):
        self._logs = logs

    @property
    def profile(self):
        return {
            "id": self.id,
            "logs": self._logs,
            "target": self.target,
            "chains": self._chains,
            "init_len": self.init_len,
            "initial_log_len": self.initial_log_len
        }

    def learn(self, learning_item, score=None, related_knowledge=[]):
        self._logs.append([learning_item, score, related_knowledge])
        self.init_len += 1 # Initial log length increases by 1 for each item learned, so it only needs to be used once per KT.

    def update_learn(self, score):
        self._logs[-1][1] = score


    @property
    def state(self):
        return self._state

    def response(self, test_item) -> ...:
        """
        Here test_item should be the ID of the knowledge component
        """
        return self._state[test_item]

    @property
    def target(self):
        return self._target


class LearnerGroup(MetaInfinityLearnerGroup):
    def __init__(self, dataRec_path, seed=None):
        super(LearnerGroup, self).__init__()
        self.data_path = os.path.join(dir_path, "../meta_data", dataRec_path)
        self.random_state = np.random.RandomState(seed)
        with open(self.data_path, 'r', encoding="utf-8") as f:
            self.datatxt = f.readlines()
    def __next__(self):
        session = [[0, 0, [0]]]
        learning_targets = set()
        while len({log[0] for log in session}) < 20:
            index = self.random_state.randint(len(self.datatxt))
            session = json.loads(self.datatxt[index])
            learning_targets = {kc
                                for i, step in enumerate(session)
                                if i >= int(0.7 * len(session))
                                for kc in step[2]
                                }
        # Original initial length 60%
        init_len = int(len(session) * 0.6)

        # Random offset +/- 2 steps, ensuring no out of bounds
        offset = self.random_state.randint(-2, 3)
        start = max(0, offset)
        end = min(len(session), start + init_len)

        initial_log = copy.deepcopy(session[start:end])

        return Learner(
            initial_log=initial_log,
            learning_target=learning_targets,
        )