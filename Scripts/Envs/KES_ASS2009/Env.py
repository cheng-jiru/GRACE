from Scripts.Envs.KES_ASS2009.meta.Learner import LearnerGroup, Learner
from Scripts.Envs.KES_ASS2009.meta.Scorer import KESScorer
from Scripts.Envs.meta import *
from Scripts.Envs.spaces import ListSpace
import numpy as np
import json
import math

from utils.Reward import episode_reward
from utils.agent_utils import get_graph_embeddings, get_kt_model
import time
import torch
import os
import sys
import random
import logging

current_dir = os.path.dirname(os.path.abspath(__file__))
logger = logging.getLogger("ASSEnv")

project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))

kc_map_path = os.path.join(project_root, "data/ass/new_knowledge_component.json")
kc_2_exercise_map_path = os.path.join(project_root, "data/ass/knowledge_to_question_sorted.json")
model_path = os.path.join(project_root, "run/ass_dropout0.1/best_model.pt")
dataRec_path = os.path.join(project_root, "data/ass/converted_sequences_with_kc.jsonl")

if project_root not in sys.path:
    sys.path.append(project_root)


class ASSEnv(Env):
    def __init__(self, seed=None):
        super(ASSEnv, self).__init__()

        self.scorer = KESScorer(kc_2_exercise_map_path)
        self._learner = None
        self.random_state = np.random.RandomState(seed)
        self.concept_graph_embeddings, self.exercise_graph_embeddings = get_graph_embeddings('ass')
        self.num_concept = 123
        self.num_exercise = 17621
        self.max_concept = 4
        with open(kc_map_path, "r") as f:
            kc_map = json.load(f)

        self.kc_map = kc_map
        with open(kc_2_exercise_map_path, "r") as f:
            kc_2_exercise_map = json.load(f)
        self.kc_2_exercise_map = kc_2_exercise_map
        self.item_list = list(range(1, 17621))
        self.concept_list = list(range(1, 123))
        self.exercise_item_base = [
            Item(item_id=i, knowledge=kc_map[str(i)]) for i in self.item_list if str(i) in kc_map
        ]
        self.exercise_action_space = ListSpace(self.item_list, seed=seed)

        self.action_space = ListSpace(self.concept_list, seed=seed)
        # KTnet
        self.Ktagent = get_kt_model(model_path=model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dataRec_path = "converted_sequences_with_kc.jsonl"
        # learners
        self.learners = LearnerGroup(dataRec_path, seed=seed)
        self._learner = None
        self._initial_score = None

    @property
    def parameters(self) -> dict:
        return {
            "action_space": self.action_space
        }

    def learn_and_test(self, learner: Learner, practice_id):

        concept_related = self.kc_map[str(practice_id)]
        learner.learn(practice_id, score=0, related_knowledge=concept_related)
        practice_score, probs = self.update_learner_state()
        learner.update_learn(practice_score)
        return practice_score, probs

    def _exam(self, learner: Learner, detailed=False, reduce="sum") -> (dict, int, float):

        state = learner.state
        knowledge_response = {}  # dict
        logs = learner.profile['logs']
        init_log_len = learner.profile['initial_log_len']
        for test_item in learner.target:
            knowledge_response[test_item] = [test_item, self.scorer.response_concept_function(state, test_item, logs,
                                                                                              init_log_len=init_log_len)]
        if detailed:
            return_thing = knowledge_response
        elif reduce == "sum":
            return_thing = np.sum([v for _, v in knowledge_response.values()])  # np.sum   []:list   knowledge_response
        elif reduce in {"mean", "ave"}:
            return_thing = np.average([v for _, v in knowledge_response.values()])
        else:
            raise TypeError("unknown reduce type %s" % reduce)  # unknown reduce type
        return return_thing

    def update_learner_state(self):
        logs = self._learner.profile['logs']
        init_len = self._learner.profile['init_len']
        input_data = self.generate_sequence_demo(logs, max_skills=self.max_concept)

        state_tensor = torch.tensor(self._learner._state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs, update_state, practice_sore = self.Ktagent.test_single_student(input_data, h=state_tensor,
                                                                              init_len=init_len)

        self._learner._state = update_state.squeeze(0).tolist()
        self._learner.profile['init_len'] += 1
        return practice_sore, probs

    def init_learner_state(self):
        logs = self._learner.profile['logs']
        input_data = self.generate_sequence_demo(logs, max_skills=self.max_concept)
        _, init_state, _ = self.Ktagent.test_single_student(input_data)
        self._learner._state = init_state.squeeze(0).tolist()
        return self._learner._state

    def begin_episode(self, *args, **kwargs):
        self._learner = next(self.learners)
        init_state = self.init_learner_state()
        self._initial_score = self._exam(self._learner)  # learner initial_score
        while self._initial_score >= len(self._learner.target):
            self._learner = next(self.learners)  # learner（learning target、state、knowledge_structure）
            init_state = self.init_learner_state()
            self._initial_score = self._exam(self._learner)  # learner initial_score
        return self._learner.profile, self._exam(self._learner, detailed=True), init_state, self._initial_score

    def end_episode(self, *args, **kwargs):
        observation = self._exam(self._learner, detailed=True)
        initial_score, self._initial_score = self._initial_score, None
        final_score = self._exam(self._learner)
        reward = episode_reward(initial_score, final_score, len(self._learner.target))
        info = {"initial_score": initial_score, "final_score": final_score}
        done = final_score == len(self._learner.target)
        return observation, reward, done, info

    def reset(self):
        self._learner = None

    def step_p(self, practice_item_id, logger, *args, **kwargs):

        prev_state = self._learner.state.copy()
        observation, probs = self.learn_and_test(self._learner, practice_item_id)
        next_state = self._learner.state
        init_log_len = self._learner.profile["initial_log_len"]
        current_targets = kwargs.get("current_targets")
        reward, done_list, item_kcs = self.get_practice_reward_and_done(practice_item_id, observation, prev_state,
                                                                        next_state,
                                                                        current_targets, logger,
                                                                        init_log_len=init_log_len)
        final_score = self._exam(self._learner)
        return next_state, reward, len(done_list) != 0, observation, done_list, item_kcs, probs, final_score

    def step_l(self, initial_score, logger, *args, **kwargs):

        has_coverage_reward = False
        final_score = self._exam(self._learner)
        observation = self._exam(self._learner, detailed=True)
        done = final_score == len(self._learner.target)
        last_reward = episode_reward(initial_score, final_score, len(self._learner.target))
        if done:
            reward = last_reward
        else:
            reward = 0.0

        if "coverage_reward" in kwargs:
            if kwargs["coverage_reward"] > 0:
                has_coverage_reward = True
            coverage_reward = kwargs["coverage_reward"] * 0.1
            reward += coverage_reward
        if "selected_kcs_qids" in kwargs:
            if has_coverage_reward:
                selected_kcs = kwargs["selected_kcs_qids"]
                compute_cooccurrence_reward = self.compute_cooccurrence_reward(selected_kcs, scale=0.1)
                reward += compute_cooccurrence_reward

        return reward, done, final_score, last_reward, observation

    def compute_cooccurrence_reward(self, selected_kcs, scale=0.1):
        selected_set = set(selected_kcs)
        max_common = 0
        if len(selected_set) < 4:
            return 0.0
        for qid, q_kcs in self.kc_map.items():
            inter_size = len(selected_set & set(q_kcs))
            max_common = max(max_common, inter_size)
        if max_common < 2:
            return 0.0
        return (max_common / len(selected_set)) * scale

    def get_practice_reward_and_done(self, practice_item_id, score, prev_state, next_state, current_targets, logger,
                                     alpha=0.5, beta=0.1, **kwargs):
        learner_logs = self._learner.profile['logs']
        reward = 0.0
        done_list = []
        mastery_threshold = 0.6
        state_delta_reward = 0.0
        wrong_penalty = 0.1

        item_kcs = self.kc_map[str(practice_item_id)]

        if score != 1:
            reward -= wrong_penalty

            return reward, done_list, item_kcs
        relevant_kcs = set(item_kcs) & set(current_targets)

        # ----- 1. State Reward -----
        for kc in item_kcs:
            if kc in current_targets:
                delta = max(0, next_state[kc] - prev_state[kc])
            else:
                delta = 0
            state_delta_reward += delta
        reward += state_delta_reward
        init_log_len = kwargs["init_log_len"] if "init_log_len" in kwargs else 0
        # ----- 2. Done -----
        for kc in relevant_kcs:

            if next_state[kc] >= mastery_threshold:
                done_list.append(kc)

            elif self.scorer.response_concept_function(next_state, kc, learner_logs, init_log_len=init_log_len):
                done_list.append(kc)

        done_list = list(set(done_list))
        # ----- 3. Reward -----
        matched = set(item_kcs) & set(current_targets)

        matched_count = len(matched)
        if len(current_targets) > 0:
            coverage_ratio = matched_count / len(current_targets)
        else:
            coverage_ratio = 0.0

        if matched_count <= 1:
            coverage_score = coverage_ratio * 0.5
        else:
            coverage_score = coverage_ratio * (1 + 0.7 * (matched_count - 1))
        coverage_reward = alpha * coverage_score

        reward += coverage_reward
        done_list = list(set(done_list))
        return reward, done_list, item_kcs

    def generate_sequence_demo(self,
                               logs: list,
                               max_skills: int = 4,
                               ):

        X = []

        for problem_id, answer, skills in logs:
            skills = skills[:max_skills] + [0] * (max_skills - len(skills))

            mask = [1 if s != 0 else 0 for s in skills]

            x0 = torch.tensor(0., dtype=torch.float32)
            x1 = torch.tensor(0., dtype=torch.float32)
            x2 = torch.tensor([skills])
            x3 = torch.tensor(0., dtype=torch.float32)
            x4 = torch.tensor([[answer]], dtype=torch.float32)
            x5 = torch.tensor([mask], dtype=torch.float32)
            x6 = torch.tensor([problem_id])
            x7 = torch.tensor(0., dtype=torch.float32)
            X.append([x0, x1, x2, x3, x4, x5, x6, x7])

        return X

    def get_candidate_exercises(self, recommended_concepts, done_question):
        candidates = []
        for k_id in recommended_concepts:
            if str(k_id) in self.kc_2_exercise_map:
                for item in self.kc_2_exercise_map[str(k_id)]:
                    if item not in done_question:
                        candidates.append(item)
        candidates = list(set(candidates))
        if not candidates:
            return None, []
        return random.choice(candidates), candidates

    def get_concept_embeddings(self, concept_ids, G=None):

        emb = self.concept_graph_embeddings[concept_ids]  # [num_ids, d]

        emb_avg = emb.mean(axis=0).astype(np.float32)
        if G is not None:
            emb = np.concatenate([G, emb_avg], axis=0)
            return emb
        return emb_avg
