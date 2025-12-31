import json
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..', '..'))

kc_2_exercise_map_path = os.path.join(project_root, "data/ass/knowledge_to_question_sorted.json")
with open(kc_2_exercise_map_path, "r") as f:
    kc_2_exercise_map = json.load(f)


class ChainTracker:
    def __init__(self, chains, kc_with_questions=kc_2_exercise_map):
        if kc_with_questions is not None:
            # Pre-processing: remove knowledge components that do not have associated questions.
            new_chains = []
            for chain in chains:

                filtered = [c for c in chain if str(int(c)) in kc_with_questions]
                if filtered:  # If the entire chain has no questions, discard it.
                    new_chains.append(filtered)
            self.chains = new_chains
        else:
            self.chains = chains
        self.pointers = [0 for _ in chains]  # One pointer for each chain.


    def get_all_chain_actions(self, max_depth=4):
        """
        Return up to max_depth knowledge components starting from the current pointer position for each chain.
        The result is a flattened set.
        """
        actions = set()
        for i, p in enumerate(self.pointers):
            if p < len(self.chains[i]):
                end = min(len(self.chains[i]), p + max_depth)
                actions.update(self.chains[i][p:end])
        actions = list(actions)
        return actions

    def update_with_mastery(self, learner_state, is_mastered_fn, learner_logs, done_concept_list, init_log_len,is_begin=False,):
        """
        Update the pointer of each chain based on done_concept_list and is_mastered_fn.
        """
        done_set = set(done_concept_list)
        mastered_list = []
        for i, chain in enumerate(self.chains):
            p = self.pointers[i]
            # Quickly skip completed chains.
            if p >= len(chain):
                continue
            while p < len(chain):
                concept = chain[p]

                if concept in done_set:
                    if is_begin:
                        break
                    else:
                        # Encountered a node in done_concept_list -> move pointer forward by one, break current chain loop.
                        self.pointers[i] = p + 1
                        break
                else:
                    # Use is_mastered_fn to determine mastery.
                    mastered = is_mastered_fn(learner_state, concept, learner_logs,init_log_len=init_log_len)
                    if mastered:
                        p += 1
                        self.pointers[i] = p
                        mastered_list.append(concept)
                    else:
                        # Not mastered -> stop.
                        break
        if not is_begin:
            return list(set(mastered_list))
        if is_begin:
            to_return = []
            for i, chain in enumerate(self.chains):
                p = self.pointers[i]
                if p < len(chain):
                    to_return.extend(chain[p:])  # All knowledge components after the pointer.
            return list(set(to_return))