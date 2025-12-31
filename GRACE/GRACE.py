
import subprocess
import logging
from AC import ActorCritic, Data_E
from PPO import PPO, Data_C
import gym
import networkx as nx
import torch
import tqdm
import numpy as np
import matplotlib.pyplot as plt
import sys
import json
from Scripts.Envs.KES_DBE_KT22.Env import DKEEnv
from Scripts.Envs.KES_ASS2009.Env import ASSEnv
from Scripts.Envs.KSS.Env import KSSEnv
# from Scripts.Envs.KSS_V2.Env import KSS2Env as KSSEnv
import sys
import os
import random
from datetime import datetime

# Add project root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
# Default extra to avoid errors
default_extra = {"episode": 0, "step": 0}


# ----------------- logger Configuration -----------------
def get_logger(timestamp,cls_name, name="train_logger"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)


    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | Episode %(episode)d | Step %(step)d | %(message)s',
        datefmt="%Y-%m-%d %H:%M:%S"
    )


    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)


    log_filename = f"{cls_name}_train_log_{timestamp}.txt"
    fh = logging.FileHandler(log_filename, mode='w', encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def train(env, C_agent, E_agent, max_episode_num, batch_size, print_every=50, mode="rl_mc", h_mode="normal"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name=env.__class__.__name__
    logger = get_logger(timestamp,cls_name=env_name)
    logger.info(
        f"{max_episode_num} epochs,mode is {mode}",
        extra={"episode": 0, "step": 0})
    C_max_steps = 50
    C_rewards = []
    all_logs_episode_C = []
    all_logs_episode_E = []
    all_logs_episode = []  # Structured logs, one object per episode
    for episode in tqdm.tqdm(range(max_episode_num), desc="Apisode"):
        env.reset()
        logs_episode_C = []
        logs_episode_E = []
        episode_log = {"episode": episode, "C_steps": [], "E_steps": []}
        init_profile, init_target_state, init_state, init_score = env.begin_episode()
        logger.info(f"Learner object id: {id(env._learner)}", extra={"episode": episode, "step": 0})
        init_score = init_score.copy()
        target = list(init_profile["target"])
        init_log_len=init_profile["initial_log_len"]
        target_length = len(target)
        num_concept = env.num_concept + 1
        G = np.zeros(num_concept, dtype=np.float32)
        C = np.zeros(num_concept, dtype=np.float32)
        for kc in target:
            G[kc] = 1.0
        if h_mode == "embed":
            G = env.get_concept_embeddings(target, G=G)
        if h_mode == "state":
            for kc in target:
                C[kc] = init_target_state[kc][1]  # Get knowledge concept mastery level
        # Dynamic target
        dynamic_target = G
        logs_episode_C.append({"learning targets": target})
        logger.info(f"Learning targets: {target}", extra={"episode": episode, "step": 0})
        init_logs = init_profile["logs"]
        logger.info(f"init_logs:{init_logs}", extra={"episode": episode, "step": 0})
        target_add = env._learner._chain_tracker.update_with_mastery(
            init_state,
            lambda state, concept, learner_logs, init_log_len: env.scorer.response_concept_function(
                state, concept, learner_logs, init_log_len=init_log_len
            ),
            init_logs, target,init_log_len, is_begin=True
        )
        target = list(set(target) | set(target_add))
        logger.info(f"complete_target:{target}", extra={"episode": episode, "step": 0})
        init_ques = []
        init_ans = []
        init_concept = []
        for log in init_logs:
            init_ques.append(int(log[0]))
            init_ans.append(int(log[1]))
            init_concept.append(log[2])
        logs_episode_C.append({"length of initial logs": init_profile["init_len"]})
        logs_episode_C.append({"init knowledge state": init_state})
        C_state = init_state
        E_state = init_state
        concept_master_status = C
        c_steps = 0
        l_knows = []
        while True:
            c_steps += 1
            learner = env._learner
            learner_logs = learner.profile["logs"]
            if mode == "rl_mc_chain":
                available_actions = learner._chain_tracker.get_all_chain_actions()
                available_actions = list(set(target) & set(available_actions))
            elif mode =="rl_single_chain":
                available_actions = learner._chain_tracker.get_all_chain_actions()
                available_actions = list(set(target) & set(available_actions))
            elif mode == "rl_single":
                available_actions = target
            else:
                available_actions = target
            if h_mode == "state":
                G = np.concatenate([G, concept_master_status], axis=0)
            if h_mode == "dynamic":
                knows, _ = C_agent.take_action_by(C_state, available_actions, dynamic_target, mode=mode)
            else:
                knows, _ = C_agent.take_action_by(C_state, available_actions, G, mode=mode)
            logger.debug(
                f"C-agent step {c_steps} recommends knowledge {knows} | available actions {available_actions}| target {target}",
                extra={"episode": episode, "step": c_steps})
            l_knows.append(knows)
            e_steps = 0
            e_step_reward = 0
            logs_know_E = []
            logs_know_E.append("learning step {} study {} ".format(c_steps, knows))


            tolerance = 20
            # Knowledge concepts to be completed in the current batch
            remaining_knows = set(knows)
            # New: Record all knowledge concepts completed in this round
            total_done_kcs = set()
            done_question = []
            # New: Record the number of times each question is wrong
            question_wrong_counts = {}

            for i in tqdm.tqdm(range(int(tolerance)), desc="E-agent"):
                e_steps += 1
                practice = np.zeros(num_concept, dtype=np.float32)
                for concept in knows:
                    practice[concept] = 1.0
                if h_mode == "embed":
                    practice = env.get_concept_embeddings(knows, G=practice)
                ques, candidates = E_agent.take_action(knows, E_state, practice, done_question=done_question)  # Select question
                logger.debug(
                    f"E-agent practice step {e_steps}, question {ques},candidates{candidates}",
                    extra={"episode": episode, "step": c_steps})
                if ques is None:
                    logger.debug(
                        f"E-agent practice step {e_steps}, question {ques}, no available question to practice.",
                        extra={"episode": episode, "step": c_steps})
                    break
                next_E_state, e_reward, done, observation, done_list, item_kcs, probs, final_score = env.step_p(ques,
                                                                                                                logger,
                                                                                                                current_targets=knows)
                if observation:
                    done_question.append(ques)
                else:
                    question_wrong_counts[ques] = question_wrong_counts.get(ques, 0) + 1
                    if question_wrong_counts[ques] >= 2:
                        logger.info(
                            f"Question {ques} has been answered incorrectly {question_wrong_counts[ques]} times, skipping further practice.",
                            extra={"episode": episode, "step": c_steps})
                        done_question.append(ques)
                logger.debug(
                    f"E-agent practice step {e_steps}, question {ques},include_kcs{item_kcs}, reward {e_reward}, done {done}, done_list {done_list},observation {observation},probs{probs}",
                    extra={"episode": episode, "step": c_steps})
                # E-agent structured log
                episode_log["E_steps"].append({
                    "C_step": c_steps,
                    "E_step": e_steps,
                    "recommended_knowledge": knows,
                    "candidate_questions": candidates,
                    "recommended_question": ques,
                    "reward": e_reward,
                    "done": done,
                    "done_list": done_list,
                    "state_before": E_state,
                    "state_after": next_E_state,
                    "init_score": init_score,
                    "final_score": final_score,
                })
                e_step_reward += e_reward
                E_agent.store_transition(
                    Data_E(np.concatenate([np.array(E_state), practice], axis=0), int(ques), e_reward,
                           np.concatenate([np.array(next_E_state), practice], axis=0), done))

                E_state = next_E_state
                logs_episode_E.append(
                    "learn after step {} question {} on know {} state {}".format(i, ques, knows, E_state))

                if done:
                    print(f"Done!{e_steps},complete concepts {done_list}")
                    for done_know in done_list:
                        if done_know in target:
                            target.remove(done_know)
                        if done_know in remaining_knows:
                            remaining_knows.remove(done_know)
                    if mode == "rl_mc_chain" or mode == "rl_single_chain":
                        mastered_concepts = learner._chain_tracker.update_with_mastery(
                            next_E_state,
                            lambda state, concept, learner_logs,init_log_len: env.scorer.response_concept_function(state, concept,
                                                                                                      learner_logs,init_log_len=init_log_len),
                            learner_logs, done_list,init_log_len)  # Update chain state
                        for concept in mastered_concepts:
                            if concept in target:
                                target.remove(concept)
                                logger.info(f"E_agent Done!{e_steps},chain compete concept {concept},taget left {target}",
                                            extra={"episode": episode, "step": c_steps})
                        # total_done_kcs.update(mastered_concepts)
                    # ✅ Update global completion set
                    total_done_kcs.update(done_list)

                    logger.info(f"E_agent Done!{e_steps},complete concepts {done_list},taget left {target}",
                                extra={"episode": episode, "step": c_steps})
                    if len(remaining_knows) < len(knows):
                        break
            logs_episode_E.append("tolerance is {}, practice {} times".format(tolerance, e_steps))
            if E_agent.memory_counter >= batch_size:
                logger.info(f"E_agent learning...", extra={"episode": episode, "step": c_steps})
                E_agent.learn()

            matched_count = len(total_done_kcs & set(knows))
            if matched_count <= 1:
                coverage_reward = 0.0
            else:
                coverage_ratio = matched_count / len(knows)
                raw_score = coverage_ratio * (1 + 0.7 * (matched_count - 1))
                max_raw = 1 + 0.7 * (4 - 1)
                coverage_reward = raw_score / max_raw  # Normalization, ensure <= 1

            l_reward, done, final_score, last_reward, final_observation = env.step_l(init_score,
                                                                                     logger,coverage_reward=coverage_reward,selected_kcs_qids=knows)  # last_reward是如果本次是最后一次,那这就是这个学生最后的增长奖励

            next_dynamic_target = np.zeros(num_concept, dtype=np.float32)
            for kc in target:
                next_dynamic_target[kc] = 1.0  # Update dynamic target
            next_C_state = E_state
            if len(knows) < 4:
                # Insufficient length -> Pad with 0
                knows = knows + [0] * (4 - len(knows))
            logger.debug(
                f"C-agent step {c_steps}end recommends knowledge {knows} |target left{target}| available actions {available_actions}| reward {l_reward} | done {done}|init_score {init_score}|final_score {final_score}|total_score{target_length}",
                extra={"episode": episode, "step": c_steps})
            if h_mode == "dynamic":
                C_agent.store_transition(
                    Data_C(np.concatenate([np.array(C_state), dynamic_target], axis=0), knows, l_reward,
                           np.concatenate([np.array(next_C_state), next_dynamic_target], axis=0), done))
            else:
                C_agent.store_transition(
                    Data_C(np.concatenate([np.array(C_state), G], axis=0), knows, l_reward,
                           np.concatenate([np.array(next_C_state), G], axis=0), done))

            # C-agent structured log
            episode_log["C_steps"].append({
                "step": c_steps,
                "recommended_knowledge": knows,
                "reward": l_reward,
                "done": done,
                "state_before": C_state,
                "state_after": next_C_state,
                "init_score": init_score,
                "final_score": final_score,
                "total_score": target_length
            })
            if done:
                print("Learning success!" + "{}".format(c_steps))
                logger.info(f"Learning success at step {c_steps}", extra={"episode": episode, "step": c_steps})
                break

            if len(target) == 0:
                logger.info(f"All target concepts mastered at step {c_steps}",
                            extra={"episode": episode, "step": c_steps})
                C_agent.memory.update_last_reward(last_reward)
                episode_log["C_steps"].pop()  # Remove the last step log because the reward was unknown at that time
                episode_log["C_steps"].append({
                    "step": c_steps,
                    "recommended_knowledge": knows,
                    "reward": last_reward,
                    "done": done,
                    "state_before": C_state,
                    "state_after": next_C_state,
                    "init_score": init_score,
                    "final_score": final_score,
                    "total_score": target_length
                })
                break
            if c_steps >= C_max_steps:
                logs_episode_C.append("Learning Max steps!" + "{}".format(c_steps))
                logger.info(f"Reached max learning steps {C_max_steps}", extra={"episode": episode, "step": c_steps})
                C_agent.memory.update_last_reward(last_reward)
                episode_log["C_steps"].pop()
                episode_log["C_steps"].append({
                    "step": c_steps,
                    "recommended_knowledge": knows,
                    "reward": last_reward,
                    "done": done,
                    "state_before": C_state,
                    "state_after": next_C_state,
                    "init_score": init_score,
                    "final_score": final_score,
                    "total_score": target_length
                })
                break
            dynamic_target = next_dynamic_target
            C_state = next_C_state
            all_logs_episode_E.append(logs_episode_E)
        if C_agent.memory_counter >= batch_size:
            logger.info(f"C_agent learning...", extra={"episode": episode, "step": c_steps})
            C_agent.learn_mul_action()
        observation, l_reward, done, info = env.end_episode()
        logger.info(f"C_agent:final_observation{observation}|final_reward{l_reward}",
                    extra={"episode": episode, "step": c_steps})
        C_rewards.append(l_reward)
        logs_episode_C.append("learned knowledges: ".format(l_knows))
        logs_episode_C.append(init_ans)

        all_logs_episode_C.append(logs_episode_C)
        all_logs_episode.append(episode_log)

        if (episode + 1) % print_every == 0:
            l_actor_last = C_agent.actor_loss_history[-1] if C_agent.actor_loss_history else 0
            l_critic_last = C_agent.critic_loss_history[-1] if C_agent.critic_loss_history else 0
            e_actor_last = E_agent.actor_loss_history[-1] if E_agent.actor_loss_history else 0
            e_critic_last = E_agent.critic_loss_history[-1] if E_agent.critic_loss_history else 0
            print(f"[Episode {episode + 1}] C-agent Actor: {l_actor_last:.6f}, Critic: {l_critic_last:.6f}")
            print(f"[Episode {episode + 1}] E-agent Actor: {e_actor_last:.6f}, Critic: {e_critic_last:.6f}")

    C_agent.plot_loss(window=1)

    save_logs(all_logs_episode_C, all_logs_episode_E, all_logs_episode, max_episode_num, convert_to_builtin_type,
              timestamp)
    logger.info(f"All logs saved after {max_episode_num} episodes.", extra=default_extra)
    # ------------------- Plot dual agent curves after training ends -------------------
    plt.figure(figsize=(12, 6))
    window = 50
    C_actor_smooth = np.convolve(C_agent.actor_loss_history, np.ones(window) / window, mode='valid')
    C_critic_smooth = np.convolve(C_agent.critic_loss_history, np.ones(window) / window, mode='valid')
    E_actor_smooth = np.convolve(E_agent.actor_loss_history, np.ones(window) / window, mode='valid')
    E_critic_smooth = np.convolve(E_agent.critic_loss_history, np.ones(window) / window, mode='valid')

    plt.plot(C_actor_smooth, label="C-agent Actor")
    plt.plot(C_critic_smooth, label="C-agent Critic")
    plt.plot(E_actor_smooth, label="E-agent Actor")
    plt.plot(E_critic_smooth, label="E-agent Critic")
    plt.xlabel("Training Step / Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Dual Agent Loss History (Smoothed)")
    plt.show()
    logger.info(f"{np.sum(C_rewards) / len(C_rewards)},C_rewards:{C_rewards},C_rewards_len:{len(C_rewards)}",
                extra=default_extra)
    return C_rewards


def save_logs(all_logs_episode_C, all_logs_episode_E, all_logs_episode, epoch, convert_to_builtin_type, timestamp):

    file_l = f"{timestamp}_l_test_l_e_reward_0.6_42_{epoch}.json"
    file_p = f"{timestamp}_e_test_l_e_reward_0.6_42_{epoch}.json"
    file_all = f"{timestamp}_episode_test_l_e_reward_0.6_42_{epoch}.json"

    with open(file_l, "w") as f:
        json.dump(all_logs_episode_C, f, indent=2, default=convert_to_builtin_type)

    with open(file_p, "w") as f:
        json.dump(all_logs_episode_E, f, indent=2, default=convert_to_builtin_type)

    with open(file_all, "w") as f:
        json.dump(all_logs_episode, f, indent=2, default=convert_to_builtin_type)


def convert_to_builtin_type(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    else:
        raise TypeError(f"Type {type(obj)} not serializable")


def train_random(env, max_episode_num, mode="rl_mc"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name=env.__class__.__name__
    logger = get_logger(timestamp,cls_name=env_name)
    logger.info(f"mode is {mode}",
                extra={"episode": 0, "step": 0})
    C_max_steps = 20
    C_rewards = []
    all_logs_episode_C = []
    all_logs_episode_E = []
    all_logs_episode = []
    for episode in tqdm.tqdm(range(max_episode_num), desc="Apisode"):
        env.reset()
        logs_episode_C = []
        logs_episode_E = []
        episode_log = {"episode": episode, "C_steps": [], "E_steps": []}
        init_profile, _, init_state, init_score = env.begin_episode()
        logger.info(f"Learner object id: {id(env._learner)}", extra={"episode": episode, "step": 0})

        init_score = init_score.copy()
        target = list(init_profile["target"])
        target_length = len(target)
        num_concept = env.num_concept + 1
        init_log_len=init_profile["initial_log_len"]
        G = np.zeros(num_concept, dtype=np.float32)
        for kc in target:
            G[kc] = 1.0
        logs_episode_C.append({"learning targets": target})
        logger.info(f"Learning targets: {target}", extra={"episode": episode, "step": 0})
        init_logs = init_profile["logs"]
        logger.info(f"init_logs:{init_logs}", extra={"episode": episode, "step": 0})

        target_add = env._learner._chain_tracker.update_with_mastery(
            init_state,
            lambda state, concept, learner_logs, init_log_len: env.scorer.response_concept_function(
                state, concept, learner_logs, init_log_len=init_log_len
            ),
            init_logs, target, init_log_len, is_begin=True)
        target = list(set(target) | set(target_add))
        init_ques = []
        init_ans = []
        init_concept = []
        for log in init_logs:
            init_ques.append(int(log[0]))
            init_ans.append(int(log[1]))
            init_concept.append(log[2])
        logs_episode_C.append({"length of initial logs": init_profile["init_len"]})
        logs_episode_C.append({"init knowledge state": init_state})
        C_state = init_state
        E_state = init_state
        c_steps = 0
        l_knows = []
        while True:
            c_steps += 1
            learner = env._learner
            learner_logs = learner.profile["logs"]

            if mode=="rl_mc_chain":
                available_actions = learner._chain_tracker.get_all_chain_actions()

                available_actions = list(set(target) & set(available_actions))
            else:
                available_actions = target
            if mode =="rl_single":
                k=1
            else:
                k = min(4, len(available_actions))
            knows = random.sample(available_actions, k)
            logger.debug(f"C-agent step {c_steps} recommends knowledge {knows} | available actions {available_actions}",
                         extra={"episode": episode, "step": c_steps})
            l_knows.append(knows)
            e_steps = 0
            e_step_reward = 0
            logs_know_E = []
            logs_know_E.append("learning step {} study {} ".format(c_steps, knows))

            tolerance = 20

            remaining_knows = set(knows)
            done_question = []
            question_wrong_counts = {}
            for i in tqdm.tqdm(range(int(tolerance)), desc="E-agent"):
                e_steps += 1
                ques, candidates = env.get_candidate_exercises(knows, done_question)
                logger.debug(
                    f"E-agent practice step {e_steps}, question {ques},candidates{candidates}",
                    extra={"episode": episode, "step": c_steps})
                print(f"practice step {e_steps},candidates{candidates} question {ques}")
                if ques is None:
                    print("No available question to practice.")
                    break
                next_E_state, e_reward, done, observation, done_list, item_kcs, probs, final_score = env.step_p(ques,
                                                                                                                logger,
                                                                                                                current_targets=knows)
                if observation:
                    done_question.append(ques)
                else:
                    question_wrong_counts[ques] = question_wrong_counts.get(ques, 0) + 1
                    if question_wrong_counts[ques] >= 2:
                        logger.info(
                            f"Question {ques} has been answered incorrectly {question_wrong_counts[ques]} times, skipping further practice.",
                            extra={"episode": episode, "step": c_steps})
                        done_question.append(ques)
                logger.debug(
                    f"E-agent practice step {e_steps}, question {ques},include_kcs{item_kcs}, reward {e_reward}, done {done}, done_list {done_list},observation {observation},probs{probs}",
                    extra={"episode": episode, "step": c_steps})
                episode_log["E_steps"].append({
                    "C_step": c_steps,
                    "E_step": e_steps,
                    "recommended_knowledge": knows,
                    "candidate_questions": candidates,
                    "recommended_question": ques,
                    "reward": e_reward,
                    "done": done,
                    "done_list": done_list,
                    "state_before": E_state,
                    "state_after": next_E_state,
                    "init_score": init_score,
                    "final_score": final_score,
                })
                E_state = next_E_state
                logs_episode_E.append(
                    "learn after step {} question {} on know {} state {}".format(i, ques, knows, E_state))

                if done:
                    print(f"Done!{e_steps},complete concepts {done_list}")
                    for done_know in done_list:
                        if done_know in target:
                            target.remove(done_know)
                        if done_know in remaining_knows:
                            remaining_knows.remove(done_know)
                    if mode == "rl_mc_chain":
                        mastered_concepts = learner._chain_tracker.update_with_mastery(
                            next_E_state,
                            lambda state, concept, learner_logs, init_log_len: env.scorer.response_concept_function(
                                state, concept,
                                learner_logs, init_log_len=init_log_len),
                            learner_logs, done_list, init_log_len)  # 更新链状态
                        for concept in mastered_concepts:
                            if concept in target:
                                target.remove(concept)
                                logger.info(f"E_agent Done!{e_steps},chain compete concept {concept},taget left {target}",
                                            extra={"episode": episode, "step": c_steps})
                    if len(remaining_knows) < len(knows):
                        break
            logs_episode_E.append("tolerance is {}, practice {} times".format(tolerance, e_steps))
            l_reward, done, final_score, last_reward,observation = env.step_l(init_score,logger)
            next_C_state = E_state
            if len(knows) < 4:
                knows = knows + [0] * (4 - len(knows))
            logger.debug(
                f"C-agent step {c_steps}end recommends knowledge {knows} |target{target}| available actions {available_actions}| reward {l_reward} | done {done}|init_score {init_score}|final_score {final_score}|total_score{target_length}",
                extra={"episode": episode, "step": c_steps})
            episode_log["C_steps"].append({
                "step": c_steps,
                "recommended_knowledge": knows,
                "reward": l_reward,
                "done": done,
                "state_before": C_state,
                "state_after": next_C_state,
                "init_score": init_score,
                "final_score": final_score,
                "total_score": target_length
            })
            if done:
                print("Learning success!" + "{}".format(c_steps))
                logger.info(f"Learning success at step {c_steps}", extra={"episode": episode, "step": c_steps})
                break
            if len(target) == 0:
                logger.info(f"All target concepts mastered at step {c_steps}",
                            extra={"episode": episode, "step": c_steps})
                episode_log["C_steps"].pop()
                episode_log["C_steps"].append({
                    "step": c_steps,
                    "recommended_knowledge": knows,
                    "reward": last_reward,
                    "done": done,
                    "state_before": C_state,
                    "state_after": next_C_state,
                    "init_score": init_score,
                    "final_score": final_score,
                    "total_score": target_length
                })
                break
            if c_steps >= C_max_steps:
                logs_episode_C.append("Learning Max steps!" + "{}".format(c_steps))
                logger.info(f"Reached max learning steps {C_max_steps}", extra={"episode": episode, "step": c_steps})
                episode_log["C_steps"].pop()
                episode_log["C_steps"].append({
                    "step": c_steps,
                    "recommended_knowledge": knows,
                    "reward": last_reward,
                    "done": done,
                    "state_before": C_state,
                    "state_after": next_C_state,
                    "init_score": init_score,
                    "final_score": final_score,
                    "total_score": target_length
                })
                break
            C_state = next_C_state
            all_logs_episode_E.append(logs_episode_E)
        observation, l_reward, done, info = env.end_episode()
        logger.info(f"C_agent:final_observation{observation}|final_reward{l_reward}",
                    extra={"episode": episode, "step": c_steps})
        C_rewards.append(l_reward)
        logs_episode_C.append("learned knowledges: ".format(l_knows))
        logs_episode_C.append(init_ans)

        all_logs_episode_C.append(logs_episode_C)
        all_logs_episode.append(episode_log)

    save_logs(all_logs_episode_C, all_logs_episode_E, all_logs_episode, max_episode_num, convert_to_builtin_type,
              timestamp)
    logger.info(f"All logs saved after {max_episode_num} episodes.", extra={"episode": -1, "step": -1})
    return C_rewards

def get_free_gpu():
    result = subprocess.check_output(
        "nvidia-smi --query-gpu=memory.used --format=csv,nounits,noheader",
        shell=True
    )
    memory_used = [int(x) for x in result.decode().strip().split("\n")]
    gpu_id = memory_used.index(min(memory_used))
    return gpu_id


if __name__ == '__main__':
    # env = DKEEnv(seed=42)
    # env = ASSEnv(seed=42)
    # env =KSSEnv(seed=42)
    env = KSSEnv(seed=42)
    h_mode = "normal"
    if h_mode == "normal":
        state_dim = (env.num_concept + 1) * 2
    elif h_mode == "dynamic":
        state_dim = (env.num_concept + 1) * 2
    else:
        state_dim = (env.num_concept + 1) * 3
    # ASS
    # l_action_dim = 124
    # e_action_dim = 17621

    # DBE-KT22
    # l_action_dim = 99
    # e_action_dim = 213

    #KES
    l_action_dim = 31
    e_action_dim = 381

    hidden_dim = 128
    actor_lr = 0.001
    critic_lr = 0.001
    gamma = 0.98

    lmbda = 0.95
    epochs = 10
    eps = 0.2

    max_episode_num = 1000
    batch_size = 128

    gpu_id = get_free_gpu()

    device = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    C_agent = PPO(state_dim, hidden_dim, l_action_dim, actor_lr, critic_lr,
                  lmbda, epochs, eps, gamma, device, batch_size)

    E_agent = ActorCritic(state_dim, hidden_dim, e_action_dim, actor_lr,
                          critic_lr, gamma, env.kc_2_exercise_map, device, batch_size, env.num_concept)

    # rewards = train(env, C_agent, E_agent, max_episode_num, batch_size, mode="rl_single_chain", h_mode=h_mode)
    rewards = train(env, C_agent, E_agent, max_episode_num, batch_size, mode="rl_single", h_mode=h_mode)
    # rewards = train_random(env, C_agent, E_agent, max_episode_num, batch_size, mode="rl_mc_chain")
    print(np.sum(rewards) / len(rewards))

    plt.plot(rewards)
    plt.show()
