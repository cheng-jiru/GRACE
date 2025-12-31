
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
import sys
import os
import random
from datetime import datetime

from Scripts.Envs.KSS.Env import KSSEnv

# Add project root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
# Default extra to avoid errors
default_extra = {"episode": 0, "step": 0}


# ----------------- logger Configuration -----------------
def get_logger(timestamp, cls_name, name="train_logger"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Avoid adding duplicate handlers
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | Episode %(episode)d | Step %(step)d | %(message)s',
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler - Create a new log file for each run
    log_filename = f"{cls_name}_train_log_{timestamp}.txt"
    fh = logging.FileHandler(log_filename, mode='w', encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def train(env, L_agent, P_agent, max_episode_num, batch_size, print_every=50, mode="rl_mc", h_mode="normal"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name = env.__class__.__name__
    logger = get_logger(timestamp, cls_name=env_name)
    logger.info(
        f"L_agent reward is normal reward, dataset is KSS, using AC baseline. Upper layer randomly selects a knowledge concept, lower layer uses AC module to select questions. All wrong questions are not recommended again for the same student throughout the session, consistent with the original paper's mastery judgment, ignoring previous logs. Thresholds set to 0.5 and 20. {max_episode_num} epochs, target unchanged. No chain, mode is {mode}, restricted wrong questions from being pushed.",
        extra={"episode": 0, "step": 0})
    L_max_steps = 50
    L_rewards = []
    all_logs_episode_L = []
    all_logs_episode_P = []
    all_logs_episode = []  # Structured logs, one object per episode
    for episode in tqdm.tqdm(range(max_episode_num), desc="Apisode"):
        env.reset()
        logs_episode_L = []
        logs_episode_P = []
        episode_log = {"episode": episode, "L_steps": [], "P_steps": []}
        init_profile, init_target_state, init_state, init_score = env.begin_episode()
        logger.info(f"Learner object id: {id(env._learner)}", extra={"episode": episode, "step": 0})
        init_score = init_score.copy()
        target = list(init_profile["target"])
        init_log_len = init_profile["initial_log_len"]
        target_length = len(target)
        init_target = target.copy()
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
        logs_episode_L.append({"learning targets": target})
        logger.info(f"Learning targets: {target}", extra={"episode": episode, "step": 0})
        init_logs = init_profile["logs"]
        logger.info(f"init_logs:{init_logs}", extra={"episode": episode, "step": 0})
        # At this point, the chain actually needs to be updated
        target_add = env._learner._chain_tracker.update_with_mastery(
            init_state,
            lambda state, concept, learner_logs, init_log_len: env.scorer.response_concept_function(
                state, concept, learner_logs, init_log_len=init_log_len
            ),
            init_logs, target, init_log_len, is_begin=True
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
        logs_episode_L.append({"length of initial logs": init_profile["init_len"]})
        logs_episode_L.append({"init knowledge state": init_state})
        L_state = init_state
        P_state = init_state
        concept_master_status = C
        l_steps = 0
        l_knows = []
        done_question = []
        # Question wrong count statistics
        question_wrong_counts = {}
        while True:
            l_steps += 1
            learner = env._learner
            learner_logs = learner.profile["logs"]
            if mode == "rl_mc_chain":
                available_actions = learner._chain_tracker.get_all_chain_actions()
                # # # Take intersection to ensure recommended actions are within current targets
                available_actions = list(set(target) & set(available_actions))
            elif mode == "rl_single":
                available_actions = target
            else:
                available_actions = target
            print(f"Processed Available actions:{available_actions}")
            if h_mode == "state":
                # G should be the concatenation of G and concept_master_status
                G = np.concatenate([G, concept_master_status], axis=0)
            knows = random.sample(available_actions, 1)
            logger.debug(
                f"L-agent step {l_steps} recommends knowledge {knows} | available actions {available_actions}| target {target}",
                extra={"episode": episode, "step": l_steps})
            l_knows.append(knows)  # Add multiple recommended knowledge concepts
            p_steps = 0
            p_step_reward = 0
            logs_know_P = []
            logs_know_P.append("learning step {} study {} ".format(l_steps, knows))
            # Fix the number of practice questions first
            tolerance = 20
            # Knowledge concepts to be completed in the current batch
            remaining_knows = set(knows)
            # New: Record all knowledge concepts completed in this round
            total_done_kcs = set()
            central_node = None
            for i in tqdm.tqdm(range(int(tolerance)), desc="P-agent"):
                p_steps += 1
                practice = np.zeros(num_concept, dtype=np.float32)
                for concept in knows:
                    practice[concept] = 1.0
                if mode == "cseal":
                    ques, candidates = P_agent.take_action_cseal(knows, P_state, practice, done_question=done_question)  # Select question ID
                else:
                    ques, candidates = P_agent.take_action(knows, P_state, practice, done_question=done_question)  # Select question ID
                logger.debug(
                    f"P-agent practice step {p_steps}, question {ques},candidates{candidates}",
                    extra={"episode": episode, "step": l_steps})
                if ques is None:
                    logger.debug(
                        f"P-agent practice step {p_steps}, question {ques}, no available question to practice.",
                        extra={"episode": episode, "step": l_steps})
                    break
                next_P_state, p_reward, done, observation, done_list, item_kcs, probs, final_score = env.step_p(ques,
                                                                                                                logger,
                                                                                                                current_targets=knows)
                if observation:  # If the question was answered correctly, it should not be recommended again. Also, consider designing a limit for the number of times currently recommended questions are answered incorrectly. If wrong count exceeds 2, do not recommend again.
                    done_question.append(ques)
                else:
                    # pass
                    question_wrong_counts[ques] = question_wrong_counts.get(ques, 0) + 1
                    if question_wrong_counts[ques] >= 2:
                        logger.info(
                            f"Question {ques} has been answered incorrectly {question_wrong_counts[ques]} times, skipping further practice.",
                            extra={"episode": episode, "step": l_steps})
                        done_question.append(ques)
                logger.debug(
                    f"P-agent practice step {p_steps}, question {ques},include_kcs{item_kcs}, reward {p_reward}, done {done}, done_list {done_list},observation {observation},probs{probs}",
                    extra={"episode": episode, "step": l_steps})
                # P-agent structured log
                episode_log["P_steps"].append({
                    "L_step": l_steps,
                    "P_step": p_steps,
                    "recommended_knowledge": knows,
                    "candidate_questions": candidates,
                    "recommended_question": ques,
                    "reward": p_reward,
                    "done": done,
                    "done_list": done_list,
                    "state_before": P_state,
                    "state_after": next_P_state,
                    "init_score": init_score,
                    "final_score": final_score,
                })
                p_step_reward += p_reward
                P_agent.store_transition(
                    Data_E(np.concatenate([np.array(P_state), practice], axis=0), int(ques), p_reward,
                           np.concatenate([np.array(next_P_state), practice], axis=0), done))

                P_state = next_P_state
                logs_episode_P.append(
                    "learn after step {} question {} on know {} state {}".format(i, ques, knows, P_state))

                if done:
                    print(f"Done!{p_steps},complete concepts {done_list}")
                    for done_know in done_list:
                        if done_know in target:
                            target.remove(done_know)
                        if done_know in remaining_knows:
                            remaining_knows.remove(done_know)  # Remove from this batch of targets
                    if mode == "rl_mc_chain":
                        mastered_concepts = learner._chain_tracker.update_with_mastery(
                            next_P_state,
                            lambda state, concept, learner_logs, init_log_len: env.scorer.response_concept_function(state, concept,
                                                                                                      learner_logs, init_log_len=init_log_len),
                            learner_logs, done_list, init_log_len)  # Update chain state
                        for concept in mastered_concepts:
                            if concept in target:
                                target.remove(concept)
                                logger.info(f"P_agent Done!{p_steps},chain compete concept {concept},taget left {target}",
                                            extra={"episode": episode, "step": l_steps})
                        # total_done_kcs.update(mastered_concepts)
                    # ✅ Update global completion set
                    total_done_kcs.update(done_list)

                    logger.info(f"P_agent Done!{p_steps},complete concepts {done_list},taget left {target}",
                                extra={"episode": episode, "step": l_steps})
                    if len(remaining_knows) < len(knows):
                        break
            logs_episode_P.append("tolerance is {}, practice {} times".format(tolerance, p_steps))
            if P_agent.memory_counter >= batch_size:
                logger.info(f"P_agent learning...", extra={"episode": episode, "step": l_steps})
                P_agent.learn()

            efficiency_score = len(total_done_kcs) / (p_steps * len(total_done_kcs)) if p_steps * len(
                total_done_kcs) > 0 else 0
            matched_count = len(total_done_kcs & set(knows))
            if matched_count <= 1:
                coverage_reward = 0.0
            else:
                coverage_ratio = matched_count / len(knows)
                raw_score = coverage_ratio * (1 + 0.7 * (matched_count - 1))

                # Calculate max value (when matched_count=4)
                max_raw = 1 + 0.7 * (4 - 1)
                coverage_reward = raw_score / max_raw  # Normalization, ensure <= 1
            l_reward, done, final_score, last_reward, final_observation = env.step_l(init_score,
                                                                                     logger,)  # last_reward is the final growth reward for this student if this is the last step

            next_dynamic_target = np.zeros(num_concept, dtype=np.float32)
            for kc in target:
                next_dynamic_target[kc] = 1.0  # Update dynamic target
            next_L_state = P_state
            if len(knows) < 4:
                # Insufficient length -> Pad with 0
                knows = knows + [0] * (4 - len(knows))
            logger.debug(
                f"L-agent step {l_steps}end recommends knowledge {knows} |target left{target}| available actions {available_actions}| reward {l_reward} | done {done}|init_score {init_score}|final_score {final_score}|total_score{target_length}",
                extra={"episode": episode, "step": l_steps})
            if h_mode == "dynamic":
                L_agent.store_transition(
                    Data_C(np.concatenate([np.array(L_state), dynamic_target], axis=0), knows, l_reward,
                           np.concatenate([np.array(next_L_state), next_dynamic_target], axis=0), done))
            else:
                L_agent.store_transition(
                    Data_C(np.concatenate([np.array(L_state), G], axis=0), knows, l_reward,
                           np.concatenate([np.array(next_L_state), G], axis=0), done))

            # L-agent structured log
            episode_log["L_steps"].append({
                "step": l_steps,
                "recommended_knowledge": knows,
                "reward": l_reward,
                "done": done,
                "state_before": L_state,
                "state_after": next_L_state,
                "init_score": init_score,
                "final_score": final_score,
                "total_score": target_length
            })
            if done:
                # This indicates learning is complete
                print("Learning success!" + "{}".format(l_steps))
                logger.info(f"Learning success at step {l_steps}", extra={"episode": episode, "step": l_steps})
                break
            if len(target) == 0:
                logger.info(f"All target concepts mastered at step {l_steps}",
                            extra={"episode": episode, "step": l_steps})
                L_agent.memory.update_last_reward(last_reward)
                episode_log["L_steps"].pop()  # Remove the last step log because the reward was unknown at that time
                episode_log["L_steps"].append({
                    "step": l_steps,
                    "recommended_knowledge": knows,
                    "reward": last_reward,
                    "done": done,
                    "state_before": L_state,
                    "state_after": next_L_state,
                    "init_score": init_score,
                    "final_score": final_score,
                    "total_score": target_length
                })
                break
            if l_steps >= L_max_steps:
                logs_episode_L.append("Learning Max steps!" + "{}".format(l_steps))
                logger.info(f"Reached max learning steps {L_max_steps}", extra={"episode": episode, "step": l_steps})
                L_agent.memory.update_last_reward(last_reward)
                episode_log["L_steps"].pop()  # Remove the last step log because the reward was unknown at that time
                episode_log["L_steps"].append({
                    "step": l_steps,
                    "recommended_knowledge": knows,
                    "reward": last_reward,
                    "done": done,
                    "state_before": L_state,
                    "state_after": next_L_state,
                    "init_score": init_score,
                    "final_score": final_score,
                    "total_score": target_length
                })
                break
            dynamic_target = next_dynamic_target
            L_state = next_L_state
            all_logs_episode_P.append(logs_episode_P)
        if L_agent.memory_counter >= batch_size:
            logger.info(f"L_agent learning...", extra={"episode": episode, "step": l_steps})
            L_agent.learn_mul_action()
        observation, l_reward, done, info = env.end_episode()
        logger.info(f"L_agent:final_observation{observation}|final_reward{l_reward}",
                    extra={"episode": episode, "step": l_steps})
        L_rewards.append(l_reward)
        logs_episode_L.append("learned knowledges: ".format(l_knows))
        logs_episode_L.append(init_ans)

        all_logs_episode_L.append(logs_episode_L)
        all_logs_episode.append(episode_log)
        # Print loss every print_every episodes
        if (episode + 1) % print_every == 0:
            l_actor_last = L_agent.actor_loss_history[-1] if L_agent.actor_loss_history else 0
            l_critic_last = L_agent.critic_loss_history[-1] if L_agent.critic_loss_history else 0
            p_actor_last = P_agent.actor_loss_history[-1] if P_agent.actor_loss_history else 0
            p_critic_last = P_agent.critic_loss_history[-1] if P_agent.critic_loss_history else 0
            print(f"[Episode {episode + 1}] L-agent Actor: {l_actor_last:.6f}, Critic: {l_critic_last:.6f}")
            print(f"[Episode {episode + 1}] P-agent Actor: {p_actor_last:.6f}, Critic: {p_critic_last:.6f}")

    L_agent.plot_loss(window=1)

    save_logs(all_logs_episode_L, all_logs_episode_P, all_logs_episode, max_episode_num, convert_to_builtin_type,
              timestamp)
    logger.info(f"All logs saved after {max_episode_num} episodes.", extra=default_extra)
    # ------------------- Plot dual agent curves after training ends -------------------
    plt.figure(figsize=(12, 6))
    window = 50
    L_actor_smooth = np.convolve(L_agent.actor_loss_history, np.ones(window) / window, mode='valid')
    L_critic_smooth = np.convolve(L_agent.critic_loss_history, np.ones(window) / window, mode='valid')
    P_actor_smooth = np.convolve(P_agent.actor_loss_history, np.ones(window) / window, mode='valid')
    P_critic_smooth = np.convolve(P_agent.critic_loss_history, np.ones(window) / window, mode='valid')

    plt.plot(L_actor_smooth, label="L-agent Actor")
    plt.plot(L_critic_smooth, label="L-agent Critic")
    plt.plot(P_actor_smooth, label="P-agent Actor")
    plt.plot(P_critic_smooth, label="P-agent Critic")
    plt.xlabel("Training Step / Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Dual Agent Loss History (Smoothed)")
    plt.show()
    logger.info(f"{np.sum(L_rewards) / len(L_rewards)},L_rewards:{L_rewards},L_rewards_len:{len(L_rewards)}",
                extra=default_extra)
    return L_rewards


def save_logs(all_logs_episode_L, all_logs_episode_P, all_logs_episode, epoch, convert_to_builtin_type, timestamp):
    """Save log files, filenames change according to epoch"""
    file_l = f"{timestamp}_l_test_l_p_reward_0.6_42_{epoch}.json"
    file_p = f"{timestamp}_p_test_l_p_reward_0.6_42_{epoch}.json"
    file_all = f"{timestamp}_episode_test_l_p_reward_0.6_42_{epoch}.json"

    with open(file_l, "w") as f:
        json.dump(all_logs_episode_L, f, indent=2, default=convert_to_builtin_type)

    with open(file_p, "w") as f:
        json.dump(all_logs_episode_P, f, indent=2, default=convert_to_builtin_type)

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
    env = KSSEnv(seed=42)
    h_mode = "normal"
    if h_mode == "normal":
        state_dim = (env.num_concept + 1) * 2
    else:
        state_dim = (env.num_concept + 1) * 3
    # Needs modification, this should be dimension
    # l_action_dim = 124
    # p_action_dim = 17621

    # l_action_dim = 99
    # p_action_dim = 213
    l_action_dim = 31
    p_action_dim = 381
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
    # Print which card device is using
    print(f"Using device: {device}")
    L_agent = PPO(state_dim, hidden_dim, l_action_dim, actor_lr, critic_lr,
                  lmbda, epochs, eps, gamma, device, batch_size)

    P_agent = ActorCritic(state_dim, hidden_dim, p_action_dim, actor_lr,
                          critic_lr, gamma, env.kc_2_exercise_map, device, batch_size, env.num_concept)


    rewards = train(env, L_agent, P_agent, max_episode_num, batch_size, mode="ac", h_mode=h_mode)
    # rewards = train(env, L_agent, P_agent, max_episode_num, batch_size, mode="cseal", h_mode=h_mode)
    print(np.sum(rewards) / len(rewards))

    plt.plot(rewards)
    plt.show()