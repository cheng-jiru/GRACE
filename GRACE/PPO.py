import math
import os.path

import gym
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import rl_utils
import random
import collections


class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=1)


class ValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class Data_C:
    def __init__(self, C_state, knows, c_reward, next_C_state, done):
        self.C_state = C_state
        self.knows = knows
        self.c_reward = c_reward
        self.next_C_state = next_C_state
        self.done = done
        self.knows_mask = [1] * len(knows) + [0] * max(0, 4 - len(knows))


class Memory:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def set(self, data):
        self.buffer.append(data)

    def get(self, batch_size, device):
        mini_batch = random.sample(self.buffer, batch_size)
        state = torch.tensor(
            np.array([data.C_state for data in mini_batch]),
            dtype=torch.float,
            device=device
        )
        actions = torch.tensor([data.knows for data in mini_batch], dtype=torch.long).to(device)
        action_masks = torch.tensor([data.knows_mask for data in mini_batch], dtype=torch.float).to(device)  # [B, K]
        reward = torch.tensor([data.c_reward for data in mini_batch], dtype=torch.float).to(device)
        next_state = torch.tensor(
            np.array([data.next_C_state for data in mini_batch]),
            dtype=torch.float,
            device=device
        )
        done = torch.tensor([data.done for data in mini_batch], dtype=torch.float).to(device)
        return state, actions, action_masks, reward, next_state, done

    def update_last_reward(self, reward):
        if len(self.buffer) > 0:
            last_data = self.buffer[-1]
            last_data.c_reward = reward




class PPO:
    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 lmbda, epochs, eps, gamma, device, batch_size):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr)
        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs
        self.eps = eps
        self.device = device

        self.tor_fc = torch.nn.Sequential(
            torch.nn.Linear(3, 10),
            torch.nn.ReLU(),
            torch.nn.Linear(10, 1)
        )

        self.sig = torch.nn.Sigmoid()

        self.memory_counter = 0
        self.memory = Memory(capacity=100000)

        self.batch_size = batch_size
        # Save loss history for plotting
        self.actor_loss_history = []
        self.critic_loss_history = []

    def store_transition(self, data):
        self.memory.set(data)
        self.memory_counter += 1

    def rasch_diff(self, state, p=0.5):
        state = state + np.log(p / (1 - p))  # Eq.(15), rasch model
        return state

    def take_action_by(self, state, candidates, G,mode="rl_mc"):
        # 1. Concatenate state and G
        if G is not None:
            if not isinstance(state, np.ndarray):
                state = np.array(state, dtype=np.float32)
            state_input = np.concatenate([state, G], axis=0)
        else:
            state_input = state
        state_tensor = torch.tensor(state_input, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.actor(state_tensor)
        candidate_probs = probs.gather(dim=1, index=torch.tensor(candidates, device=self.device).long().view(1, -1))
        candidate_probs = candidate_probs.view(-1).detach().cpu().numpy()
        candidate_probs = candidate_probs / candidate_probs.sum()  # Normalize to probability distribution

        # 3. Prevent NaN or all zeros
        candidate_probs = candidate_probs.astype(np.float64)
        total = candidate_probs.sum()
        if total == 0 or np.isnan(total):
            # Fallback to uniform distribution
            candidate_probs = np.ones_like(candidate_probs) / len(candidate_probs)
        else:
            candidate_probs = candidate_probs / total

        if mode == "rl_single" or mode == "rl_single_chain" :
            chosen_index = np.random.choice(len(candidates), size=1, replace=False, p=candidate_probs)
            actions = [candidates[chosen_index[0]]]
        else:
            k = min(len(candidates), 4)
            valid_indices = [i for i, p in enumerate(candidate_probs) if p > 0]
            valid_probs = np.array([candidate_probs[i] for i in valid_indices], dtype=np.float64)
            valid_probs /= valid_probs.sum()  # Normalize

            if len(valid_indices) == 0:
                # If all zeros, degenerate to uniform distribution
                chosen_indices = np.random.choice(len(candidates), size=k, replace=False)
            else:
                chosen_indices = np.random.choice(valid_indices, size=min(k, len(valid_indices)), replace=False,
                                                  p=valid_probs)

            actions = [candidates[i] for i in chosen_indices]
        torlerances=[]
        return actions, torlerances

    def learn_mul_action(self):
        states, actions, action_masks, rewards, next_states, dones = self.memory.get(self.batch_size, self.device)
        def squeeze_seq(x):
            return x if x.dim() == 2 else x.squeeze(1)

        rewards = rewards.unsqueeze(1)  # [batch] -> [batch, 1]
        dones = dones.unsqueeze(1)  # [batch] -> [batch, 1]
        td_target = rewards + self.gamma * self.critic(next_states) * (1 -
                                                                       dones)
        td_delta = td_target - self.critic(states)
        advantage = rl_utils.compute_advantage(self.gamma, self.lmbda,
                                               td_delta.cpu()).to(self.device)

        # === old_log_probs for Multi-action (Behavior Policy) ===
        probs = self.actor(squeeze_seq(states))  # [B, A]  (A=action_dim)

        safe_actions = actions.clone()  # [B, K], long
        gathered = probs.gather(1, safe_actions)  # [B, K]
        eps = 1e-8
        old_log_probs_per_action = torch.log(gathered + eps) * action_masks  # [B, K]
        old_log_probs_sum = old_log_probs_per_action.sum(dim=1, keepdim=True).detach()  # [B,1]

        for _ in range(self.epochs):
            probs_now = self.actor(squeeze_seq(states))  # [B, A]
            gathered_now = probs_now.gather(1, safe_actions)  # [B, K]
            log_probs_per_action = torch.log(gathered_now + eps) * action_masks  # [B, K]
            log_probs_sum = log_probs_per_action.sum(dim=1, keepdim=True)  # [B,1]
            ratio = torch.exp(log_probs_sum - old_log_probs_sum)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps,
                                1 + self.eps) * advantage
            actor_loss = torch.mean(-torch.min(surr1, surr2))
            critic_loss = torch.mean(
                F.mse_loss(self.critic(states), td_target.detach()))
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()
            # Save and print loss
            self.actor_loss_history.append(actor_loss.item())
            self.critic_loss_history.append(critic_loss.item())
            print(f"[MulAction Epoch {_}] Actor loss: {actor_loss.item():.6f}, Critic loss: {critic_loss.item():.6f}")

    def plot_loss(self,window):
        import matplotlib.pyplot as plt
        actor_smooth = np.convolve(self.actor_loss_history, np.ones(window)/window, mode='valid')
        critic_smooth = np.convolve(self.critic_loss_history, np.ones(window)/window, mode='valid')

        plt.figure(figsize=(10,5))
        plt.plot(actor_smooth, label="Actor Loss (smoothed)")
        plt.plot(critic_smooth, label="Critic Loss (smoothed)")
        plt.xlabel("Training Step / Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Actor & Critic Loss History (Smoothed)")
        plt.show()