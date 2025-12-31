# Desc: Actor-Critic
# coding:utf-8

import torch
import torch.nn.functional as F
import sys
import random
import collections
import numpy as np
import os

from utils.graph import get_all_successors, build_graph, cognitive_navigation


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
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)



class Data_E:
    def __init__(self, E_state, ques, e_reward, next_E_state, done):
        self.E_state = E_state
        self.ques = ques
        self.e_reward = e_reward
        self.next_E_state = next_E_state
        self.done = done


class Memory:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def set(self, data):
        self.buffer.append(data)

    def get(self, batch_size, device):
        mini_batch = random.sample(self.buffer, batch_size)
        state = torch.tensor(
            np.array([data.E_state for data in mini_batch]),
            dtype=torch.float,
            device=device
        )
        action = torch.tensor(
            [data.ques for data in mini_batch],
            dtype=torch.long,
            device=device
        )
        reward = torch.tensor(
            [data.p_reward for data in mini_batch],
            dtype=torch.float,
            device=device
        )
        next_state = torch.tensor(
            np.array([data.next_E_state for data in mini_batch]),
            dtype=torch.float,
            device=device
        )
        done = torch.tensor(
            [data.done for data in mini_batch],
            dtype=torch.float,
            device=device
        )
        return state, action, reward, next_state, done


class ActorCritic:
    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 gamma, know_item, device, batch_size, num_concept):

        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr
        )

        self.gamma = gamma
        self.device = device
        self.know_item = know_item

        self.memory_counter = 0
        self.memory = Memory(capacity=100000)

        self.batch_size = batch_size
        self.num_concept = num_concept

        self.actor_loss_history = []
        self.critic_loss_history = []

        self.graph = build_graph()

    def take_action(self, know_list, state, practice, done_question=[]):

        state_input = np.concatenate([state, practice], axis=0)
        state_tensor = torch.tensor(
            state_input,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        probs = self.actor(state_tensor)

        candidates = []
        for k_id in know_list:
            if str(k_id) in self.know_item:
                for item in self.know_item[str(k_id)]:
                    if item not in done_question:
                        candidates.append(item)

        # Remove duplicate items
        candidates = list(set(candidates))

        # Get all successor knowledge concepts
        successors_set = list(get_all_successors(know_list, self.graph))

        # Collect items belonging to successor concepts
        successors_set_items = []
        for kid in successors_set:
            for item in self.know_item.get(str(kid), []):
                successors_set_items.append(item)

        successors_set_items = list(set(successors_set_items))

        # Remove items that belong to successor nodes
        if len(successors_set_items) != 0:
            for item in candidates:
                if item in successors_set_items:
                    candidates.remove(item)

        # If no available candidate items, return None
        if len(candidates) == 0:
            return None, []

        # Safe handling of candidate probabilities
        device = self.device
        candidates_tensor = torch.tensor(
            candidates, dtype=torch.long, device=device
        )
        candidates_tensor = torch.clamp(
            candidates_tensor, 0, probs.size(1) - 1
        )

        candidate_probs = probs.gather(
            dim=1, index=candidates_tensor.view(1, -1)
        )

        candidate_probs = torch.nan_to_num(
            candidate_probs, nan=0.0, posinf=0.0, neginf=0.0
        )
        candidate_probs = torch.relu(candidate_probs)

        # If all probabilities are zero, use uniform distribution
        if candidate_probs.sum() == 0:
            candidate_probs = torch.ones_like(candidate_probs)

        ques = int(
            random.choices(
                candidates,
                weights=candidate_probs.view(-1).detach().cpu().numpy()
            )[0]
        )

        return ques, candidates

    def take_action_cseal(self, know_list, state, practice, done_question=[]):

        state_input = np.concatenate([state, practice], axis=0)
        state_tensor = torch.tensor(
            state_input,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        probs = self.actor(state_tensor)

        candidates = []
        concept = know_list[0]

        # Select the index with the maximum value as the central node
        central_node = torch.argmax(
            torch.tensor(state, dtype=torch.float32, device=self.device)
        ).item()

        print(f"Central Node: {central_node}")

        if central_node == 0:
            cseal_list = []
        else:
            cseal_list = cognitive_navigation(
                central_node, self.graph, concept
            )

        if not cseal_list:
            cseal_list = know_list

        for k_id in cseal_list:
            if str(k_id) in self.know_item:
                for item in self.know_item[str(k_id)]:
                    if item not in done_question:
                        candidates.append(item)

        # Remove duplicate items
        candidates = list(set(candidates))

        # If no available candidate items, return None
        if len(candidates) == 0:
            return None, []

        # Safe handling of candidate probabilities
        device = self.device
        candidates_tensor = torch.tensor(
            candidates, dtype=torch.long, device=device
        )
        candidates_tensor = torch.clamp(
            candidates_tensor, 0, probs.size(1) - 1
        )

        candidate_probs = probs.gather(
            dim=1, index=candidates_tensor.view(1, -1)
        )
        candidate_probs = torch.nan_to_num(
            candidate_probs, nan=0.0, posinf=0.0, neginf=0.0
        )
        candidate_probs = torch.relu(candidate_probs)

        if candidate_probs.sum() == 0:
            candidate_probs = torch.ones_like(candidate_probs)

        ques = int(
            random.choices(
                candidates,
                weights=candidate_probs.view(-1).detach().cpu().numpy()
            )[0]
        )

        return ques, candidates

    def store_transition(self, data):
        self.memory.set(data)
        self.memory_counter += 1

    def learn(self):
        states, actions, rewards, next_states, dones = self.memory.get(
            self.batch_size, self.device
        )

        td_target = rewards.unsqueeze(1) + \
                    self.gamma * self.critic(next_states) * \
                    (1 - dones.unsqueeze(1))

        td_delta = td_target - self.critic(states)

        # Compute log probability of selected actions
        probs = self.actor(states)
        dist_probs = torch.gather(
            probs, 1, actions.unsqueeze(1).long()
        )
        log_probs = torch.log(dist_probs + 1e-8)

        actor_loss = torch.mean(-log_probs * td_delta.detach())

        critic_loss = torch.mean(
            F.mse_loss(self.critic(states), td_target.detach())
        )

        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()

        actor_loss.backward()
        critic_loss.backward()

        self.actor_optimizer.step()
        self.critic_optimizer.step()

        # Record loss values
        self.actor_loss_history.append(actor_loss.item())
        self.critic_loss_history.append(critic_loss.item())

        print(
            f"[Learn] Actor loss: {actor_loss.item():.6f}, "
            f"Critic loss: {critic_loss.item():.6f}"
        )

    def plot_loss(self, window=50):
        import matplotlib.pyplot as plt

        actor_smooth = np.convolve(
            self.actor_loss_history,
            np.ones(window) / window,
            mode='valid'
        )
        critic_smooth = np.convolve(
            self.critic_loss_history,
            np.ones(window) / window,
            mode='valid'
        )

        plt.figure(figsize=(10, 5))
        plt.plot(actor_smooth, label="Actor Loss (Smoothed)")
        plt.plot(critic_smooth, label="Critic Loss (Smoothed)")
        plt.xlabel("Training Step / Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Actor & Critic Loss History (Smoothed)")
        plt.show()
