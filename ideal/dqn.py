"""Decentralized Deep Q-learning for the agents of a team (Behavior Learning).

Every agent has its own Q-network over the shared input (centralized belief +
its previous location) and is trained on its own reward. The training loop is
the one used for the paper's runs: epsilon-greedy over each agent's allowed
actions, one gradient step per agent per environment step, and a target network
that is synchronized every other episode.
"""

import gc
import random
from collections import deque
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .env import Agent, FireRescueEnv, RewardConfig

# Epsilon decay used in the paper's runs, by number of training episodes.
EPSILON_DECAY = {200: 0.975, 500: 0.99, 1000: 0.995, 2000: 0.9975, 3000: 0.9983,
                 4000: 0.9988, 6000: 0.9992, 8000: 0.9994}


def build_q_network(learning_rate=0.001):
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    model = Sequential([
        Dense(32, input_shape=(Agent.INPUT_SIZE,), activation="relu"),
        Dense(16, activation="relu"),
        Dense(Agent.ACTION_SPACE_SIZE, activation="linear"),
    ])
    model.compile(loss="mse", optimizer=Adam(learning_rate=learning_rate), metrics=["accuracy"])
    return model


class DQNAgent:
    """One agent's Q-network, target network and replay memory."""

    REPLAY_MEMORY_SIZE = 1000
    MIN_REPLAY_MEMORY_SIZE = 100
    MINIBATCH_SIZE = 32
    UPDATE_TARGET_EVERY = 1  # target synced when the episode counter exceeds this
    GAMMA = 0.95

    def __init__(self, model=None):
        self.model = model or build_q_network()
        self.target_model = build_q_network()
        self.target_model.set_weights(self.model.get_weights())
        self.replay_memory = deque(maxlen=self.REPLAY_MEMORY_SIZE)
        self.update_target_counter = 0

    def q_values(self, x):
        return self.model.predict_on_batch(x.reshape((1, Agent.INPUT_SIZE)))[0]

    def act(self, x, allowed):
        q = np.array(self.q_values(x))
        return allowed[np.argmax(q[allowed - 1])]

    def remember(self, transition):
        self.replay_memory.append(transition)

    def train(self, terminal):
        if len(self.replay_memory) < self.MIN_REPLAY_MEMORY_SIZE:
            return
        batch = random.sample(self.replay_memory, self.MINIBATCH_SIZE)
        x = np.array([t[0] for t in batch])
        q = np.array(self.model.predict_on_batch(x))
        q_next = np.array(self.target_model.predict_on_batch(np.array([t[3] for t in batch])))
        y = q.copy()
        for i, (_, a, r, _, done) in enumerate(batch):
            y[i][a] = r if done else r + self.GAMMA * np.max(q_next[i])
        self.model.train_on_batch(x.copy(), y)
        if terminal:
            self.update_target_counter += 1
        if self.update_target_counter > self.UPDATE_TARGET_EVERY:
            self.target_model.set_weights(self.model.get_weights())
            self.update_target_counter = 0


def load_models(paths: Sequence[str]):
    import tensorflow as tf

    return [tf.keras.models.load_model(str(p)) for p in paths]


def seed_everything(seed):
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train(team: Sequence[Sequence[int]], reward: RewardConfig, episodes: int, out_dir, name: str,
          init_models: Optional[Sequence[str]] = None, seed: int = 6, epsilon: float = 1.0,
          epsilon_decay: Optional[float] = None, min_epsilon: float = 0.001,
          save_window: int = 30, save_below: int = 12, progress: bool = True):
    """Train a team and save its Q-networks.

    Args:
        team: [extinguish, rescue] capability of each agent.
        reward: Reward configuration (omega_r and variant).
        episodes: Training episodes E_tr.
        out_dir: Directory for the saved models and reward history.
        name: Run name; models are saved as ``<name>_<agent>_<tag>.model``.
        init_models: Paths of models to warm-start from, one per agent
            (few-shot continual learning after a composition change). Agents
            without a path (None) start from scratch.
        save_window, save_below: During the last ``save_window`` episodes,
            every episode that completes the operation in fewer than
            ``save_below`` steps saves a checkpoint tagged with its number of
            steps, as in the paper's runs. A ``final`` checkpoint is always saved.

    Returns:
        Dict with the per-episode discounted mean reward and steps.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    env = FireRescueEnv(team, reward)
    agents = [DQNAgent() for _ in range(env.n_agents)]
    if init_models:
        for i, path in enumerate(init_models):
            if path is not None:
                agents[i].model = load_models([path])[0]
    decay = epsilon_decay or EPSILON_DECAY.get(episodes, 0.9992)
    gamma = DQNAgent.GAMMA

    rewards_hist, steps_hist = [], []
    iterator = range(1, episodes + 1)
    if progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, unit="episode", desc=name)
    for episode in iterator:
        env.reset()
        x = env.observations()
        episode_reward, step, done, accomplished = 0.0, 1, False, False
        while not done:
            greedy = np.random.random() > epsilon
            for i, agent in enumerate(env.agents):
                allowed = agent.allowed_actions()
                agent.prev_assign = agent.assign
                agent.assign = agents[i].act(x[i], allowed) if greedy else np.random.choice(allowed)
            rewards = env.step()
            x_next = env.observations()
            episode_reward += gamma ** step * np.mean(rewards)
            for i, agent in enumerate(env.agents):
                agents[i].remember((x[i], agent.assign - 1, rewards[i], x_next[i], done))
                agents[i].train(done)
            x = x_next
            step += 1
            if accomplished:  # one more step after completion, then a terminal update
                done = True
                for a in agents:
                    a.train(done)
            if env.done and not accomplished:
                accomplished = True
            if step > env.max_episode_step:
                done = True
        rewards_hist.append(episode_reward)
        steps_hist.append(step - 1)
        if epsilon > min_epsilon:
            epsilon = max(epsilon * decay, min_epsilon)
        gc.collect()
        if step - 1 < save_below and episode > episodes - save_window:
            for i, a in enumerate(agents):
                a.model.save(str(out_dir / f"{name}_{i}_{step - 2}.model"))
    for i, a in enumerate(agents):
        a.model.save(str(out_dir / f"{name}_{i}_final.model"))
    np.save(out_dir / f"{name}_reward_hist.npy", rewards_hist)
    return dict(reward=rewards_hist, steps=steps_hist)


def evaluate(team: Sequence[Sequence[int]], models: List, episodes: int = 200, seed: int = 6,
             reward: RewardConfig = RewardConfig()):
    """Roll out greedy policies and record the behavior data.

    Seeds once before the first episode, like the paper's evaluation, so the
    released models reproduce the published behavior data exactly.

    Returns:
        Dict of arrays: ``state`` (episodes, 4, 30) true demand before each
        step, ``decision`` (episodes, n_agents, 30) actions 1..6, ``belief``
        (episodes, 4, 30) most likely demand level of the shared belief, and
        ``completed`` (episodes,) the step at which all demands reach 0
        (0 if never).
    """
    seed_everything(seed)
    env = FireRescueEnv(team, reward)
    policies = [DQNAgent.__new__(DQNAgent) for _ in models]
    for p, m in zip(policies, models):
        p.model = m
    H, n = env.max_episode_step, env.n_agents
    state = np.zeros((episodes, 4, H), dtype=np.int8)
    decision = np.zeros((episodes, n, H), dtype=np.int8)
    belief = np.zeros((episodes, 4, H), dtype=np.int8)
    completed = np.zeros(episodes, dtype=np.int16)
    for e in range(episodes):
        env.reset()
        x = env.observations()
        for t in range(H):
            state[e, :, t] = env.state
            belief[e, :, t] = np.argmax(env.agents[0].belief, axis=1)
            for i, agent in enumerate(env.agents):
                allowed = agent.allowed_actions()
                agent.prev_assign = agent.assign
                agent.assign = policies[i].act(x[i], allowed)
                decision[e, i, t] = agent.assign
            env.step()
            x = env.observations()
            if env.done and not completed[e]:
                completed[e] = t + 1
    return dict(state=state, decision=decision, belief=belief, completed=completed)
