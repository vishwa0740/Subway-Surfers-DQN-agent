import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os

# Import all modules built in previous steps
from vision import cf, pf, Framestacker
from actions import ta
from mdp import ReplayBuffer
from reward import RewardCalculator
from agent import RLAgent

# Hyperparameters
BATCH_SIZE = 32
GAMMA = 0.99           # Discount factor for future rewards
LR = 0.0001            # Adam optimizer learning rate
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
TARGET_UPDATE_FREQ = 1000

class DQNTrainer:
    def __init__(self):
        self.agent = RLAgent(na=5)
        # Create an identical target network for Bellman stability
        self.target_net = RLAgent(na=5).policy_net
        self.target_net.load_state_dict(self.agent.policy_net.state_dict())
        self.target_net.eval()  # Freeze target network layers

        self.optimizer = optim.Adam(self.agent.policy_net.parameters(), lr=LR)
        self.criterion = nn.MSELoss()
        self.memory = ReplayBuffer(capacity=10000)
        self.epsilon = EPSILON_START
        checkpoint_path = "subway_dqn.pt"
        if os.path.exists(checkpoint_path):
            print(f"[Resume] Found saved weights '{checkpoint_path}'. Loading brain...")
            self.agent.policy_net.load_state_dict(torch.load(checkpoint_path))
            self.target_net.load_state_dict(self.agent.policy_net.state_dict())
            print("[Resume] Weights loaded successfully into both networks!")
            self.epsilon = 0.0499
        else:
            print("[Fresh Start] No checkpoint found. Starting training from scratch.")
            self.epsilon = 1.0000


    def optimize_model(self):
        """Samples a mini-batch from Replay Buffer and executes backpropagation."""
        if len(self.memory) < BATCH_SIZE:
            return 0.0  # Wait until buffer has enough samples

        # 1. Sample mini-batch (Tensors are pre-permuted to N, C, H, W)
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)

        # 2. Compute current Q(S_t, A_t) using Policy Network
        # Gather extracts the Q-value corresponding strictly to the executed action
        q_values = self.agent.policy_net(states)
        state_action_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # 3. Compute target value Y_t = R_t + gamma * max Q_target(S_t+1, a)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            expected_state_action_values = rewards + (GAMMA * next_q_values * (1 - dones))

        # 4. Calculate Mean Squared Error Loss
        loss = self.criterion(state_action_values, expected_state_action_values)

        # 5. Gradient Descent Step
        self.optimizer.zero_grad()
        loss.backward()
        # Clip gradients to prevent exploding gradient instability
        torch.nn.utils.clip_grad_norm_(self.agent.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

if __name__ == "__main__":
    trainer = DQNTrainer()
    
    # Simulate inserting dummy data into memory to test an optimization step
    dummy_s = np.zeros((84, 84, 4), dtype=np.float32)
    dummy_s_next = np.ones((84, 84, 4), dtype=np.float32)
    
    for _ in range(40):
        random_action = np.random.randint(0, 5)
        trainer.memory.push(dummy_s,random_action,1.0, dummy_s_next, 0.0)

    loss_val = trainer.optimize_model()
    print(f"Optimization Test Success! Calculated MSE Loss: {loss_val:.6f}")
    print(f"Replay Buffer Size: {len(trainer.memory)}")