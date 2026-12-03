import random
from collections import deque
import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)#stores with 10k len

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))#grouped into single experience tuple

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)#randomly retrieves no. of experiences(4 sets of 4x84x84)
        states, actions, rewards, next_states, dones = zip(*batch)#piles all experiences seperately
        states_t = torch.FloatTensor(np.array(states)).permute(0, 3, 1, 2)#arrays->float/(N,H,W,C)->(N,C,H,W)
        actions_t = torch.LongTensor(actions)#int->long
        rewards_t = torch.FloatTensor(rewards)#int->float
        next_states_t = torch.FloatTensor(np.array(next_states)).permute(0, 3, 1, 2)#2nd state convertion
        dones_t = torch.FloatTensor(dones)#int->float

        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self):#to view no. of memories 
        return len(self.buffer)
#genrate random experiences for testing
if __name__ == "__main__":
    buffer = ReplayBuffer(capacity=100)
    dummy_s = np.zeros((84, 84, 4), dtype=np.float32)
    dummy_a = 3 
    dummy_r = 1.0
    dummy_s_next = np.ones((84, 84, 4), dtype=np.float32)
    dummy_done = 0.0
    for _ in range(10):
        buffer.push(dummy_s, dummy_a, dummy_r, dummy_s_next, dummy_done)

    print(f"Total buffer size: {len(buffer)}")
    s_b, a_b, r_b, ns_b, d_b = buffer.sample(4)
    
    print(f"Sampled State Batch Tensor Shape:      {s_b.shape}")# Expect: (4, 4, 84, 84)
    print(f"Sampled Action Batch Tensor Shape:     {a_b.shape}")# Expect: (4)
    print(f"Sampled Reward Batch Tensor Shape:     {r_b.shape}")# Expect: (4)
    print(f"Sampled Next-State Batch Tensor Shape:{ns_b.shape}")# Expect: (4, 4, 84, 84)
    print(f"Sampled Done Batch Tensor Shape:       {d_b.shape}")# Expect: (4)