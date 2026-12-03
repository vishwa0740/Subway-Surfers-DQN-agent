import torch
import numpy as np
import random
from model import DQN

class RLAgent:
    def  __init__(self, na=5):
        self.na = na
        self.policy_net = DQN(ic=4, na=na)#passing 4 frames and 5 actions

    def select_action(self, state_tensor, epsilon):
         #EXPLORATION: Roll a loaded die
        if random.random()<epsilon:#produce random value(0.0-1.0)
            #Pick a purely random action index (0, 1, 2, 3, or 4)
            i=random.randrange(self.na)
            return i
        
        #EXPLOITATION: Ask the Neural Network
        else:
            #unsqueeze(0) injects another dimension[84,84,4]->[1,84,84,4]
            state_batch = torch.FloatTensor(state_tensor).unsqueeze(0).permute(0, 3, 1, 2)#permute:(N,H,W,C)->(N,C,H,W)

            with torch.no_grad():#disabling gradient tracking(saving memory)
                 q_values = self.policy_net(state_batch)#gamescreen->nn->5 values
                
            i = torch.argmax(q_values).item()#return max out of 5 values index
            return i

if __name__ == "__main__":
    agent = RLAgent()
    
    # Simulate a live state from the FrameStacker
    dummy_state = np.zeros((84, 84, 4), dtype=np.float32)
    
    # Test exploration vs exploitation
    explore_action = agent.select_action(dummy_state, epsilon=1.0)
    exploit_action = agent.select_action(dummy_state, epsilon=0.0)
    print(f"Action at epsilon 1.0 (Forced Random):  {explore_action}")
    print(f"Action at epsilon 0.0 (Network Choice): {exploit_action}")