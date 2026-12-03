import torch
import torch.nn as nn
class DQN(nn.Module):
    def __init__(self,ic=4,na=5):#4 frames and 5 actions
        super().__init__()#utilizes full power of torch.nn
        self.conv=nn.Sequential(#hanshake rule
            nn.Conv2d(ic,32,kernel_size=8,stride=4),#broad view to spot gaint objects
            nn.ReLU(),#activation fun. for non-linearity
            nn.Conv2d(32,64,kernel_size=4,stride=2),#intermediate view for detecting small object movemnts
            nn.ReLU(),
            nn.Conv2d(64,64,kernel_size=3,stride=1),#most detailed view for capturing even a single pixel movement
            nn.ReLU()
            )
        self.fc=nn.Sequential(
            nn.Linear(3136,512),#3136x5 -> 512 toughts
            nn.ReLU(),
            nn.Linear(512, na)#512 model's tought process->ultimately 5 actions
        )
    def forward(self,x):
        x=self.conv(x)
        x=x.reshape(x.size(0),-1)#(1,64,7,7)->(1,3136)while 1 reamin intact
        return self.fc(x)#return 5 Q-values
if __name__=="__main__":
    n=DQN()
    dummy=torch.zeros(1,4,84,84)#multi-dimentional array
    qv=n(dummy)#passes dummy to nn model
    print(f"Proccesed input shape: {dummy.shape}")
    print(f"Output value(Q-values): {qv.shape}")
    print(f"Predicted Q-Values: {qv.detach().numpy()}")