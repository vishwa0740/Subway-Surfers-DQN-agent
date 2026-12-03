import cv2
import numpy as np

class RewardCalculator:
    def __init__(self, template_path="game_over_template.png", ad_template_path="game_over_ad_template.png",threshold=0.8):
        self.threshold = threshold#passing threshold 80%
        self.template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)#greyscaling the template
        self.ad_template = cv2.imread(ad_template_path, cv2.IMREAD_GRAYSCALE)

        if self.template is None:#back-up if template not found
            print("[Info] 'game_over_template.png' not found. Creating test dummy template.")
            self.template = np.zeros((30, 30), dtype=np.uint8) * 255
            cv2.rectangle(self.template, (5, 5), (25, 25), 255, -1)#fake white screen for detection

        if self.ad_template is None:#back-up if template not found
            print("[Info] 'game_over_ad_template.png' not found. Creating test dummy template.")
            self.ad_template = np.zeros((30, 30), dtype=np.uint8) * 255
            cv2.rectangle(self.ad_template, (5, 5), (25, 25), 255, -1)#fake white screen for detection

    def compute_reward(self, frame):#calculates reward based on whether game over screen is detected
        if len(frame.shape) == 3:#checks RGB
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)#BGR->Greyscale
        else:
            gray = frame

        if gray.dtype != np.uint8:
            gray = (gray * 255).astype(np.uint8)#[0.0,0.1]->[0,255]

        res1 = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED)#compares pixel-piexl
        _, max_val1, _, _ = cv2.minMaxLoc(res1)#gets max match value(-1,1)
        res2 = cv2.matchTemplate(gray, self.ad_template, cv2.TM_CCOEFF_NORMED)
        _, max_val2, _, _ = cv2.minMaxLoc(res2)
        hms = max(max_val1, max_val2)

        if hms >= self.threshold:#if max>80%->gameover
            done = True
            reward = -100.0#huge penalty
        else:
            done = False
            reward = 1.0#small reward appriciating survival

        return reward, done, hms

if __name__ == "__main__":
    calc = RewardCalculator(threshold=0.8)
    
    # Test 1: Simulate a clean running state frame
    clean_frame = np.random.randint(0,50,(84, 84), dtype=np.uint8)#completely black screen
    r1, d1, score1 = calc.compute_reward(clean_frame)#computes reward
    print(f"Clean State -> Reward: {r1} | Done: {d1} | Match Score: {score1:.2f}")

    # Test 2: Simulate a crash frame containing the matching template
    crash_frame = np.random.randint(0,50,(84, 84), dtype=np.uint8)#insert template into black screen
    crash_frame[10:40, 10:40] = calc.template#mannually placing white screen in the middle
    r2, d2, score2 = calc.compute_reward(crash_frame)#computes reward
    print(f"Crash State -> Reward: {r2} | Done: {d2} | Match Score: {score2:.2f}")