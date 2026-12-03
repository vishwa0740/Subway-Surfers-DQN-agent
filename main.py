import time
import torch
import numpy as np

# Import all custom modular components
from vision import cf, pf, Framestacker
from actions import ta
from reward import RewardCalculator
from train import DQNTrainer, EPSILON_MIN, EPSILON_DECAY, TARGET_UPDATE_FREQ
from selenium import webdriver
from selenium.webdriver.chrome.options import Options  # <-- Add this missing import

WARMUP_STEPS = 30      # Transitions required before backprop begins
SAVE_EVERY = 1000       # Save model weights to disk every N steps

def launch_game():
    """Launches Chrome in App Mode exactly at your MSS capture coordinates."""
    print("Launching Subway Surfers via Selenium...")
    chrome_options = Options()
    
    # Detach keeps the browser open even after this function finishes
    chrome_options.add_experimental_option("detach", True)
    
    # App mode hides the URL bar so the game canvas fills the window
    chrome_options.add_argument("--app=https://poki.com/en/g/subway-surfers")
    
    # Force exact coordinates and dimensions matching your vision.py box (100, 100, 800, 600)
    chrome_options.add_argument("--window-position=100,100")
    chrome_options.add_argument("--window-size=800,600")
    chrome_options.add_argument("--log-level=3") 
    chrome_options.add_argument(r"--user-data-dir=C:\Users\Vishwajith\AppData\Local\Google\Chrome\User Data\Profile 1")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_experimental_option("excludeSwitches",["enable-automation"])
    chrome_options.add_experimental_option("useAutomationExtension",False)
    # Suppr
    # ess terminal warnings from Selenium 
    
    driver = webdriver.Chrome(options=chrome_options)

    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
    })
    
    # Give the web page time to load WebGL assets before the AI takes over
    print("Game loaded. Waiting 8 seconds for the Poki loading screen...")
    time.sleep(8)
    return driver

def start_agent():
    # Inside start_agent(), right after launching Chrome:
    driver = launch_game()

    
    time.sleep(5)
    # Click the center of the capture window (x=500, y=400) to start the game on Poki automatically
    import pyautogui
    pyautogui.click(500, 400)

    time.sleep(2)
    pyautogui.press('space') # Start running
    trainer = DQNTrainer()
    stacker = Framestacker(size=4)
    reward_calc = RewardCalculator(threshold=0.8)

    print("==================================================")
    print("      SUBWAY SURFERS DEEP Q-LEARNING AGENT        ")
    print("==================================================")
    print("Switch to the game window NOW! Launching in 5 seconds...")
    time.sleep(5)

    total_steps = 0
    episode = 1

    while True:
        # --- 1. Episode Initialization ---
        rf = cf()
        processed = pf(rf)
        state = stacker.reset(processed)

        episode_reward = 0.0
        done = False
        step_in_episode = 0
        current_reward=0.0

        print(f"\n>>> Starting Episode {episode} (Epsilon: {trainer.epsilon:.4f})")
        lms=0.0
        stuckc=0.0
        saftri=False

        import pyautogui
        pyautogui.FAILSAFE=True

        while not done:
            total_steps += 1
            step_in_episode += 1

            import keyboard
            if keyboard.is_pressed('q'):
                print("[User-Interupt] Stopping training on user command")
                return
 
            action_idx = trainer.agent.select_action(state, trainer.epsilon)
            ta(action_idx)

            next_raw = cf()
            next_processed = pf(next_raw)
            next_state = stacker.update(next_processed)

            reward, done, match_score = reward_calc.compute_reward(next_raw)
            
            if step_in_episode>=40 and(match_score>0.35 or abs(match_score-lms)<0.0001):
                stuckc+=1
            else:
                stuckc=0
            lms=match_score

            if stuckc >5 or step_in_episode<40:
                current_reward=0.0
                isstuck=True
            else:
                current_reward=reward
                isstuck=False

            episode_reward+=current_reward

            if stuckc > 60: 
                print("[Warning] Frozen screen detected")
                saftri=True
                done = True

            if not isstuck:
                trainer.memory.push(state, action_idx, reward, next_state, float(done))
            state = next_state

            if len(trainer.memory) >= WARMUP_STEPS:
                loss = trainer.optimize_model()
                if trainer.epsilon > EPSILON_MIN:
                    trainer.epsilon *= EPSILON_DECAY
                if total_steps % TARGET_UPDATE_FREQ == 0:
                    trainer.target_net.load_state_dict(trainer.agent.policy_net.state_dict())
                    print(f"[Sync] Target Network synchronized at Step {total_steps}")
                if total_steps % SAVE_EVERY == 0:
                    torch.save(trainer.agent.policy_net.state_dict(), "subway_dqn.pt")
                    print(f"[Save] Model checkpoint written to 'subway_dqn.pt'")

            if step_in_episode % 50 == 0:
                print(f"Step: {step_in_episode} | Total Steps: {total_steps} | Score: {episode_reward:.1f} | Buffer: {len(trainer.memory)}")
        if saftri:
            episode_reward=max(0.0,episode_reward-60.0)
 
        print(f"--- Episode {episode} Finished | Survival Steps: {step_in_episode} | Final Reward: {episode_reward:.1f} ---")
        
        import pyautogui
        
        pyautogui.click(150, 200) 
        time.sleep(0.5)#All timers are waiting for next screen to load
        
        print("[Auto-Restart] Skipping 'Save Me' countdown")
        pyautogui.click(250, 250)#Skipping (GameOver)
        time.sleep(0.2) 
        
        print("[Auto-Restart] Clicking (Play-The green area)")
        pyautogui.click(490, 525)#Highscore skipping
        time.sleep(0.4)
        pyautogui.click(490, 525)#Reward collection (or) character unlocking
        time.sleep(0.4)
        pyautogui.click(490, 525)#Play again on green area
        time.sleep(0.4)
        pyautogui.click(490, 525) 
        time.sleep(1.5) 
        
        print("[Auto-Restart] Hoverboard pop-up")
        pyautogui.click(420, 265)#Closing hoverboard pop-up
        time.sleep(0.2)
        
        print("[Auto-Restart] Initializing run")
        pyautogui.press('space')#Running again
        time.sleep(0.2)
        
        episode += 1

if __name__ == "__main__":
    start_agent()
