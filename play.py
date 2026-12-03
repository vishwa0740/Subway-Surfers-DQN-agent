import time
import torch
import numpy as np
import pyautogui
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# Import your custom modules
from vision import cf, pf, Framestacker
from actions import ta
from agent import RLAgent
from reward import RewardCalculator  # Uses your multi-template system!

def launch_game_automated():
    """Launches Chrome in Stealth App Mode exactly at your MSS capture coordinates."""
    print("Launching Chrome securely for Evaluation...")
    chrome_options = Options()
    chrome_options.add_experimental_option("detach", True)
    chrome_options.add_argument("--app=https://poki.com")
    chrome_options.add_argument("--window-position=100,100")
    chrome_options.add_argument("--window-size=800,600")
    chrome_options.add_argument("--log-level=3") 
    
    # Connects to your real user profile path
    chrome_options.add_argument(r"--user-data-dir=C:\Users\Vishwajith\AppData\Local\Google\Chrome\User Data\Profile 1")

    # Stealth Mode Setup: Hides automation flags so Poki loads up your logged-in profile cleanly
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option('useAutomationExtension', False)
    
    driver = webdriver.Chrome(options=chrome_options)
    
    # Strip webdriver flag entirely via Javascript snippet
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
    })
    
    print("Game loaded. Waiting 8 seconds for assets to settle...")
    time.sleep(8)
    return driver

def evaluate_agent():
    print("==================================================")
    print("      SUBWAY SURFERS AI VISUALIZER (PLAY MODE)    ")
    print("==================================================")
    
    # EMERGENCY KILL SWITCH: Slam mouse to any extreme corner of your monitor to kill the script!
    pyautogui.FAILSAFE = True  

    # 1. Initialize Agent and load the 120k saved weights
    agent = RLAgent()
    try:
        agent.policy_net.load_state_dict(torch.load("subway_dqn.pt"))
        print("🎉 Master 120k trained weights loaded successfully!")
    except FileNotFoundError:
        print("❌ Error: No 'subway_dqn.pt' file found in this directory!")
        return

    # 2. Put network in Evaluation Mode (locks down neural matrix layer adjustments)
    agent.policy_net.eval()
    stacker = Framestacker(size=4)
    reward_calc = RewardCalculator() # Instantiates your dual-template file scanner

    # 3. Automatically launch Chrome profile environment
    # !!! IMPORTANT !!! Ensure all regular everyday Chrome windows are closed before running!
    driver = launch_game_automated()
    
    # 4. Automate passing the entry canvas splash screen
    print("Focusing browser window and initiating run...")
    pyautogui.click(150, 200) # Clicks sidebar to focus
    time.sleep(0.5)
    pyautogui.click(500, 400) # Clicks play prompt
    time.sleep(2)
    pyautogui.press('space')  # Starts Jake running!
    
    episode = 1

    # 5. Master Game Performance Loop
    while True:
        rf = cf()
        processed = pf(rf)
        state = stacker.reset(processed)
        
        done = False
        step_in_episode = 0
        last_match_score = 0.0
        stuck_counter = 0

        print(f"\n>>> Watching Live Performance: Run #{episode}")

        while not done:
            step_in_episode += 1

            # MANUAL SHUTDOWN HOTKEY: Hold down the 'q' key on your keyboard to instantly quit play mode!
            import keyboard
            if keyboard.is_pressed('q'):
                print("\n🛑 Play session interrupted via 'q' keystroke switch. Exiting gracefully...")
                return

            # CRITICAL SETTING: Force Epsilon to 0.0 -> Absolute best neural choices only, no randomness!
            action_idx = agent.select_action(state, epsilon=0.0)
            ta(action_idx)
            
            next_raw = cf()
            next_processed = pf(next_raw)
            next_state = stacker.update(next_processed)
            
            # Check for crash using the dual template calculator math
            reward, done, match_score = reward_calc.compute_reward(next_raw)

            # Safety backup checker to confirm menu states
            if step_in_episode >= 40 and (match_score > 0.35 or abs(match_score - last_match_score) < 0.001):
                stuck_counter += 1
            else:
                stuck_counter = 0
            last_match_score = match_score

            if stuck_counter > 60:
                print("[Visual Alert] Stalled layout screen detected via safety checker.")
                done = True

            state = next_state

        # RESET SEQUENCE (Exact replica of our calibrated main.py routine)
        print(f"--- Run #{episode} Terminated at Step {step_in_episode} ---")
        
        time.sleep(3.5) # Wait for countdown to expire cleanly
        pyautogui.click(150, 200) # Refocus window
        time.sleep(0.5)
        
        # Clear hoverboards & clear score books via calibrated pixel coordinates
        pyautogui.click(420, 265) 
        time.sleep(1.0)
        pyautogui.click(490, 525) 
        time.sleep(0.5)
        pyautogui.click(490, 525) 
        time.sleep(0.5)
        pyautogui.click(490, 525) 
        time.sleep(1.5)
        
        # Initiate the next run
        pyautogui.press('space')
        time.sleep(0.2)
        episode += 1

if __name__ == "__main__":
    evaluate_agent()

