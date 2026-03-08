import time
from tqdm import tqdm
import sys
import os

class Runner:
    """
    Core executor that controls training and testing loops.
    Uniformly tracks metrics across all agents to ensure
    results are directly comparable.
    """
    
    def __init__(self, env, agent, metrics_tracker):
        self.env = env
        self.agent = agent
        self.metrics = metrics_tracker
        
    def run_episodes(self, num_episodes, is_training=True, render=False, render_every=0, render_delay=0.5):
        """
        Executes a series of episodes.
        """
        description = "Training" if is_training else "Evaluating"
        
        start_time_total = time.time()
        
        # Disable tqdm if we are printing renders to avoid terminal mess
        disable_tqdm = render or render_every > 0
        
        for ep in tqdm(range(num_episodes), desc=description, disable=disable_tqdm):
            state, _ = self.env.reset()
            done = False
            truncated = False
            total_reward = 0
            steps = 0
            
            # Determine if this specific episode should be rendered
            current_render = render or (render_every > 0 and (ep + 1) % render_every == 0)
            
            if current_render:
                os.system('clear')
                print(f"--- Episode {ep+1}/{num_episodes} ---")
            
            while not (done or truncated):
                if current_render:
                    # In ansi mode, render() returns a string. We print it, then move the cursor up to animate in-place.
                    output = self.env.render()
                    if isinstance(output, str):
                        os.system('clear')
                        print(f"--- Step: {steps} | Total Reward: {total_reward} ---")
                        print(output)
                        time.sleep(render_delay)  # delay for visualization
                    else:
                        if output:
                            print(output)
                        time.sleep(render_delay)
                    
                # The agent decides what to do
                action = self.agent.get_action(state, explore=is_training)
                
                # The environment processes the action
                next_state, reward, done, truncated, _ = self.env.step(action)
                
                # The agent learns (if training)
                if is_training:
                    # In Gymnasium, 'done' (terminated) means natural episode end.
                    # 'truncated' means artificial time limit.
                    # We only pass 'done' to the agent for correct value bootstrapping.
                    self.agent.update(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
                steps += 1
            
            # End of episode tasks
            if is_training:
                self.agent.on_episode_end(ep)
                
            self.metrics.log_episode(total_reward, steps)
            
        end_time_total = time.time()
        execution_time = end_time_total - start_time_total
        
        return {
            "execution_time_seconds": execution_time,
            "mean_reward": self.metrics.get_mean_reward(),
            "mean_steps": self.metrics.get_mean_steps()
        }
