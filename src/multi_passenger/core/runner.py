import time
from tqdm import tqdm
import sys
import os
import numpy as np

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
        
    def run_episodes(self, num_episodes, is_training=True, render=False, render_every=0, render_delay=1.0):
        """
        Executes a series of episodes.
        """
        description = "Training" if is_training else "Evaluating"
        
        start_time_total = time.time()
        
        # Disable tqdm if we are printing renders to avoid terminal mess
        disable_tqdm = render or render_every > 0
        
        # Detect if agent is tabular (uses a Q-table indexed by integer state)
        is_tabular   = hasattr(self.agent, 'q_table')
        # Detect if agent is rule-based and needs direct env access
        is_rule_based = hasattr(self.agent, 'reset_episode')
        
        pbar = tqdm(range(num_episodes), desc=description, disable=disable_tqdm)
        for ep in pbar:
            state, _ = self.env.reset()
            # Tabular agents need the discrete integer state, not the float feature vector
            if is_tabular:
                state = self.env.get_discrete_state()
            # Rule-based agents reset their FSM at episode start
            if is_rule_based:
                self.agent.reset_episode()
            done = False
            truncated = False
            total_train_reward = 0
            total_true_reward = 0
            steps = 0
            pickups = 0
            dropoffs = 0
            invalid_actions = 0
            episode_losses = []
            episode_q_means = []
            episode_q_maxes = []
            episode_q_mins = []
            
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
                        print(f"--- Step: {steps} | Total Reward: {total_train_reward:.1f} | True: {total_true_reward:.1f} ---")
                        print(output)
                        time.sleep(render_delay)
                    else:
                        if output:
                            print(output)
                        time.sleep(render_delay)
                    
                # Retrieve action mask if the environment supports it (DQN action masking)
                valid_mask = None
                if hasattr(self.env, 'get_valid_actions'):
                    valid_mask = self.env.get_valid_actions()

                # The agent decides what to do
                if is_rule_based:
                    # Rule-based agents need the env reference to read internal state
                    action = self.agent.get_action(state, explore=is_training, env=self.env)
                else:
                    action = self.agent.get_action(state, explore=is_training, valid_actions_mask=valid_mask)

                # The environment processes the action
                next_state, reward, done, truncated, info = self.env.step(action)
                
                # Tabular agents use discrete integer state, DQN uses float feature vector
                if is_tabular:
                    next_state = self.env.get_discrete_state()
                
                # Extract true reward for unbiased metric tracking
                true_reward = info.get("true_reward", reward)
                
                if info.get("successful_pickup"): pickups += 1
                if info.get("successful_dropoff"): dropoffs += 1
                if info.get("invalid_action"): invalid_actions += 1
                
                # The agent learns (if training)
                if is_training:
                    # In Gymnasium, 'done' means natural episode end.
                    # We only pass 'done' to the agent for correct value bootstrapping.
                    next_valid_mask = None
                    if hasattr(self.env, 'get_valid_actions'):
                        # Re-calculate mask for NEXT state to update correctly
                        next_valid_mask = self.env.get_valid_actions()

                    result = self.agent.update(state, action, reward, next_state, done, next_valid_mask=next_valid_mask)
                    
                    if isinstance(result, dict):
                        if 'loss' in result and result['loss'] is not None:
                            episode_losses.append(result['loss'])
                        if 'q_mean' in result and result['q_mean'] is not None:
                            episode_q_means.append(result['q_mean'])
                        if 'q_max' in result and result['q_max'] is not None:
                            episode_q_maxes.append(result['q_max'])
                        if 'q_min' in result and result['q_min'] is not None:
                            episode_q_mins.append(result['q_min'])
                
                state = next_state
                total_train_reward += reward
                total_true_reward += true_reward
                steps += 1
            
            # End of episode tasks
            if is_training:
                self.agent.on_episode_end(ep)
                
            ep_loss = np.mean(episode_losses) if episode_losses else None
            ep_q_mean = np.mean(episode_q_means) if episode_q_means else None
            ep_q_max = np.max(episode_q_maxes) if episode_q_maxes else None
            ep_q_min = np.min(episode_q_mins) if episode_q_mins else None
                
            ep_epsilon = getattr(self.agent, 'epsilon', None)
            ep_coverage = None
            if hasattr(self.agent, 'q_table'):
                # How many states have at least one non-zero Q-value?
                ep_coverage = np.count_nonzero(np.sum(np.abs(self.agent.q_table), axis=1)) / self.agent.q_table.shape[0]

            self.metrics.log_episode(
                reward=total_train_reward, 
                steps=steps, 
                true_reward=total_true_reward,
                loss=ep_loss,
                q_value=ep_q_mean,
                q_max=ep_q_max,
                q_min=ep_q_min,
                pickups=pickups,
                dropoffs=dropoffs,
                invalid_actions=invalid_actions,
                epsilon=ep_epsilon,
                state_coverage=ep_coverage
            )
            
            # Print live statistics via tqdm post-fix to track agent performance mid-training
            if not disable_tqdm and ep % 10 == 0:
                pbar.set_postfix({
                    "R": f"{self.metrics.get_mean_reward(window=100):.1f}", 
                    "Drop": f"{np.mean(self.metrics.dropoffs[-100:]) if self.metrics.dropoffs else 0:.2f}",
                    "Pick": f"{np.mean(self.metrics.pickups[-100:]) if self.metrics.pickups else 0:.2f}",
                    "Inv": f"{np.mean(self.metrics.invalid_actions[-100:]) if self.metrics.invalid_actions else 0:.1f}",
                    "Q": f"{np.mean(self.metrics.q_values[-100:]) if self.metrics.q_values else 0:.1f}",
                    "Eps": f"{getattr(self.agent, 'epsilon', 0):.2f}"
                })
            
        end_time_total = time.time()
        execution_time = end_time_total - start_time_total
        
        return {
            "execution_time_seconds": execution_time,
            "mean_reward": self.metrics.get_mean_reward(),
            "mean_steps": self.metrics.get_mean_steps()
        }
