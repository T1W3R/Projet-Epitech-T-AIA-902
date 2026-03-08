import sys

# Patch metrics_tracker.py
filepath = "/Users/williamroux/Documents/Projets/Taxi-Driver/src/multi_passenger/utils/metrics_tracker.py"
with open(filepath, "r") as f: content = f.read()

# adding arrays in init
content = content.replace("        self.invalid_actions = []", "        self.invalid_actions = []\n        self.epsilons = []\n        self.state_coverages = []")
# adding arguments in log_episode
content = content.replace("invalid_actions=0)", "invalid_actions=0, epsilon=None, state_coverage=None)")
# storing arguments
content = content.replace("self.invalid_actions.append(invalid_actions)", "self.invalid_actions.append(invalid_actions)\n        if epsilon is not None:\n            self.epsilons.append(epsilon)\n        if state_coverage is not None:\n            self.state_coverages.append(state_coverage)")

with open(filepath, "w") as f: f.write(content)


# Patch runner.py
filepath = "/Users/williamroux/Documents/Projets/Taxi-Driver/src/multi_passenger/core/runner.py"
with open(filepath, "r") as f: content = f.read()

log_call_original = """            self.metrics.log_episode(
                reward=total_train_reward, 
                steps=steps, 
                true_reward=total_true_reward,
                loss=ep_loss,
                q_value=ep_q_mean,
                q_max=ep_q_max,
                q_min=ep_q_min,
                pickups=pickups,
                dropoffs=dropoffs,
                invalid_actions=invalid_actions
            )"""

log_call_new = """            ep_epsilon = getattr(self.agent, 'epsilon', None)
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
            )"""

content = content.replace(log_call_original, log_call_new)
with open(filepath, "w") as f: f.write(content)


# Patch visualizer.py
filepath = "/Users/williamroux/Documents/Projets/Taxi-Driver/src/multi_passenger/utils/visualizer.py"
with open(filepath, "r") as f: content = f.read()

# We need to add one dynamic subplot if "epsilons" exists
viz_original_1 = """        # Create a dashboard depending on what we have
        num_plots = 2
        if len(q_values) > 0: num_plots += 1
        if len(losses) > 0: num_plots += 1
            
        fig, axes = plt.subplots(num_plots, 1, figsize=(10, 4 * num_plots))"""

viz_new_1 = """        epsilons = getattr(metrics_tracker, 'epsilons', [])
        state_coverages = getattr(metrics_tracker, 'state_coverages', [])
        
        # Create a dashboard depending on what we have
        num_plots = 2
        if len(q_values) > 0: num_plots += 1
        if len(losses) > 0: num_plots += 1
        has_metrics = len(epsilons) > 0 or len(state_coverages) > 0
        if has_metrics: num_plots += 1

        fig, axes = plt.subplots(num_plots, 1, figsize=(10, 4 * num_plots))
        # Ensure simple unpacking
        if num_plots == 1: axes = [axes]
        
        ax1 = axes[0]
        ax2 = axes[1]
        ax_q, ax_loss, ax_metrics = None, None, None
        
        idx = 2
        if len(q_values) > 0:
            ax_q = axes[idx]
            idx += 1
        if len(losses) > 0:
            ax_loss = axes[idx]
            idx += 1
        if has_metrics:
            ax_metrics = axes[idx]"""

content = content.replace(viz_original_1, viz_new_1)

# Ensure the unpacking lines that clash are removed
import re
content = re.sub(r'        if num_plots == 2:[\s\S]*?        ax1.plot\(ma_rewards,', '        ax1.plot(ma_rewards,', content)

# Also adding plotting logic for ax_metrics at the end
viz_metrics_plot = """                ax_loss.set_ylabel("Loss")
                ax_loss.legend()
        
        if ax_metrics is not None:
            if len(epsilons) > 0 and any(e is not None for e in epsilons):
                ax_metrics.plot(epsilons, color='purple', label='Epsilon (Exploration)')
            if len(state_coverages) > 0 and any(s is not None for s in state_coverages):
                # The coverage might have None for early agents without q_table
                valid_sc = [s if s is not None else 0 for s in state_coverages]
                ax_metrics.plot(valid_sc, color='teal', label='Table Coverage (%)')
                
            ax_metrics.set_title("Exploration vs State Coverage")
            ax_metrics.set_ylabel("Percentage")
            ax_metrics.legend()"""

content = content.replace('                ax_loss.set_ylabel("Loss")\n                ax_loss.legend()', viz_metrics_plot)

with open(filepath, "w") as f: f.write(content)

print("Patch applied successfully")
