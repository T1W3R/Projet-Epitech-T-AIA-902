import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

class Visualizer:
    """
    Handles generation of convergence graphs and analytical plots
    for all algorithm results.
    """
    def __init__(self, output_dir="data/multi_passenger/figures"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_theme(style="darkgrid")
        
    def _moving_average(self, a, n):
        if len(a) < n:
            return np.array(a)
        ret = np.cumsum(a, dtype=float)
        ret[n:] = ret[n:] - ret[:-n]
        return ret[n - 1:] / n

    def plot_convergence(self, metrics_tracker, agent_name, window_size=None):
        """
        Plots moving average of rewards and steps to show learning progress.
        """
        history = metrics_tracker.get_history()
        # Use true_rewards if defined, fallback to raw rewards.
        rewards = metrics_tracker.true_rewards if getattr(metrics_tracker, 'true_rewards', []) else history['rewards']
        steps = history['steps']
        q_values = getattr(metrics_tracker, 'q_values', [])
        losses = getattr(metrics_tracker, 'losses', [])
        
        # Rend la fenêtre dynamique (5% du nombre total d'épisodes)
        if window_size is None:
            window_size = max(1, len(rewards) // 20)
            
        ma_rewards = self._moving_average(rewards, window_size)
        ma_steps = self._moving_average(steps, window_size)
        
        epsilons = getattr(metrics_tracker, 'epsilons', [])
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
            ax_metrics = axes[idx]
        ax1.plot(ma_rewards, color='blue', label=f'{agent_name} True Rewards')
        ax1.set_title(f"Évolution de la Vraie Récompense sur {len(rewards)} épisodes")
        ax1.set_ylabel("True Reward")
        ax1.legend()
        
        ax2.plot(ma_steps, color='orange', label=f'{agent_name} Steps')
        ax2.set_title(f"Évolution des Étapes sur {len(rewards)} épisodes")
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Steps")
        ax2.legend()
        
        if ax_q is not None and len(q_values) > 0:
            valid_q = [q for q in q_values if q is not None]
            
            q_maxes = getattr(metrics_tracker, 'q_maxes', [])
            q_mins = getattr(metrics_tracker, 'q_mins', [])
            
            if valid_q:
                ma_q = self._moving_average(valid_q, max(1, len(valid_q) // 20))
                ax_q.plot(ma_q, color='purple', label=f'{agent_name} Avg Q-Value')
                
                if len(q_maxes) == len(q_values) and any(x is not None for x in q_maxes):
                    valid_q_max = [x if x is not None else 0 for x in q_maxes]
                    ma_q_max = self._moving_average(valid_q_max, max(1, len(valid_q_max) // 20))
                    ax_q.plot(ma_q_max, color='green', linestyle=':', label='Max Q-Value')
                    
                if len(q_mins) == len(q_values) and any(x is not None for x in q_mins):
                    valid_q_min = [x if x is not None else 0 for x in q_mins]
                    ma_q_min = self._moving_average(valid_q_min, max(1, len(valid_q_min) // 20))
                    ax_q.plot(ma_q_min, color='red', linestyle=':', label='Min Q-Value')
                
                ax_q.set_title(f"Évolution des estimations Q-Value (Mean/Max/Min)")
                ax_q.set_ylabel("Q-Values")
                ax_q.legend()
                
        if ax_loss is not None and len(losses) > 0:
            valid_l = [l for l in losses if l is not None]
            if valid_l:
                ma_l = self._moving_average(valid_l, max(1, len(valid_l) // 20))
                ax_loss.plot(ma_l, color='red', label=f'{agent_name} DQN Loss')
                ax_loss.set_title(f"Évolution du Loss (SmoothL1)")
                ax_loss.set_ylabel("Loss")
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
            ax_metrics.legend()
        
        plt.tight_layout()
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        agent_dir = os.path.join(self.output_dir, agent_name.lower().replace(' ', '_'))
        os.makedirs(agent_dir, exist_ok=True)
        
        filename = f"{agent_dir}/{timestamp}_{agent_name.lower().replace(' ', '_')}_convergence.png"
        plt.savefig(filename)
        plt.close()
        return filename

    def plot_comparison(self, histories, window_size=None):
        """
        Plots moving averages of multiple agents on the same graph for comparison.
        histories: dict of {agent_name: metrics_tracker.get_history()}
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        if len(histories) > 0:
            first_history = list(histories.values())[0]['rewards']
            if window_size is None:
                window_size = max(1, len(first_history) // 20)
        else:
            window_size = 50
            
        for agent_name, history in histories.items():
            ma_rewards = self._moving_average(history['rewards'], window_size)
            ma_steps = self._moving_average(history['steps'], window_size)
            
            ax1.plot(ma_rewards, label=f'{agent_name}')
            ax2.plot(ma_steps, label=f'{agent_name}')
            
        ax1.set_title(f"Comparaison des Récompenses sur {len(list(histories.values())[0]['rewards']) if histories else 0} épisodes")
        ax1.set_ylabel("Reward")
        ax1.legend()
        
        ax2.set_title(f"Comparaison des Étapes sur {len(list(histories.values())[0]['steps']) if histories else 0} épisodes")
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Steps")
        ax2.legend()
        
        plt.tight_layout()
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        comp_dir = os.path.join(self.output_dir, "comparatif")
        os.makedirs(comp_dir, exist_ok=True)
        
        filename = f"{comp_dir}/{timestamp}_all_agents_comparison.png"
        plt.savefig(filename)
        plt.close()
        return filename
