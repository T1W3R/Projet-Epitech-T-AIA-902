import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

class Visualizer:
    """
    Handles generation of convergence graphs and analytical plots
    for all algorithm results.
    """
    def __init__(self, output_dir="data/single_passenger/figures"):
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
        rewards = history['rewards']
        steps = history['steps']
        
        # Rend la fenêtre dynamique (5% du nombre total d'épisodes)
        if window_size is None:
            window_size = max(1, len(rewards) // 20)
            
        ma_rewards = self._moving_average(rewards, window_size)
        ma_steps = self._moving_average(steps, window_size)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        ax1.plot(ma_rewards, color='blue', label=f'{agent_name} Rewards')
        ax1.set_title(f"Évolution des Récompenses sur {len(rewards)} épisodes")
        ax1.set_ylabel("Reward")
        ax1.legend()
        
        ax2.plot(ma_steps, color='orange', label=f'{agent_name} Steps')
        ax2.set_title(f"Évolution des Étapes sur {len(rewards)} épisodes")
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Steps")
        ax2.legend()
        
        plt.tight_layout()
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        agent_dir = os.path.join(self.output_dir, agent_name.lower().replace(' ', '_'))
        os.makedirs(agent_dir, exist_ok=True)
        
        filename = f"{agent_dir}/{timestamp}_{agent_name.lower().replace(' ', '_')}_convergence.png"
        plt.savefig(filename)
        plt.close()
        print(f"Saved convergence plot to: {filename}")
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
        print(f"Saved comparison plot to: {filename}")
        return filename
