import numpy as np
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent
from src.multi_passenger.core.runner import Runner
from src.multi_passenger.utils.metrics_tracker import MetricsTracker

env = MultiPassengerTaxiEnv()
agent = DQNAgent(env.action_space.n, env.observation_space.n)
metrics = MetricsTracker()
runner = Runner(env, agent, metrics)
print("Running a swift batch of 500 episodes to test new metrics plotting capability")
runner.run_episodes(500, is_training=True, render=False)

from src.multi_passenger.utils.visualizer import Visualizer
viz = Visualizer()
viz.plot_convergence(metrics, "Test DQN")
print("Done")
