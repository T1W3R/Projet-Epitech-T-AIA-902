from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.rule_based.rule_based_agent import RuleBasedAgent
from src.multi_passenger.core.runner import Runner
from src.multi_passenger.utils.metrics_tracker import MetricsTracker

env = MultiPassengerTaxiEnv()
agent = RuleBasedAgent(6, 14400)
metrics = MetricsTracker()
runner = Runner(env, agent, metrics)
runner.run_episodes(100, is_training=False, render=False)
print("Mean steps:", metrics.get_mean_steps())
print("Mean reward:", metrics.get_mean_reward())
