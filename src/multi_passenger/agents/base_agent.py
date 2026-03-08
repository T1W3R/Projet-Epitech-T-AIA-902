from abc import ABC, abstractmethod

class BaseAgent(ABC):
    """
    Abstract base class for all reinforcement learning agents.
    Every agent must implement these methods to ensure compatibility
    with the core runner and metrics tracking.
    """

    def __init__(self, action_space_size, state_space_size=None, **kwargs):
        self.action_space_size = action_space_size
        self.state_space_size = state_space_size

    @abstractmethod
    def get_action(self, state, explore=True, **kwargs):
        """
        Choose an action based on the current state.
        
        Args:
            state: The current environment observation.
            explore (bool): Whether to allow exploration or strictly exploit learned policy.
            
        Returns:
            The chosen action.
        """
        pass

    @abstractmethod
    def update(self, state, action, reward, next_state, done, **kwargs):
        """
        Update the agent's knowledge based on the transition.
        
        Args:
            state: Starting state.
            action: Action taken.
            reward: Reward received.
            next_state: Resulting state.
            done: Whether the episode has terminated.
        """
        pass
    
    def on_episode_end(self, episode):
        """
        Optional hook called at the end of each episode.
        Useful for decaying epsilon, logging, etc.
        """
        pass
