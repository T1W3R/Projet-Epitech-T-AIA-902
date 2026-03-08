import gymnasium as gym

class TaxiEnvironmentSimulator:
    """
    A unified wrapper around the Gym Taxi-v3 environment.
    This abstraction allows for seamlessly swapping the standard
    Gym environment with our custom multi-passenger extension
    later without refactoring agent code.
    """
    
    def __init__(self, render_mode=None):
        self.env_id = 'Taxi-v3'
        self.render_mode = render_mode
        self.env = gym.make(self.env_id, render_mode=self.render_mode)
        
    @property
    def action_space_size(self):
        return self.env.action_space.n
        
    @property
    def state_space_size(self):
        return self.env.observation_space.n
        
    def reset(self, seed=None):
        return self.env.reset(seed=seed)
        
    def step(self, action):
        return self.env.step(action)
        
    def render(self):
        if self.render_mode:
            return self.env.render()
            
    def close(self):
        self.env.close()
