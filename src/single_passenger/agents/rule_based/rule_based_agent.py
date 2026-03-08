import numpy as np
from collections import deque
from src.single_passenger.agents.base_agent import BaseAgent

class RuleBasedAgent(BaseAgent):
    """
    Optimized heuristic agent for Taxi-v3.
    Uses BFS to find the shortest path to the passenger or destination,
    taking into account the specific walls of the Taxi-v3 grid.
    """
    def __init__(self, action_space_size, state_space_size=None, **kwargs):
        super().__init__(action_space_size, state_space_size)
        
        # Locations mapped to their coordinates (row, col)
        # 0: R(0,0), 1: G(0,4), 2: Y(4,0), 3: B(4,3)
        self.locs = [(0, 0), (0, 4), (4, 0), (4, 3)]
        
        # Grid dimensions
        self.rows = 5
        self.cols = 5
        
        # Define the maze: valid directions from each cell (row, col)
        # Actions: 0=South, 1=North, 2=East, 3=West
        self.adj_list = {}
        self._build_maze()
        
    def _build_maze(self):
        """Builds adjacency list considering Taxi-v3 walls."""
        for r in range(self.rows):
            for c in range(self.cols):
                moves = []
                # Check South (0)
                if r < 4: moves.append((0, r+1, c))
                # Check North (1)
                if r > 0: moves.append((1, r-1, c))
                # Check East (2)
                if c < 4 and not self._has_wall((r, c), (r, c+1)): moves.append((2, r, c+1))
                # Check West (3)
                if c > 0 and not self._has_wall((r, c), (r, c-1)): moves.append((3, r, c-1))
                
                self.adj_list[(r, c)] = moves
                
    def _has_wall(self, cell1, cell2):
        """Check if there is a wall between cell1 and cell2 (both horizontally adjacent)."""
        r1, c1 = cell1
        r2, c2 = cell2
        # Standardize so c1 < c2
        if c1 > c2:
            r1, c1, r2, c2 = r2, c2, r1, c1
            
        # Walls are between:
        # (0,1)|(0,2), (1,1)|(1,2), (2,1)|(2,2)
        if c1 == 1 and c2 == 2 and r1 <= 2: return True
        # (3,0)|(3,1), (4,0)|(4,1)
        if c1 == 0 and c2 == 1 and r1 >= 3: return True
        # (3,2)|(3,3), (4,2)|(4,3)
        if c1 == 2 and c2 == 3 and r1 >= 3: return True
        
        return False
        
    def decode_state(self, state):
        """Decodes the state integer into its components."""
        # state = (taxi_row * 5 + taxi_col) * 5 + pass_loc * 4 + dest_idx
        dest_idx = state % 4
        state = state // 4
        pass_loc = state % 5
        state = state // 5
        taxi_col = state % 5
        taxi_row = state // 5
        return taxi_row, taxi_col, pass_loc, dest_idx

    def _bfs(self, start, target):
        """Returns the first action to take to reach the target from start."""
        if start == target:
            return None
            
        queue = deque([(start, [])])
        visited = set([start])
        
        while queue:
            curr, path = queue.popleft()
            
            if curr == target:
                return path[0] # Return the first action to take
                
            for action, nr, nc in self.adj_list[curr]:
                if (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append(((nr, nc), path + [action]))
                    
        return np.random.randint(4) # Fallback (shouldn't happen)

    def get_action(self, state, explore=False):
        taxi_row, taxi_col, pass_loc, dest_idx = self.decode_state(state)
        current_pos = (taxi_row, taxi_col)
        
        if pass_loc < 4:
            # Passenger is waiting
            target_pos = self.locs[pass_loc]
            if current_pos == target_pos:
                return 4 # Pickup
        else:
            # Passenger is in taxi
            target_pos = self.locs[dest_idx]
            if current_pos == target_pos:
                return 5 # Dropoff
                
        # Move towards target
        action = self._bfs(current_pos, target_pos)
        if action is not None:
             return action
        
        # Failsafe random action
        return np.random.randint(self.action_space_size)
        
    def update(self, state, action, reward, next_state, done):
        pass # Rule based agent doesn't learn
