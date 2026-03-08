import numpy as np
from collections import deque
from src.multi_passenger.agents.base_agent import BaseAgent


class RuleBasedAgent(BaseAgent):
    """
    Optimal heuristic agent for the 2-passenger Taxi environment (capacity = 1).

    Strategy
    ────────
    The agent is a deterministic Finite State Machine backed by BFS navigation.
    At each step it:
      1. Reads the true internal state from the env object (whitebox).
      2. Determines the current phase (which passenger to pick/drop).
      3. Computes the BFS next action toward the current target cell.

    Phase sequencing
    ────────────────
      PLAN  → choose optimal pickup order (P1-first vs P2-first costs compared)
      PH1   → navigate to first passenger
      PH1_P → execute Pickup (action 4) when on cell
      PH2   → navigate to first passenger's destination
      PH2_D → execute Dropoff (action 5) when on cell
      PH3   → navigate to second passenger
      PH3_P → execute Pickup (action 4) when on cell
      PH4   → navigate to second passenger's destination
      PH4_D → execute Dropoff (action 5) when on cell

    Route is recomputed fresh every step — no stale pre-queued action lists.
    This sidesteps all synchronisation issues between FSM and env state.
    """

    LOCS = [(0, 0), (0, 4), (4, 0), (4, 3)]   # R=0, G=1, Y=2, B=3
    ROWS = 5
    COLS  = 5

    # Walls between horizontally adjacent cells (leftmost cell is key)
    _WALLS = frozenset({
        ((0, 1), (0, 2)), ((1, 1), (1, 2)), ((2, 1), (2, 2)),
        ((3, 0), (3, 1)), ((4, 0), (4, 1)),
        ((3, 2), (3, 3)), ((4, 2), (4, 3)),
    })

    def __init__(self, action_space_size, state_space_size=None, **kwargs):
        super().__init__(action_space_size, state_space_size)
        self._adj  = self._build_adj()
        self._order = []   # [idx_first (1 or 2), idx_second (1 or 2 or None)]
        self._phase = 0    # 0=plan, 1=go-first, 2=go-dest-first, 3=go-second, 4=go-dest-second

    # ------------------------------------------------------------------ #
    #  Grid helpers                                                        #
    # ------------------------------------------------------------------ #

    @classmethod
    def _wall_between(cls, a, b):
        if a[1] > b[1]:
            a, b = b, a
        return (a, b) in cls._WALLS

    def _build_adj(self):
        adj = {}
        for r in range(self.ROWS):
            for c in range(self.COLS):
                nbrs = []
                if r < 4: nbrs.append((0, (r+1, c)))
                if r > 0: nbrs.append((1, (r-1, c)))
                if c < 4 and not self._wall_between((r,c),(r,c+1)):
                    nbrs.append((2, (r, c+1)))
                if c > 0 and not self._wall_between((r,c),(r,c-1)):
                    nbrs.append((3, (r, c-1)))
                adj[(r, c)] = nbrs
        return adj

    def _bfs_next(self, src, dst):
        """Returns the single next action to take to go from src toward dst (BFS optimal)."""
        if src == dst:
            return None
        frontier = deque([(src, None)])
        visited  = {src}
        while frontier:
            cell, first_action = frontier.popleft()
            for action, nxt in self._adj[cell]:
                if nxt == dst:
                    return first_action if first_action is not None else action
                if nxt not in visited:
                    visited.add(nxt)
                    frontier.append((nxt, first_action if first_action is not None else action))
        return 0   # fallback (disconnected grid — shouldn't happen)

    def _bfs_cost(self, src, dst):
        """Returns BFS distance between any two cells."""
        if src == dst:
            return 0
        frontier = deque([(src, 0)])
        visited  = {src}
        while frontier:
            cell, dist = frontier.popleft()
            for _, nxt in self._adj[cell]:
                if nxt == dst:
                    return dist + 1
                if nxt not in visited:
                    visited.add(nxt)
                    frontier.append((nxt, dist + 1))
        return 999

    # ------------------------------------------------------------------ #
    #  Planning                                                            #
    # ------------------------------------------------------------------ #

    def _plan(self, taxi_pos, p1_loc, p1_dest, p2_loc, p2_dest):
        """
        Choose better pickup ordering by comparing total BFS cost.
        Returns [first_passenger_idx, second_passenger_idx].
        """
        pos1 = self.LOCS[p1_loc]
        dst1 = self.LOCS[p1_dest]
        pos2 = self.LOCS[p2_loc]
        dst2 = self.LOCS[p2_dest]

        # P1 → P1_dest → P2 → P2_dest
        cost_p1 = (self._bfs_cost(taxi_pos, pos1) +
                   self._bfs_cost(pos1, dst1) +
                   self._bfs_cost(dst1, pos2) +
                   self._bfs_cost(pos2, dst2))

        # P2 → P2_dest → P1 → P1_dest
        cost_p2 = (self._bfs_cost(taxi_pos, pos2) +
                   self._bfs_cost(pos2, dst2) +
                   self._bfs_cost(dst2, pos1) +
                   self._bfs_cost(pos1, dst1))

        return [1, 2] if cost_p1 <= cost_p2 else [2, 1]

    # ------------------------------------------------------------------ #
    #  FSM helpers                                                         #
    # ------------------------------------------------------------------ #

    def _p_loc(self, env, idx):
        return env.env.p1_loc if idx == 1 else env.env.p2_loc

    def _p_dest(self, env, idx):
        return env.env.p1_dest if idx == 1 else env.env.p2_dest

    def reset_episode(self):
        self._phase = 0
        self._order = []

    # ------------------------------------------------------------------ #
    #  Main action selection                                               #
    # ------------------------------------------------------------------ #

    def get_action(self, state, explore=False, env=None, valid_actions_mask=None, **kwargs):
        """
        Returns the next optimal action.
        Requires env (TaxiEnvironmentSimulator) to read internal state.
        """
        if env is None:
            return np.random.randint(4)

        taxi_pos = (env.env.taxi_row, env.env.taxi_col)
        p1_loc   = env.env.p1_loc
        p1_dest  = env.env.p1_dest
        p2_loc   = env.env.p2_loc
        p2_dest  = env.env.p2_dest

        # ── Phase 0 : Plan ───────────────────────────────────────────────
        if self._phase == 0:
            if p1_loc == 5 and p2_loc == 5:
                return 0   # Nothing to do

            if p1_loc == 5:
                # Only P2 remains
                self._order = [2, None]
                self._phase = 3
            elif p2_loc == 5:
                # Only P1 remains
                self._order = [1, None]
                self._phase = 1
            elif p1_loc == 4:
                # P1 already in taxi (curriculum stage 2)
                self._order = [1, 2]
                self._phase = 2
            elif p2_loc == 4:
                # P2 already in taxi
                self._order = [2, 1]
                self._phase = 4
            else:
                # Normal: plan optimal order
                self._order = self._plan(taxi_pos, p1_loc, p1_dest, p2_loc, p2_dest)
                self._phase = 1

        first  = self._order[0] if len(self._order) > 0 else None
        second = self._order[1] if len(self._order) > 1 else None

        # Re-read after possible phase change
        taxi_pos = (env.env.taxi_row, env.env.taxi_col)

        # ── Phase 1 : Navigate to first passenger ────────────────────────
        if self._phase == 1 and first is not None:
            loc = self._p_loc(env, first)
            if loc == 4:
                # Already picked up → skip to delivery
                self._phase = 2
            elif loc == 5:
                # Already delivered → jump to second
                self._phase = 3
            else:
                target = self.LOCS[loc]
                if taxi_pos == target:
                    self._phase = 2   # Will be picked up next call... no:
                    return 4          # Pickup NOW
                return self._bfs_next(taxi_pos, target)

        # ── Phase 2 : Navigate to first passenger's destination ──────────
        if self._phase == 2 and first is not None:
            loc  = self._p_loc(env, first)
            dest = self._p_dest(env, first)
            if loc == 5:
                # Delivered — advance
                self._phase = 3
            elif loc != 4:
                # Somehow not in taxi anymore — go re-pickup
                self._phase = 1
                target = self.LOCS[loc]
                return self._bfs_next(taxi_pos, target)
            else:
                # Passenger in taxi — navigate to destination
                target = self.LOCS[dest]
                if taxi_pos == target:
                    self._phase = 3
                    return 5   # Dropoff NOW
                return self._bfs_next(taxi_pos, target)

        # ── Phase 3 : Navigate to second passenger ───────────────────────
        if self._phase == 3 and second is not None:
            loc = self._p_loc(env, second)
            if loc == 4:
                self._phase = 4
            elif loc == 5:
                return 0   # All done
            else:
                target = self.LOCS[loc]
                if taxi_pos == target:
                    self._phase = 4
                    return 4   # Pickup NOW
                return self._bfs_next(taxi_pos, target)

        # ── Phase 4 : Navigate to second passenger's destination ─────────
        if self._phase == 4 and second is not None:
            loc  = self._p_loc(env, second)
            dest = self._p_dest(env, second)
            if loc == 5:
                return 0   # All done
            elif loc != 4:
                self._phase = 3
                target = self.LOCS[loc]
                return self._bfs_next(taxi_pos, target)
            else:
                target = self.LOCS[dest]
                if taxi_pos == target:
                    return 5   # Dropoff NOW
                return self._bfs_next(taxi_pos, target)

        return 0   # Idle fallback

    # ------------------------------------------------------------------ #
    #  Runner compatibility                                                #
    # ------------------------------------------------------------------ #

    def update(self, state, action, reward, next_state, done, **kwargs):
        if done:
            self.reset_episode()
        return None, None

    def on_episode_end(self, episode):
        self.reset_episode()
