from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent

env = MultiPassengerTaxiEnv()
state, _ = env.reset()

print("Initial Environment State:")
env.render()
print(f"p1_loc: {env.p1_loc}, p2_loc: {env.p2_loc}")

# Test shaping rewards manually:
# Move Taxi to P1
def move_towards(tr, tc, pr, pc):
    if tr < pr: return 0 # south
    if tr > pr: return 1 # north
    if tc < pc: return 2 # east
    if tc > pc: return 3 # west
    return 4 # pickup

for _ in range(20):
    tr, tc = env.taxi_row, env.taxi_col
    pr, pc = env.locs[env.p1_loc] if env.p1_loc < 4 else (0,0)
    
    act = move_towards(tr, tc, pr, pc)
    
    s_next, r, d, t, _ = env.step(act)
    print(f"act: {act}, reward: {r}")
    if env.p1_loc == 4:
        break
