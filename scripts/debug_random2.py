from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
import random

env = MultiPassengerTaxiEnv()
for ep in range(3):
    env.reset()
    start_r, start_c = env.taxi_row, env.taxi_col
    for step in range(100):
        action = random.randint(0,5)
        env.step(action)
    print(f"Started at ({start_r}, {start_c}), now at ({env.taxi_row}, {env.taxi_col})")
