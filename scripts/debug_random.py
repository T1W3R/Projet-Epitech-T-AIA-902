from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
import random

env = MultiPassengerTaxiEnv()
steps_to_pickup = []
for ep in range(100):
    env.reset()
    for step in range(2000):
        action = random.randint(0,5)
        env.step(action)
        if env.p1_loc == 4: # picked up!
            steps_to_pickup.append(step+1)
            break

print(f"Average steps to pick up P1 with random actions: {sum(steps_to_pickup)/len(steps_to_pickup) if steps_to_pickup else 'INF'} (success rate: {len(steps_to_pickup)}/100)")
