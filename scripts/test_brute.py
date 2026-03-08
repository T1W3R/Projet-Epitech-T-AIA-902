from src.multi_passenger.core.environment import MultiPassengerTaxiEnv
import random

env = MultiPassengerTaxiEnv()
success_p1 = 0
success_all = 0
for ep in range(100):
    env.reset()
    for step in range(10000): # max 10k steps
        state, reward, done, truncated, _ = env.step(random.randint(0,5))
        if env.p1_loc == 5 and success_p1 == 0:
            success_p1 += 1
            print(f"P1 delivered at step {step}!")
        if done:
            success_all += 1
            break
print(f"Success P1: {success_p1}, Success All: {success_all}")
