import torch
from src.multi_passenger.core.environment import MultiPassengerTaxiEnv

env = MultiPassengerTaxiEnv()

# Test state 0 to 14399
def decode_pytorch(state_tensor):
    i = state_tensor.clone()
    p2_dest = i % 4
    i = torch.div(i, 4, rounding_mode='floor')
    p2_loc = i % 6
    i = torch.div(i, 6, rounding_mode='floor')
    p1_dest = i % 4
    i = torch.div(i, 4, rounding_mode='floor')
    p1_loc = i % 6
    i = torch.div(i, 6, rounding_mode='floor')
    taxi_col = i % 5
    i = torch.div(i, 5, rounding_mode='floor')
    taxi_row = i
    return [taxi_row.item(), taxi_col.item(), p1_loc.item(), p1_dest.item(), p2_loc.item(), p2_dest.item()]

errors = 0
for i in range(14400):
    env_decoded = env.decode(i)
    pt_decoded = decode_pytorch(torch.tensor(i, dtype=torch.long))
    if env_decoded != pt_decoded:
        errors += 1

print(f"Errors found: {errors}")
