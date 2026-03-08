import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
from src.single_passenger.main import main
if __name__ == "__main__":
    # monkey patch sys.argv
    sys.argv = ["main.py", "--mode", "time_limited", "--agent", "dqn", "--episodes", "1000", "--disable_final_render"]
    main()
