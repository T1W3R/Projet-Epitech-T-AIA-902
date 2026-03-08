# Taxi Driver Reinforcement Learning Project

This project solves the `Taxi-v3` environment from Gymnasium using various Reinforcement Learning algorithms.

## Project Structure

- `src/agents/`: Contains all agent implementations separated by algorithm family.
  - `random/`: Brute force / random approaches.
  - `rule_based/`: Heuristics implementations.
  - `tabular/`: Q-Learning, SARSA, Monte Carlo.
  - `deep/`: Deep Q-Networks.
- `src/core/`: Contains the environment wrapper and the unified execution runner.
- `src/utils/`: Contains metric trackers and visualization tools.
- `src/main.py`: Entry point of the application.

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

You can run the application in two modes: `user` and `time_limited`.

```bash
# Example
python src/main.py --mode user --agent q_learning --episodes 1000
```
