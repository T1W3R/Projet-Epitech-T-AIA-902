#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script d'évaluation 3D (VPython) pour Taxi-Driver.
Supporte macOS Silicon via WebGL.
"""

import os
import sys
import time
import argparse
import pickle
import torch
import numpy as np
from vpython import *

# Append project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.single_passenger.core.environment import TaxiEnvironmentSimulator as SingleEnv
from src.single_passenger.agents.tabular.q_learning_agent import QLearningAgent as SingleQL
from src.single_passenger.agents.tabular.sarsa_agent import SarsaAgent as SingleSarsa
from src.single_passenger.agents.tabular.monte_carlo_agent import MonteCarloAgent as SingleMC
from src.single_passenger.agents.deep.dqn_agent import DQNAgent as SingleDQN
from src.single_passenger.agents.rule_based.rule_based_agent import RuleBasedAgent as SingleRule
from src.single_passenger.agents.random.brute_force_agent import BruteForceAgent as SingleBrute

from src.multi_passenger.core.environment import TaxiEnvironmentSimulator
from src.multi_passenger.agents.tabular.q_learning_agent import QLearningAgent as MultiQL
from src.multi_passenger.agents.tabular.sarsa_agent import SarsaAgent as MultiSarsa
from src.multi_passenger.agents.tabular.monte_carlo_agent import MonteCarloAgent as MultiMC
from src.multi_passenger.agents.deep.dqn_agent import DQNAgent as MultiDQN
from src.multi_passenger.agents.rule_based.rule_based_agent import RuleBasedAgent as MultiRule
from src.multi_passenger.agents.random.brute_force_agent import BruteForceAgent as MultiBrute

def parse_args():
    parser = argparse.ArgumentParser(description="3D Evaluation for trained Taxi Agent (VPython)")
    parser.add_argument("--env", type=str, choices=["single", "multi"], required=True, help="Environment type")
    parser.add_argument("--agent", type=str, required=True, help="Agent type")
    parser.add_argument("--model", type=str, default="", help="Path to the trained model")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument("--speed", type=float, default=2, help="Steps per second")
    return parser.parse_args()

# --- VPython Scene Setup ---
taxi_v = None
passengers_v = []
dest_markers = []
info_label = None

def build_scene(env_type, locs):
    global taxi_v, passengers_v, dest_markers, info_label
    
    scene = canvas(title=f'Taxi Driver 3D - {env_type}', width=1000, height=700, center=vector(2, 0, 2))
    scene.background = color.gray(0.1)
    
    def reset_camera(b):
        scene.camera.pos = vector(3.5, 2.0, 3.5)
        scene.forward = vector(-1.0, -0.8, -1.0)
        scene.center = vector(2, 0, 2)
    
    # Initial set
    reset_camera(None)
    
    # Reset Button (placed in the control area below the canvas by default in VPython)
    button(bind=reset_camera, text="Reset Caméra")
    
    # Grid 5x5
    box(pos=vector(2, -0.1, 2), size=vector(5, 0.1, 5), color=color.gray(0.3))
    
    # Landmarks colors: 0: Red, 1: Green, 2: Yellow, 3: Blue
    landmark_colors = [color.red, color.green, color.yellow, color.blue]
    for i, loc in enumerate(locs):
        # Destination plate
        dest_markers.append(cylinder(pos=vector(loc[1], 0, loc[0]), axis=vector(0, 0.05, 0), radius=0.45, color=landmark_colors[i], opacity=0.2))
    
    # Walls (standard topology)
    # (row, col) marks wall to the right
    walls_v = [
        (0, 1), (1, 1), (3, 0), (4, 0), (3, 2), (4, 2)
    ]
    for r, c in walls_v:
        box(pos=vector(c + 0.5, 0.15, r), size=vector(0.1, 0.4, 1), color=color.gray(0.6))
    
    # Outer borders
    box(pos=vector(2, 0.15, -0.5), size=vector(5.1, 0.4, 0.1), color=color.gray(0.8)) # top
    box(pos=vector(2, 0.15, 4.5), size=vector(5.1, 0.4, 0.1), color=color.gray(0.8)) # bottom
    box(pos=vector(-0.5, 0.15, 2), size=vector(0.1, 0.4, 5.1), color=color.gray(0.8)) # left
    box(pos=vector(4.5, 0.15, 2), size=vector(0.1, 0.4, 5.1), color=color.gray(0.8)) # right

    # Agent
    taxi_v = box(pos=vector(0, 0.3, 0), size=vector(0.7, 0.5, 0.7), color=color.yellow, emissive=True)
    
    # Passengers (Humanoids: Cylinder body + Sphere head)
    def create_humanoid(pos, col):
        # We don't use 'compound' directly to allow easy individual member movement if needed, 
        # but we'll group them in an object for easy pos updates.
        body = cylinder(pos=vector(0, 0, 0), axis=vector(0, 0.4, 0), radius=0.15, color=col)
        head = sphere(pos=vector(0, 0.5, 0), radius=0.12, color=col)
        return {"body": body, "head": head, "color": col}

    # Placeholder passengers (colors will be updated in update_visuals)
    passengers_v.append(create_humanoid(vector(0,0,0), color.white))
    if env_type == "multi":
        passengers_v.append(create_humanoid(vector(0,0,0), color.white))
    
    info_label = label(pos=vector(2, 7, 2), text="", height=20, border=4, font='sans')

def update_visuals(env, config):
    global taxi_v, passengers_v, info_label
    
    unwrapped = env.env.unwrapped if hasattr(env, 'env') else env
    
    if config.env == "single":
        state_i = unwrapped.s
        taxi_r, taxi_c, p1_l, p1_dest = list(unwrapped.decode(state_i))
        p_locs = [p1_l]
        p_dests = [p1_dest]
        taxi_pos = (taxi_r, taxi_c)
    else:
        taxi_r, taxi_c = unwrapped.taxi_row, unwrapped.taxi_col
        p1_l, p2_l = unwrapped.p1_loc, unwrapped.p2_loc
        p1_d, p2_d = unwrapped.p1_dest, unwrapped.p2_dest
        p_locs = [p1_l, p2_l]
        p_dests = [p1_d, p2_d]
        taxi_pos = (taxi_r, taxi_c)

    # Highlight destinations
    for dm in dest_markers:
        dm.opacity = 0.2
        dm.axis = vector(0, 0.05, 0)
    
    for i, p_l in enumerate(p_locs):
        if p_l < 5: # Not delivered
            d_idx = p_dests[i]
            dest_markers[d_idx].opacity = 0.8
            dest_markers[d_idx].axis = vector(0, 0.4, 0) # Make it taller

    # Move Taxi
    taxi_v.pos = vector(taxi_c, 0.3, taxi_r)
    
    # Move Passengers and Update Colors
    landmark_colors = [color.red, color.green, color.yellow, color.blue]
    loc_coords = unwrapped.locs
    for i, p_l in enumerate(p_locs):
        p_obj = passengers_v[i]
        d_idx = p_dests[i]
        p_color = landmark_colors[d_idx]
        
        # Sync color
        p_obj["body"].color = p_color
        p_obj["head"].color = p_color
        
        if p_l < 4: # On ground
            target = loc_coords[p_l]
            new_pos = vector(target[1], 0, target[0])
            p_obj["body"].pos = new_pos
            p_obj["head"].pos = new_pos + vector(0, 0.5, 0)
            p_obj["body"].visible = p_obj["head"].visible = True
        elif p_l == 4: # In taxi
            new_pos = vector(taxi_pos[1], 0.5 + (i*0.4), taxi_pos[0])
            p_obj["body"].pos = new_pos
            p_obj["head"].pos = new_pos + vector(0, 0.5, 0)
            p_obj["body"].visible = p_obj["head"].visible = True
        else: # Delivered
            p_obj["body"].visible = p_obj["head"].visible = False

def init_agent(config):
    if config.env == "single":
        env = SingleEnv(render_mode=None)
        agent_classes = {
            "bruteforce": SingleBrute, "rulebased": SingleRule,
            "qlearning": SingleQL, "sarsa": SingleSarsa,
            "montecarlo": SingleMC, "dqn": SingleDQN
        }
    else:
        env = TaxiEnvironmentSimulator(render_mode=None)
        agent_classes = {
            "bruteforce": MultiBrute, "rulebased": MultiRule,
            "qlearning": MultiQL, "sarsa": MultiSarsa,
            "montecarlo": MultiMC, "dqn": MultiDQN
        }
        
    agent_class = agent_classes.get(config.agent.lower())
    if not agent_class:
        print(f"Agent '{config.agent}' non reconnu.")
        sys.exit(1)
        
    agent = agent_class(env.action_space_size, env.state_space_size, lr=1e-3, gamma=0.99, epsilon=0)
    agent.epsilon = 0 
    
    if config.agent not in ["bruteforce", "rulebased"]:
        if not os.path.exists(config.model):
            print(f"Modèle introuvable : {config.model}")
            sys.exit(1)
            
        if config.agent == "dqn":
            agent.policy_net.load_state_dict(torch.load(config.model, map_location=agent.device, weights_only=True))
            agent.policy_net.eval()
        else:
            with open(config.model, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, np.ndarray):
                    agent.q_table = data
                else: 
                    agent.q_table = data.q_table
    return env, agent

def main():
    config = parse_args()
    print(f"🚀 Initialisation de l'évaluation 3D ({config.env})...")
    
    env, agent = init_agent(config)
    unwrapped = env.env.unwrapped if hasattr(env, 'env') else env
    
    build_scene(config.env, unwrapped.locs)
    
    for ep in range(1, config.episodes + 1):
        obs, _ = env.reset()
        done = False
        step_count = 0
        total_reward = 0
        
        update_visuals(env, config)
        
        while not done:
            rate(config.speed)
            
            if config.env == "multi":
                state = env.get_features() if config.agent == "dqn" else env.get_discrete_state()
            else:
                state = unwrapped.s
            
            valid_mask = env.get_valid_actions() if hasattr(env, 'get_valid_actions') else None
            
            if config.agent == "rulebased":
                action = agent.get_action(state, explore=False, env=env)
            else:
                action = agent.get_action(state, explore=False, valid_actions_mask=valid_mask)
            
            obs, reward, done_env, truncated, _ = env.step(action)
            done = done_env or truncated
            if isinstance(done, tuple): done = done[0]
            
            total_reward += reward
            step_count += 1
            
            info_label.text = (f"EPISODE: {ep}/{config.episodes}\n"
                             f"Steps: {step_count}\n"
                             f"Reward: {total_reward}\n"
                             f"Action: {action}")
            
            update_visuals(env, config)
            
        print(f"Episode {ep} terminé en {step_count} étapes. Reward: {total_reward}")
        time.sleep(1)

    print("✅ Évaluation terminée.")

if __name__ == "__main__":
    main()
