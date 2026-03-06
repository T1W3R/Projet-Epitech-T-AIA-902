import os
import csv
import json
from datetime import datetime, UTC
import numpy as np

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def save_experiment_results(
    algorithm,
    nb_episodes,
    max_steps,
    total_steps,
    total_rewards,
    results_dir="results",
    results_file="results_summary.csv",
    extra=None,
):
    """
    Sauvegarde la summary (CSV append) et l'historique complet (JSON).
    """
    _ensure_dir(results_dir)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    exp_id = f"{algorithm}_{timestamp}"

    summary = {
        "id": exp_id,
        "timestamp": timestamp,
        "algorithm": algorithm,
        "nb_episodes": nb_episodes,
        "max_steps": max_steps,
        "episodes_finished": len(total_steps),

        # Statistiques sur le nombre d'étapes
        "mean_steps": float(np.mean(total_steps)) if total_steps else None,
        "std_steps": float(np.std(total_steps)) if total_steps else None,
        "min_steps": int(np.min(total_steps)) if total_steps else None,
        "max_steps_episode": int(np.max(total_steps)) if total_steps else None,
        
        # Statistiques sur les récompenses
        "mean_reward": float(np.mean(total_rewards)) if total_rewards else None,
        "std_reward": float(np.std(total_rewards)) if total_rewards else None,
        "min_reward": float(np.min(total_rewards)) if total_rewards else None,
        "max_reward": float(np.max(total_rewards)) if total_rewards else None,
    }

    if extra:
        summary["extra"] = extra

    # CSV summary (append)
    csv_path = os.path.join(results_dir, results_file)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(summary.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(summary)

    # JSON full history
    json_path = os.path.join(results_dir, f"{exp_id}_full.json")
    with open(json_path, "w") as jf:
        json.dump({"summary": summary, "steps": total_steps, "rewards": total_rewards}, jf, indent=2)

    return csv_path, json_path
