import time
import os
import numpy as np
from tqdm import tqdm


class CurriculumTrainer:
    """
    Orchestrates 4-stage curriculum learning for the multi-passenger DQN.

    Stage 1 — Pickup School:
        Taxi spawns ≤ 3 Manhattan steps from P1. P2 is pre-delivered.
        Goal: learn to navigate → pickup.
        Advance when: mean pickups over last `window` episodes >= pickup_threshold.

    Stage 2 — Delivery School:
        P1 already in taxi. P2 is pre-delivered.
        Goal: learn to navigate → dropoff.
        Advance when: mean dropoffs over last `window` episodes >= dropoff_threshold.

    Stage 2.5 — Transition (Anti Catastrophic Forgetting):
        One passenger at random start, the other pre-delivered.
        Goal: bridge the gap between isolated skills and the full mission.
        Advance when: mean (pickups + dropoffs) / 2 over last `window` episodes >= mix_threshold.

    Stage 3 — Full Mission:
        Both passengers, fully random start. Standard task.
        Runs for the remaining budget of episodes.

    At each stage transition, the agent's `on_stage_advance(from_stage, to_stage)` hook
    is called so that it can snapshot its replay buffer and adjust its LR.
    """

    STAGE_NAMES = {
        1:   "Stage 1   — Pickup School",
        2:   "Stage 2   — Delivery School",
        25:  "Stage 2.5 — Transition",
        3:   "Stage 3   — Full Mission",
    }

    def __init__(
        self,
        env,
        agent,
        metrics,
        episodes_per_stage=500,
        window=50,
        pickup_threshold=0.7,
        dropoff_threshold=0.7,
        mix_threshold=0.6,
    ):
        self.env = env
        self.agent = agent
        self.metrics = metrics
        self.episodes_per_stage = episodes_per_stage
        self.window = window
        self.pickup_threshold = pickup_threshold
        self.dropoff_threshold = dropoff_threshold
        self.mix_threshold = mix_threshold

        # Tracking per stage
        self.stage = 1
        self.stage_history = {1: [], 2: [], 25: [], 3: []}

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _run_episode(self, curriculum_stage, render=False, render_delay=0.5):
        """Runs a single training episode under the given curriculum stage."""
        # Stage 2.5 alternates randomly between Stage 1 and Stage 2 resets
        if curriculum_stage == 25:
            env_stage = np.random.choice([1, 2])
        else:
            env_stage = curriculum_stage

        state, _ = self.env.reset(curriculum_stage=env_stage)
        done = False
        truncated = False
        total_reward = 0
        steps = 0
        pickups = 0
        dropoffs = 0
        invalid_actions = 0
        episode_losses = []
        episode_q_means = []
        episode_q_maxes = []
        episode_q_mins = []

        while not (done or truncated):
            if render:
                output = self.env.render()
                if isinstance(output, str):
                    os.system("clear")
                    print(f"[{self.STAGE_NAMES[curriculum_stage]}]  Step: {steps} | R: {total_reward:.1f}")
                    print(output)
                    time.sleep(render_delay)

            action = self.agent.get_action(state, explore=True)
            next_state, reward, done, truncated, info = self.env.step(action)

            if info.get("successful_pickup"):  pickups += 1
            if info.get("successful_dropoff"): dropoffs += 1
            if info.get("invalid_action"):     invalid_actions += 1

            result = self.agent.update(state, action, reward, next_state, done)
            
            if isinstance(result, dict):
                if 'loss' in result and result['loss'] is not None:
                    episode_losses.append(result['loss'])
                if 'q_mean' in result and result['q_mean'] is not None:
                    episode_q_means.append(result['q_mean'])
                if 'q_max' in result and result['q_max'] is not None:
                    episode_q_maxes.append(result['q_max'])
                if 'q_min' in result and result['q_min'] is not None:
                    episode_q_mins.append(result['q_min'])

            state = next_state
            total_reward += reward
            steps += 1

        return {
            "reward": total_reward,
            "steps": steps,
            "pickups": pickups,
            "dropoffs": dropoffs,
            "invalid_actions": invalid_actions,
            "loss": np.mean(episode_losses) if episode_losses else None,
            "q_mean": np.mean(episode_q_means) if episode_q_means else None,
            "q_max": np.max(episode_q_maxes) if episode_q_maxes else None,
            "q_min": np.min(episode_q_mins) if episode_q_mins else None,
        }

    def _should_advance(self, stage):
        """Returns True if the agent has reached the advancement criterion for the current stage."""
        history = self.stage_history[stage]
        if len(history) < self.window:
            return False
        recent = history[-self.window:]
        if stage == 1:
            return np.mean([h["pickups"] for h in recent]) >= self.pickup_threshold
        elif stage == 2:
            return np.mean([h["dropoffs"] for h in recent]) >= self.dropoff_threshold
        elif stage == 25:
            mixed = np.mean([
                (h["pickups"] + h["dropoffs"]) / 2.0 for h in recent
            ])
            return mixed >= self.mix_threshold
        return False   # Stage 3 never auto-advances

    def _notify_advance(self, from_stage, to_stage):
        """Calls the agent's stage-advance hook if it exists."""
        if hasattr(self.agent, "on_stage_advance"):
            self.agent.on_stage_advance(from_stage, to_stage)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def train(self, total_episodes, render_every=0, render_delay=0.5):
        """
        Runs the full curriculum over `total_episodes` episodes.
        The budget is shared across all stages: each stage runs until its
        criterion is met OR the per-stage episode cap is reached.
        """
        start_time = time.time()
        ep_global = 0

        stage_sequence = [1, 2, 25, 3]

        for stage in stage_sequence:
            self.stage = stage
            stage_name = self.STAGE_NAMES[stage]
            max_stage_eps = self.episodes_per_stage if stage != 3 else (total_episodes - ep_global)

            print(f"\n{'='*60}")
            print(f"  {stage_name}")
            if stage == 1:
                print(f"  Critère : pickups moyens >= {self.pickup_threshold} sur {self.window} épisodes")
            elif stage == 2:
                print(f"  Critère : dropoffs moyens >= {self.dropoff_threshold} sur {self.window} épisodes")
            elif stage == 25:
                print(f"  Critère : (pickups+dropoffs)/2 >= {self.mix_threshold} sur {self.window} épisodes")
            else:
                print(f"  Mission complète — {max_stage_eps} épisodes restants")
            print(f"{'='*60}\n")

            pbar = tqdm(range(max_stage_eps), desc=stage_name)
            advanced = False  # tracks if we already called _notify_advance
            for ep in pbar:
                render = render_every > 0 and (ep + 1) % render_every == 0
                result = self._run_episode(stage, render=render, render_delay=render_delay)

                self.stage_history[stage].append(result)
                self.agent.on_episode_end(ep_global)

                self.metrics.log_episode(
                    reward=result["reward"],
                    steps=result["steps"],
                    true_reward=result["reward"],
                    loss=result["loss"],
                    q_value=result["q_value"],
                    pickups=result["pickups"],
                    dropoffs=result["dropoffs"],
                    invalid_actions=result["invalid_actions"],
                )

                ep_global += 1

                # Live tqdm update
                if ep % 10 == 0:
                    recent = self.stage_history[stage][-self.window:]
                    pbar.set_postfix({
                        "R":    f"{self.metrics.get_mean_reward(window=50):.0f}",
                        "Pick": f"{np.mean([h['pickups'] for h in recent]):.2f}",
                        "Drop": f"{np.mean([h['dropoffs'] for h in recent]):.2f}",
                        "Eps":  f"{getattr(self.agent, 'epsilon', 0):.3f}",
                    })

                # Check advancement criterion
                if stage != 3 and self._should_advance(stage):
                    next_stage = {1: 2, 2: 25, 25: 3}[stage]
                    print(f"\n  ✅ Critère atteint à l'épisode {ep_global} — passage au stage {next_stage} !")
                    self._notify_advance(stage, next_stage)
                    advanced = True
                    break

                if ep_global >= total_episodes:
                    break

            # If we hit the episode cap without reaching the criterion,
            # still notify the agent so it can freeze memory and adjust LR.
            if stage != 3 and not advanced and ep_global < total_episodes:
                next_stage = {1: 2, 2: 25, 25: 3}[stage]
                print(f"\n  ⏭  Cap atteint ({self.episodes_per_stage} épisodes) — passage forcé au stage {next_stage}")
                self._notify_advance(stage, next_stage)

            if ep_global >= total_episodes:
                break

        elapsed = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"  Curriculum terminé en {elapsed:.1f}s ({ep_global} épisodes)")
        print(f"{'='*60}\n")

        return {
            "execution_time_seconds": elapsed,
            "mean_reward": self.metrics.get_mean_reward(),
            "mean_steps": self.metrics.get_mean_steps(),
            "episodes_run": ep_global,
        }
