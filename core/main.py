"""
Taxi Driver: Solve Taxi-v3 (Gymnasium) with Q-Learning.

Entry point. Supports two modes:
  - user: Interactive; user provides hyperparameters and runs train + test.
  - auto: Time-limited optimization placeholder (for future use).
"""

import argparse
import os
import sys
import threading
import time
from collections.abc import Callable

import gymnasium as gym

try:
    import pygame
except ImportError:
    pygame = None

from core.agents.tabular.q_learning import (
    QLearningAgent,
    train_agent as q_train_agent,
    get_training_metrics as q_get_training_metrics,
    test_agent as q_test_agent,
    get_evaluation_metrics as q_get_evaluation_metrics,
)
from core.agents.tabular.q_learning.train import TAXI_ACTION_NAMES, _print_grid_with_stats
from core.agents.random.brute_force import (
    RandomAgent,
    train_agent as b_train_agent,
    get_training_metrics as b_get_training_metrics,
    test_agent as b_test_agent,
    get_evaluation_metrics as b_get_evaluation_metrics,
)
from core.agents.rule_based.heuristic import (
    HeuristicAgent,
    train_agent as h_train_agent,
    get_training_metrics as h_get_training_metrics,
    test_agent as h_test_agent,
    get_evaluation_metrics as h_get_evaluation_metrics,
)
from core.utils.utils import plot_training_summary
from core.utils.pygame_stats import PygameStatsWindow


ENV_ID = "Taxi-v3"
# Valeurs prédéfinies pour le délai d'affichage (secondes) : MIN (0) + 3 valeurs
PRESET_DELAYS: list[float] = [0.0, 0.02, 0.4]


def _format_demo_stats(episode: int, num_episodes: int, step: int, total_reward: float, last_action: int) -> list[str]:
    """Stats for demo (greedy only: no epsilon/exploration)."""
    action_name = TAXI_ACTION_NAMES[last_action] if 0 <= last_action < len(TAXI_ACTION_NAMES) else str(last_action)
    return [
        "--- Demo ---",
        f"Episode   : {episode} / {num_episodes}",
        f"Tour      : {step}",
        f"Reward    : {total_reward:.0f}",
        f"Mode      : Exploitation",
        f"Dernière  : {action_name}",
    ]


def _run_render_demo(
    agent: QLearningAgent,
    action_size: int,
    num_episodes: int,
    step_delay: float,
    seed: int | None,
    use_window: bool = False,
    stats_window: PygameStatsWindow | None = None,
    control: dict | None = None,
    check_input: Callable[[dict], None] | None = None,
) -> gym.Env | None:
    """
    Run demo episodes.

    - use_window=True  → fenêtre pygame (map + infos, contrôles Pause / Quitter / délai).
    - use_window=False → rendu terminal ansi (avec contrôles clavier si disponibles).

    Returns the demo env when use_window and stats_window was provided (caller must close it
    after the window is closed, to avoid pygame.quit() closing the window).
    """
    if use_window:
        env = gym.make(ENV_ID, render_mode="rgb_array")
        obs, _ = env.reset(seed=seed)
        try:
            frame = env.render()
            frame_shape = frame.shape if frame is not None and hasattr(frame, "shape") else None
        except Exception:
            frame_shape = None
        demo_stats_window = stats_window
        if demo_stats_window is None:
            try:
                demo_stats_window = PygameStatsWindow(frame_shape=frame_shape)
            except RuntimeError:
                env.close()
                return
    else:
        env = gym.make(ENV_ID, render_mode="ansi")
        demo_stats_window = None

    if hasattr(agent, "set_epsilon"):
        agent.set_epsilon(0.0)
    try:
        for ep in range(num_episodes):
            if control and control.get("quit"):
                return
            obs, _ = env.reset(seed=seed)
            state = int(obs)
            total_reward = 0.0
            step_count = 0
            last_action = 0
            while True:
                if control and check_input is not None:
                    check_input(control)
                if control and control.get("quit"):
                    return

                action = agent.choose_action(state, explore=False)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                last_action = action
                state = int(next_obs)
                total_reward += reward
                step_count += 1

                action_name = TAXI_ACTION_NAMES[last_action] if 0 <= last_action < len(TAXI_ACTION_NAMES) else str(last_action)
                current_delay = control.get("delay", step_delay) if control else step_delay

                if use_window and demo_stats_window is not None:
                    stats_dict = {
                        "title": "--- Demo ---",
                        "episode": f"{ep + 1} / {num_episodes}",
                        "step": step_count,
                        "reward": total_reward,
                        "mode": "Exploitation",
                        "last_action": action_name,
                        "delay": current_delay,
                    }
                    demo_stats_window.update(stats_dict, env=env, control=control, agent=agent)
                else:
                    stats = _format_demo_stats(ep + 1, num_episodes, step_count, total_reward, last_action)
                    _print_grid_with_stats(env, stats, _clear_terminal)

                if current_delay > 0:
                    time.sleep(current_delay)

                if control:
                    while control.get("pause") and not control.get("quit"):
                        if use_window and demo_stats_window is not None:
                            stats_dict = {
                                "title": "--- Demo ---",
                                "episode": f"{ep + 1} / {num_episodes}",
                                "step": step_count,
                                "reward": total_reward,
                                "mode": "Exploitation",
                                "last_action": action_name,
                                "delay": current_delay,
                            }
                            demo_stats_window.update(stats_dict, env=env, control=control, agent=agent)
                        if check_input is not None:
                            check_input(control)
                        if control.get("quit"):
                            return
                        time.sleep(0.05)

                if terminated or truncated:
                    break

            if not use_window:
                stats = _format_demo_stats(ep + 1, num_episodes, step_count, total_reward, last_action)
                _print_grid_with_stats(env, stats, _clear_terminal)
            print(f"  Demo episode {ep + 1}/{num_episodes}: reward = {total_reward:.0f}")
    finally:
        # Ne pas fermer l'env de la démo ici si on réutilise la fenêtre du training :
        # env.close() appelle pygame.quit() (Taxi-v3) et fermerait la fenêtre. Le caller fermera l'env après.
        if not (use_window and stats_window is not None):
            env.close()
        if demo_stats_window is not None and stats_window is None:
            demo_stats_window.close()
    return env if (use_window and stats_window is not None) else None


def _clear_terminal() -> None:
    """Clear terminal for next frame (cross-platform)."""
    if sys.platform == "win32":
        os.system("cls")
    else:
        os.system("clear")


def _make_terminal_input_checker():
    """
    Returns a check_input(control) callable for terminal pause/quit.
    On Windows uses msvcrt (non-blocking); on Unix returns None (use thread instead).
    """
    if sys.platform != "win32":
        return None
    try:
        import msvcrt
    except ImportError:
        return None

    def check_input(control: dict) -> None:
        if not msvcrt.kbhit():
            return
        try:
            ch = msvcrt.getch()
            # Space = 0x20, Backspace = 0x08
            if ch == b" " or ch == 32:
                control["pause"] = not control.get("pause", False)
                return
            if ch == b"\x08" or ch == 8:
                control["quit"] = True
                return
            # Flèches (sous Windows: 0xe0 ou 0x00 puis code)
            if ch in (b"\xe0", b"\x00") and msvcrt.kbhit():
                ch2 = msvcrt.getch()
                if ch2 in (b"K", b"\x4b"):  # Gauche
                    idx = int(control.get("delay_idx", 0))
                    idx = max(0, idx - 1)
                    control["delay_idx"] = idx
                    control["delay"] = PRESET_DELAYS[idx]
                elif ch2 in (b"M", b"\x4d"):  # Droite
                    idx = int(control.get("delay_idx", 0))
                    idx = min(len(PRESET_DELAYS) - 1, idx + 1)
                    control["delay_idx"] = idx
                    control["delay"] = PRESET_DELAYS[idx]
        except Exception:
            pass

    return check_input


def _start_terminal_input_thread(control: dict) -> None:
    """Start a daemon thread that reads keys (Espace = pause, Effacer = quitter) on Unix."""
    def run() -> None:
        try:
            import termios
            import tty
        except ImportError:
            return
        fd = sys.stdin.fileno()
        try:
            old = termios.tcgetattr(fd)
        except Exception:
            return
        try:
            tty.setraw(fd)
            while not control.get("quit"):
                try:
                    c = sys.stdin.read(1)
                except (EOFError, KeyboardInterrupt):
                    break
                if c == " ":
                    control["pause"] = not control.get("pause", False)
                elif c in ("\x08", "\x7f"):  # Backspace
                    control["quit"] = True
                    break
                elif c == "\x1b":  # Début séquence flèche
                    c2 = sys.stdin.read(1)
                    c3 = sys.stdin.read(1)
                    if c2 == "[" and c3 == "D":  # Gauche
                        idx = int(control.get("delay_idx", 0))
                        idx = max(0, idx - 1)
                        control["delay_idx"] = idx
                        control["delay"] = PRESET_DELAYS[idx]
                    elif c2 == "[" and c3 == "C":  # Droite
                        idx = int(control.get("delay_idx", 0))
                        idx = min(len(PRESET_DELAYS) - 1, idx + 1)
                        control["delay_idx"] = idx
                        control["delay"] = PRESET_DELAYS[idx]
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                pass

    t = threading.Thread(target=run, daemon=True)
    t.start()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Taxi Driver: Q-Learning on Gymnasium Taxi-v3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Hyperparameters
    parser.add_argument("--alpha", type=float, default=0.1, help="Learning rate.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Initial exploration (epsilon).")
    parser.add_argument("--episodes", type=int, default=5000, help="Number of training episodes.")
    parser.add_argument("--test-episodes", type=int, default=100, help="Number of evaluation episodes (no render).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument(
        "--agent",
        type=str,
        nargs="?",
        default="Q",
        const="Q",
        choices=["B", "Q", "R", "b", "q", "r"],
        metavar="B|Q|R",
        help="Agent to run: B=brute force, Q=Q-learning, R=heuristic (default: Q if omitted or no value).",
    )
    # Visual & output
    parser.add_argument(
        "--render",
        nargs="?",
        const="pygame",
        default=None,
        choices=["pygame", "terminal"],
        metavar="pygame|terminal",
        help="Visual during training: pygame (window) or terminal (ansi). Default pygame if --render is used with no value.",
    )
    parser.add_argument(
        "--demo",
        nargs="*",
        default=None,
        metavar=("pygame|terminal", "N"),
        help="After training, run N demo episodes with visual (greedy). First arg: pygame or terminal (default pygame). Second: episodes (default 3). Example: --demo pygame 5.",
    )
    parser.add_argument("--plot", action="store_true", help="Display training curves (reward, steps, epsilon).")
    parser.add_argument("--benchmark", action="store_true", help="Run random agent baseline and compare.")
    args = parser.parse_args()
    args.agent = (args.agent or "Q").upper()
    # Normaliser --demo : None = pas de demo, [] = pygame 3, ['pygame'] = pygame 3, ['terminal'] = terminal 3, ['5'] = pygame 5, ['terminal','5'] = terminal 5
    if args.demo is not None:
        demo_list = args.demo
        if len(demo_list) == 0:
            args.demo_mode, args.demo_episodes = "pygame", 3
        elif len(demo_list) == 1:
            if demo_list[0].lower() in ("pygame", "terminal"):
                args.demo_mode, args.demo_episodes = demo_list[0].lower(), 3
            else:
                args.demo_mode, args.demo_episodes = "pygame", int(demo_list[0])
        else:
            args.demo_mode = demo_list[0].lower() if demo_list[0].lower() in ("pygame", "terminal") else "pygame"
            args.demo_episodes = int(demo_list[1])
    else:
        args.demo_mode = None
        args.demo_episodes = None
    return args


def run_user_mode(args: argparse.Namespace) -> None:
    """
    User mode: train, evaluate, optionally plot, benchmark, and/or run demo.
    """
    render_mode = getattr(args, "render", None)  # None | "pygame" | "terminal"
    render_window = render_mode == "pygame"
    render_terminal = render_mode == "terminal"
    stats_window: PygameStatsWindow | None = None
    stats_callback = None
    control: dict | None = None
    check_input = None

    if render_window or render_terminal:
        # Délai initial : 0.4 s (index 2)
        default_delay_idx = 2
        control = {
            "pause": False,
            "quit": False,
            "delay_idx": default_delay_idx,
            "delay": PRESET_DELAYS[default_delay_idx],
        }
    if render_window:
        env = gym.make(ENV_ID, render_mode="rgb_array")
        obs, _ = env.reset(seed=args.seed)
        try:
            frame = env.render()
            frame_shape = frame.shape if frame is not None and hasattr(frame, "shape") else None
        except Exception:
            frame_shape = None
        try:
            stats_window = PygameStatsWindow(frame_shape=frame_shape)
            stats_callback = lambda s, e, c, a=None: stats_window.update(s, e, c, a)
        except RuntimeError as e:
            env.close()
            raise SystemExit(str(e)) from None
    elif render_terminal:
        env = gym.make(ENV_ID, render_mode="ansi")
        check_input = _make_terminal_input_checker()
        if check_input is None:
            print("  Commandes terminal: Espace = pause/reprise, Effacer = quitter, ← → = délai.")
            _start_terminal_input_thread(control)
        else:
            print("  Commandes terminal: Espace = pause/reprise, Effacer = quitter, ← → = délai.")
    else:
        env = gym.make(ENV_ID)

    state_size = env.observation_space.n
    action_size = env.action_space.n

    use_q = args.agent == "Q"
    use_heuristic = args.agent == "R"
    if use_q:
        agent = QLearningAgent(
            state_size=state_size,
            action_size=action_size,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
            seed=args.seed,
        )
        train_agent = q_train_agent
        get_training_metrics = q_get_training_metrics
        test_agent = q_test_agent
        get_evaluation_metrics = q_get_evaluation_metrics
    elif use_heuristic:
        agent = HeuristicAgent(action_size=action_size, seed=args.seed)
        train_agent = h_train_agent
        get_training_metrics = h_get_training_metrics
        test_agent = h_test_agent
        get_evaluation_metrics = h_get_evaluation_metrics
    else:
        agent = RandomAgent(action_size=action_size, seed=args.seed)
        train_agent = b_train_agent
        get_training_metrics = b_get_training_metrics
        test_agent = b_test_agent
        get_evaluation_metrics = b_get_evaluation_metrics

    step_delay_train = PRESET_DELAYS[control["delay_idx"]] if (render_window or render_terminal) else 0.0
    render_ansi_train = render_terminal

    agent_name = "Q-Learning" if use_q else ("heuristic" if use_heuristic else "brute force")
    print(f"Training {agent_name} agent...")
    if render_window:
        print("  (rendu fenêtre pygame : map + infos + boutons Pause / Quitter / délai)")
    elif render_terminal:
        print("  (rendu terminal : Espace = pause, Effacer = quitter, ← → = délai)")
    if use_q:
        print(f"  alpha={args.alpha}, gamma={args.gamma}, epsilon={args.epsilon}, episodes={args.episodes}")
    else:
        print(f"  episodes={args.episodes}")
    if control is not None:
        control["pause"] = False
        control["quit"] = False
    train_kw: dict = {
        "agent": agent,
        "env": env,
        "num_episodes": args.episodes,
        "verbose": True,
        "seed": args.seed,
        "step_delay": step_delay_train,
        "render_ansi": render_ansi_train,
        "stats_callback": stats_callback,
        "control": control,
        "check_input": check_input,
    }
    if use_q:
        train_kw["epsilon_decay"] = 0.995
        train_kw["min_epsilon"] = 0.01
    rewards, steps, epsilons, stopped_early = train_agent(**train_kw)
    mean_reward, mean_steps, success_rate = get_training_metrics(rewards, steps, window=100)
    print(f"\nTraining (last 100 episodes): mean reward = {mean_reward:.2f}, mean steps = {mean_steps:.1f}, success rate = {success_rate:.1%}")

    # Si l'utilisateur a demandé à quitter pendant l'entraînement, on arrête ici.
    if control is not None and control.get("quit"):
        env.close()
        if stats_window is not None:
            stats_window.close()
            stats_window = None
        print("\nArrêt demandé (quit).")
        return

    if args.plot:
        plot_training_summary(rewards, steps, smoothing_window=100, epsilons=epsilons if use_q else None)

    # Evaluation: no render (fast)
    print(f"\nEvaluating {agent_name} agent (greedy, no exploration)...")
    test_rewards, test_steps = test_agent(
        agent,
        env,
        num_episodes=args.test_episodes,
        seed=args.seed,
        step_delay=0.0,
        render_ansi=False,
    )
    mean_test_r, mean_test_s, test_success_rate = get_evaluation_metrics(test_rewards, test_steps)
    print(f"Test: mean reward = {mean_test_r:.2f}, mean steps = {mean_test_s:.1f}, success rate = {test_success_rate:.1%}")

    if args.benchmark:
        if use_q:
            print("\nBenchmarking random (brute-force) agent...")
            other_agent = RandomAgent(action_size=action_size, seed=args.seed)
            other_test_agent = b_test_agent
            other_get_eval = b_get_evaluation_metrics
            other_name = "Random (brute force)"
        else:
            print("\nBenchmarking Q-Learning agent...")
            other_agent = QLearningAgent(
                state_size=state_size,
                action_size=action_size,
                alpha=args.alpha,
                gamma=args.gamma,
                epsilon=0.0,
                seed=args.seed,
            )
            other_test_agent = q_test_agent
            other_get_eval = q_get_evaluation_metrics
            other_name = "Q-Learning"
        r_rewards, r_steps = other_test_agent(
            other_agent,
            env,
            num_episodes=args.test_episodes,
            seed=args.seed,
            step_delay=0.0,
            render_ansi=False,
        )
        r_mean_r, r_mean_s, r_success = other_get_eval(r_rewards, r_steps)
        print(f"{other_name}: mean reward = {r_mean_r:.2f}, mean steps = {r_mean_s:.1f}, success rate = {r_success:.1%}")
        print(f"{agent_name} vs {other_name}: reward {mean_test_r:.2f} vs {r_mean_r:.2f}, steps {mean_test_s:.1f} vs {r_mean_s:.1f}, success {test_success_rate:.1%} vs {r_success:.1%}")

    # Ne pas appeler env.close() tant qu'on garde la fenêtre pygame ouverte :
    # Taxi-v3 appelle pygame.quit() dans close(), ce qui désinitialiserait l'affichage.
    if stats_window is None:
        env.close()
    demo_requested = getattr(args, "demo_episodes", None) is not None
    # Fermer la fenêtre pygame avant la démo si la démo est en terminal (on n'en a plus besoin)
    if stats_window is not None and demo_requested and getattr(args, "demo_mode", None) == "terminal":
        stats_window.close()
        stats_window = None
        env.close()

    if demo_requested:
        # Initialiser / réinitialiser les contrôles pour la démo : pause/quit + délai qui repart à 0.4
        default_delay_idx = 2
        if control is None:
            control = {
                "pause": False,
                "quit": False,
                "delay_idx": default_delay_idx,
                "delay": PRESET_DELAYS[default_delay_idx],
            }
        else:
            control["pause"] = False
            control["quit"] = False
            control["delay_idx"] = default_delay_idx
            control["delay"] = PRESET_DELAYS[default_delay_idx]
        if args.demo_mode == "terminal" and check_input is None:
            check_input = _make_terminal_input_checker()
            if check_input is None:
                _start_terminal_input_thread(control)
        n_demo = args.demo_episodes
        use_window = args.demo_mode == "pygame"
        # Démarre toujours à 0.4, mais contrôlable ensuite via les mêmes contrôles que pendant le training
        demo_delay = PRESET_DELAYS[2]  # 0.4
        print(f"\nDemo: {n_demo} épisode(s) avec rendu {args.demo_mode} (greedy), delay={demo_delay}s")
        demo_env = _run_render_demo(
            agent=agent,
            action_size=action_size,
            num_episodes=n_demo,
            step_delay=demo_delay,
            seed=args.seed,
            use_window=use_window,
            stats_window=stats_window if use_window else None,
            control=control,
            check_input=check_input,
        )
    else:
        demo_env = None

    # Si l'utilisateur a appuyé sur Quitter (bouton ou touche) pendant la démo,
    # fermer immédiatement la fenêtre et les environnements.
    if control is not None and control.get("quit"):
        if stats_window is not None:
            stats_window.close()
        env.close()
        if demo_env is not None:
            demo_env.close()
        print("\nArrêt demandé (quit).")
        print("\nDone.")
        return

    if stats_window is not None:
        print("\nFermez la fenêtre pour quitter.")
        quit_requested = False
        while not quit_requested:
            if pygame and pygame.get_init():
                if control is not None:
                    stats_window.process_events(control)
                else:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            quit_requested = True
                            break
                if control is not None and control.get("quit"):
                    quit_requested = True
            else:
                break
            if not quit_requested:
                time.sleep(0.05)
        stats_window.close()
        env.close()
        if demo_env is not None:
            demo_env.close()

    print("\nDone.")


def main() -> None:
    args = parse_args()
    run_user_mode(args)


if __name__ == "__main__":
    main()
