"""Record measured joint motion with optional causal low-pass filtering of arm targets."""
import sys

import numpy as np

from eval_boundary_slew import EVALUATOR, evaluator_source, save_records


def lowpass_source():
    source = evaluator_source()

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected evaluator source around {old!r}")
        source = source.replace(old, new, 1)

    replace("a = p.parse_args()", '''
p.add_argument("--alpha", type=float, required=True, help="EMA weight of the new arm target (1 disables)")
p.add_argument("--seed", type=int, action="append", help="select public seeds for a preview")
a = p.parse_args()
if not 0 < a.alpha <= 1:
    p.error("--alpha must be in (0, 1].")
if a.n_action_steps is not None and not 1 <= a.n_action_steps <= 50:
    p.error("--n-action-steps must be in [1, 50].")
'''.strip())
    replace('seeds = json.loads((a.seeds_dir / f"{a.task}.json").read_text())["seeds"][: a.episodes]',
            '''public_seeds = json.loads((a.seeds_dir / f"{a.task}.json").read_text())["seeds"]
seeds = a.seed or public_seeds[:a.episodes]
if not seeds or not set(seeds) <= set(public_seeds) or len(seeds) != len(set(seeds)):
    p.error("Use distinct public seeds for the chosen task.")''')
    replace('settings = {"method": "boundary_slew", "policy": str(a.policy_path.resolve()),',
            'settings = {"method": "arm_lowpass", "alpha": a.alpha, "policy": str(a.policy_path.resolve()),')
    replace('"n_action_steps": 50, "arm_rad_per_s": .8}',
            '"n_action_steps": a.n_action_steps or json.loads((a.policy_path / "config.json").read_text())["n_action_steps"]}')
    replace('if (policy.config.chunk_size, policy.config.n_action_steps) != (50, 50):\n'
            '    p.error("The boundary experiment requires a 50-step chunk and 50-step execution interval.")',
            'if (policy.config.chunk_size, policy.config.n_action_steps) != (50, settings["n_action_steps"]):\n'
            '    p.error("LPF evaluation requires a 50-step prediction chunk and the recorded execution interval.")')
    replace('if env.joint_speed != settings["arm_rad_per_s"]:\n'
            '    p.error("Unexpected arm speed in the original environment.")\n'
            'max_delta = env.joint_speed / sim_env.FPS\n', '')
    replace("    requested_actions, limited_frames, joining = [], [], False",
            "    requested_actions, measured_arms = [], []")
    replace('        boundary = steps > 1 and (steps - 1) % policy.config.n_action_steps == 0\n'
            '        env.target[arm_idx], joining = limit_boundary(\n'
            '            desired, env.target[arm_idx], boundary, joining, max_delta)\n'
            '        limited_frames.append(joining)',
            '''        previous = env.target[arm_idx]
        env.target[arm_idx] = previous + a.alpha * (desired - previous)
        measured_arms.append(q[arm_idx].copy())''')
    replace("                        slew_active=np.asarray(limited_frames, dtype=bool),",
            "                        measured_arms=np.asarray(measured_arms, dtype=np.float32),")
    replace('if not a.no_video and (kept["success"] is None or kept["failure"] is None):',
            'if not a.no_video and (a.seed or kept["success"] is None or kept["failure"] is None):')
    replace('        if kept[key] is None and writer.path.exists():',
            '        if (a.seed or kept[key] is None) and writer.path.exists():')
    replace('            kept[key] = dest.name', '            kept[key] = kept[key] or dest.name')
    return source


if __name__ == "__main__":
    code = compile(lowpass_source(), str(EVALUATOR), "exec")
    if sys.argv[1:] == ["--check"]:
        previous = np.array([0., 1.])
        desired = np.array([1., -1.])
        assert np.allclose(previous + .45 * (desired - previous), [.45, .1])
        assert np.array_equal(previous + (desired - previous), desired)
        print("Low-pass, identity control, and evaluator anchors checked.")
    else:
        exec(code, {**globals(), "__file__": str(EVALUATOR)})
