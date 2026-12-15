import os
"""Evaluate the course policy with the oracle arm slew limit at action-chunk transitions."""
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(os.environ.get("RBY1_TRANSFER_ROOT", Path.home() / "lightwheel_rby1_transfer"))
EVALUATOR = PROJECT / "vla_lab/scripts/eval_smolvla.py"


def limit_boundary(requested, previous, boundary, joining, max_delta):
    """Keep the limit active until the requested trajectory can be rejoined."""
    if boundary or joining:
        delta = requested - previous
        if np.any(np.abs(delta) > max_delta):
            return previous + np.clip(delta, -max_delta, max_delta), True
    return requested, False


def save_records(path, rows):
    import json

    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(rows, indent=2) + "\n")
    temp.replace(path)


def evaluator_source():
    source = EVALUATOR.read_text()

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Course evaluator anchor changed: {old!r}")
        source = source.replace(old, new, 1)

    replace("paths.prepare_assets()", '''
import fcntl
lock = (out / ".boundary-slew.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
settings = {"method": "boundary_slew", "policy": str(a.policy_path.resolve()),
            "seeds": seeds, "horizon_steps": horizon, "n_action_steps": 50, "arm_rad_per_s": .8}
settings_path = out / "experiment.json"
if settings_path.is_file():
    if json.loads(settings_path.read_text()) != settings:
        p.error("Use a new output directory for a different experiment.")
elif any(out.glob("episode_seed*.npz")) or (out / "episodes.json").exists():
    p.error("Use a separate output directory for the boundary experiment.")
save_records(settings_path, settings)
paths.prepare_assets()'''.strip())
    replace("pre, post = make_pre_post_processors(", '''
if (policy.config.chunk_size, policy.config.n_action_steps) != (50, 50):
    p.error("The boundary experiment requires a 50-step chunk and 50-step execution interval.")
if env.joint_speed != settings["arm_rad_per_s"]:
    p.error("Unexpected arm speed in the original environment.")
max_delta = env.joint_speed / sim_env.FPS
arm_limits = env.limits[arm_idx]
pre, post = make_pre_post_processors('''.strip())
    replace('results = []\nkept = {"success": None, "failure": None}', '''
records_path = out / "episodes.json"
results = json.loads(records_path.read_text()) if records_path.is_file() else []
assert [r["seed"] for r in results] == seeds[:len(results)]
assert all((out / f"episode_seed{r['seed']}.npz").is_file() for r in results)
kept = {name: next((clip.name for clip in sorted(out.glob(f"{a.task}_{name}_seed*.mp4"))), None)
        for name in ("success", "failure")}'''.strip())
    replace("for i, seed in enumerate(seeds):", "for i, seed in enumerate(seeds[len(results):], start=len(results)):")
    replace("    success, steps, trace, actions = False, 0, [], []",
            "    success, steps, trace, actions = False, 0, [], []\n"
            "    requested_actions, limited_frames, joining = [], [], False")
    replace("        actions.append(act.tolist())\n        env.target[arm_idx] = act[:14]", '''
        requested_actions.append(act.tolist())
        desired = np.clip(act[:14], arm_limits[:, 0], arm_limits[:, 1])
        boundary = steps > 1 and (steps - 1) % policy.config.n_action_steps == 0
        env.target[arm_idx], joining = limit_boundary(
            desired, env.target[arm_idx], boundary, joining, max_delta)
        limited_frames.append(joining)'''.rstrip("\n").lstrip("\n"))
    replace("        env.finger_step()\n        if writer is not None:", '''
        env.finger_step()
        actions.append(np.r_[env.target[arm_idx], act[14:]].tolist())
        if writer is not None:'''.rstrip("\n").lstrip("\n"))
    replace('                        trace=np.array([json.dumps(r) for r in trace]), landmarks=json.dumps(marks), success=success)',
            '''                        raw_actions=np.array(requested_actions, dtype=np.float32),
                        slew_active=np.asarray(limited_frames, dtype=bool),
                        trace=np.array([json.dumps(r) for r in trace]), landmarks=json.dumps(marks), success=success)''')
    replace('    done = sum(r["success"] for r in results)', '''
    save_records(records_path, results)
    done = sum(r["success"] for r in results)'''.lstrip("\n"))
    replace('(out / "episodes.json").write_text(json.dumps(results, indent=2))\n(out / "summary.json").write_text(json.dumps(summary, indent=2))',
            '''save_records(records_path, results)
summary.update(settings, wall_minutes=round(sum(row["wall_seconds"] for row in results) / 60, 1))
save_records(out / "summary.json", summary)''')
    return source


if __name__ == "__main__":
    code = compile(evaluator_source(), str(EVALUATOR), "exec")
    if sys.argv[1:] == ["--check"]:
        old = np.array([0., 0.])
        target = np.array([.12, -.02])
        assert not limit_boundary(target, old, False, False, .05)[1]
        q, joining = limit_boundary(target, old, True, False, .05)
        assert joining and np.allclose(q, [.05, -.02])
        q, joining = limit_boundary(target, q, False, joining, .05)
        assert joining and np.allclose(q, [.10, -.02])
        q, joining = limit_boundary(target, q, False, joining, .05)
        assert not joining and np.allclose(q, target)
        print("Course evaluator anchors and boundary/rejoin behavior checked.")
    else:
        exec(code, {**globals(), "__file__": str(EVALUATOR)})
