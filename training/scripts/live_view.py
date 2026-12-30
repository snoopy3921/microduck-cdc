"""Watch a stand-up run in the browser while it trains.

  python scripts/live_view.py <run dir> [--host 127.0.0.1] [--port 8099] [--num-envs 8]

Every duck starts on the ground. A new checkpoint is loaded as soon as the
training run saves it. The page has no password: bind it to a private address.
"""

import argparse
import re
import threading
import time
from pathlib import Path

import viser
from mjlab.scripts import play
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.viewer.base import ViewerAction

import mjlab.tasks  # noqa: F401  (registers the tasks)

TASK = "Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910"
START_POSES = {
    "face_up_prob": 0.5,
    "face_down_prob": 0.3,
    "sitting_prob": 0.2,
    "standing_prob": 0.0,
}


def newest_checkpoint(run_dir: Path) -> Path | None:
    def iteration(path: Path) -> int:
        return int(re.search(r"\d+", path.stem).group())

    # Skip files that may still be being written.
    ready = [p for p in run_dir.glob("model_*.pt") if time.time() - p.stat().st_mtime > 5]
    return max(ready, key=iteration, default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--num-envs", type=int, default=8)
    args = parser.parse_args()

    first = newest_checkpoint(args.run_dir)
    if first is None:
        raise SystemExit(f"No checkpoint in {args.run_dir} yet")

    load_env_cfg = play.load_env_cfg

    def load_view_cfg(*a, **kw):
        cfg = load_env_cfg(*a, **kw)
        cfg.events["set_ground_state"].params.update(START_POSES)
        cfg.events.pop("push_robot", None)
        cfg.curriculum.pop("push_magnitude", None)
        cfg.episode_length_s = 6.0  # play mode never resets otherwise
        return cfg

    class Viewer(play.ViserPlayViewer):
        def __init__(self, *a, **kw):
            server = viser.ViserServer(host=args.host, port=args.port, label="microduck-cdc")
            super().__init__(*a, viser_server=server, **kw)

        def setup(self):
            super().setup()
            threading.Thread(target=self._follow_training, daemon=True).start()

        def _follow_training(self):
            shown = first
            while True:
                time.sleep(10)
                newest = newest_checkpoint(args.run_dir)
                if newest is not None and newest != shown:
                    shown = newest
                    self._actions.append((ViewerAction.FETCH_CHECKPOINT, "latest"))

    # The walking sliders reject this task's near-zero speed range.
    UniformVelocityCommand.create_gui = lambda self, *a, **kw: None
    play.load_env_cfg = load_view_cfg
    play.ViserPlayViewer = Viewer
    play.run_play(
        TASK,
        play.PlayConfig(checkpoint_file=str(first), num_envs=args.num_envs, viewer="viser"),
    )


if __name__ == "__main__":
    main()
