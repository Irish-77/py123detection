"""Take the viewer screenshots that docs/guides/visualisation.md shows.

Viser draws in a browser, and :meth:`viser.ClientHandle.get_render` asks that browser for the
image, so there is no offscreen path and no way to run this on a machine with no display and no
browser. What the script does instead is start the viewer ``py123det-view`` starts, wait for you
to open it and frame the scene, and then take both shots itself. Taking them from one connected
client is the point: the two pictures then differ in the ground-truth overlay and in nothing else,
which a pair of hand-taken screenshots cannot promise.

    python tools/capture_viewer.py run/eval/nuscenes/predictions.jsonl \\
        --split nuscenes_val -o docs/images

Open the printed URL, which on a cluster means an SSH tunnel to the port, move the camera to the
view you want, and press enter. Everything else matches ``py123det-view``, whose arguments this
script forwards.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
from py123d.geometry.geometry_index import PoseSE3Index
from py123d.visualization.viser.viser_config import ViserConfig

from py123detection.torch.visualize.viewer import (
    FramePrediction,
    PredictionsElement,
    PredictionViewer,
    check_alignment,
    frames_by_scene,
    load_scenes,
)

logger = logging.getLogger("capture_viewer")

#: What the browser is asked to render. Keep it at or below the window's own size: viser renders
#: through the client's canvas, and asking for more than it has gives you an upscale.
RENDER_HEIGHT = 900
RENDER_WIDTH = 1600


class _RecordingElement(PredictionsElement):
    """The viewer's own element, which also hands the server and itself back to this script.

    The viewer builds its elements inside its constructor and never returns, so there is no
    object to ask afterwards. ``create_gui`` is the one moment the server is in reach.
    """

    def __init__(self, *args: Any, handback: Dict[str, Any], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._handback = handback

    def create_gui(self, server: Any) -> None:
        super().create_gui(server)
        self._handback["server"] = server
        self._handback["element"] = self


class _CapturingViewer(PredictionViewer):
    """py123d's viewer with the recording element in place of the plain one."""

    def __init__(self, *args: Any, handback: Dict[str, Any], **kwargs: Any) -> None:
        self._handback = handback
        super().__init__(*args, **kwargs)

    def _build_elements(self, context: Any) -> Any:
        # py123d's own elements, skipping PredictionViewer's, which would register a plain
        # PredictionsElement this script then has no way to reach.
        manager = super(PredictionViewer, self)._build_elements(context)
        frames = self._predictions.get(context.scene.scene_uuid, {})
        manager.register(
            _RecordingElement(
                frames,
                context.initial_ego_state.center_se3.array[PoseSE3Index.XYZ],
                score_threshold=self._score_threshold,
                show_ground_truth=self._show_ground_truth,
                handback=self._handback,
            )
        )
        return manager


def _wait_for(condition, what: str, timeout: float = 120.0) -> Any:
    """Poll until ``condition()`` returns something truthy, or give up and say what was missing."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.25)
    raise SystemExit(f"timed out after {timeout:.0f}s waiting for {what}")


def _shoot(client: Any, element: PredictionsElement, truth: bool, path: Path) -> None:
    """One render, with the ground-truth overlay on or off, written to ``path``."""
    import imageio.v3 as iio

    handle = getattr(element, "_truth", None)
    if handle is None:
        raise SystemExit(
            "the element has no ground-truth checkbox any more; this script reaches into "
            "PredictionsElement._truth and that attribute has been renamed or removed"
        )
    handle.value = truth
    element.update(element._iteration)
    time.sleep(0.5)  # let the browser draw the change before asking it for the frame
    image = client.get_render(height=RENDER_HEIGHT, width=RENDER_WIDTH, transport_format="png")
    iio.imwrite(path, np.asarray(image))
    logger.info("wrote %s (%dx%d)", path, image.shape[1], image.shape[0])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, help="a predictions.jsonl from py123det-eval")
    parser.add_argument("-o", "--out", type=Path, required=True, help="directory for the PNGs")
    parser.add_argument("--prefix", default="viser", help="start of each file name (default: viser)")
    parser.add_argument("--dataset", help="only frames of this dataset")
    parser.add_argument("--data-root", type=Path, help="123D data root; defaults to $PY123D_DATA_ROOT")
    parser.add_argument("--split", action="append", help="split to look the scenes up in; repeatable")
    parser.add_argument("--frame-stride", type=int, default=1, help="the stride the evaluation used")
    parser.add_argument("--sample-rate-hz", type=float, help="the rate the evaluation sampled at")
    parser.add_argument("--max-scenes", type=int, default=1, help="scenes to load (default: 1)")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    predictions: Dict[str, Dict[int, FramePrediction]] = frames_by_scene(args.predictions, args.dataset)
    if not predictions:
        logger.error("no frames in %s", args.predictions)
        return 1
    scenes = load_scenes(
        list(predictions),
        data_root=args.data_root,
        splits=args.split,
        frame_stride=args.frame_stride,
        sample_rate_hz=args.sample_rate_hz,
        max_scenes=args.max_scenes,
    )
    if not scenes:
        logger.error("none of the file's scenes are under this data root")
        return 1
    check_alignment(scenes, predictions)

    config = ViserConfig()
    config.server.host = args.host
    config.server.port = args.port
    config.server.label = "py123detection · capture"

    handback: Dict[str, Any] = {}
    # The viewer never returns, so it runs here and the capturing happens on the main thread.
    threading.Thread(
        target=_CapturingViewer,
        args=(scenes, predictions),
        kwargs={
            "viser_config": config,
            "score_threshold": args.score_threshold,
            "handback": handback,
        },
        daemon=True,
    ).start()

    server = _wait_for(lambda: handback.get("server"), "the viewer to start")
    element = handback["element"]
    logger.info("open http://%s:%d and frame the view you want", args.host, args.port)

    clients = _wait_for(lambda: list(server.get_clients().values()), "a browser to connect", timeout=600.0)
    input("press enter once the view is framed: ")
    client = list(server.get_clients().values())[0] if server.get_clients() else clients[0]

    _shoot(client, element, truth=False, path=args.out / f"{args.prefix}-predictions.png")
    _shoot(client, element, truth=True, path=args.out / f"{args.prefix}-ground-truth.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
