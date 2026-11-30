# Looking at what the model found

An evaluation gives you one number per dataset. These views show where it came from.

![A nuScenes scene playing through the camera and bird's eye panels](../images/viz-scene.gif)

The figures here come from one `predictions.jsonl`, a PETR checkpoint scored on two nuScenes
validation scenes. It was trained on a single `vehicle` class, so nothing else is boxed.

Everything reads the `predictions.jsonl` that `py123det-eval` writes beside each dataset's metrics,
so none of it needs a checkpoint or a GPU. Install the extra first:

```bash
pip install -e "py123detection[viz]"
```

## From above

```bash
py123det-viz bev work_dirs/petr_nuscenes_10cls/eval/nuscenes/predictions.jsonl -o frames/
```

![Bird's eye view of one frame](../images/viz-bev.png)

Ground truth is filled orange, predictions are hollow blue, and a prediction fades to grey as its
score drops. Filled against hollow still reads at thumbnail size where colour alone does not.

The layout is the thesis's so the two are comparable. Forward is up, range rings sit at 10, 25 and
50 m, and a tick runs from each box's centre to its leading edge for heading. A box whose centre
leaves the window is dropped rather than clipped.

This needs nothing but the file. The boxes in it are global and the view puts them back into the
ego frame.

| | |
| --- | --- |
| `--score-threshold` | default 0.3. A detector emits one box per query, 900 in the shipped configs, so an unfiltered view is a solid block. |
| `--limit` | frames to render, default 20. |
| `--dataset` | only frames of one dataset, for a file covering several. |
| `--radius` | half-width of the view in metres, default 50. |
| `--taxonomy` | name classes in the legend. The config group `nuscenes_10cls` and the registry name `nuscenes_detection_10cls` both work. |

## The front camera beside it

```bash
py123det-viz frame .../predictions.jsonl -o frames/ --experiment nuscenes_av2_wod
```

![The front camera and the bird's eye view of one frame](../images/viz-frame.png)

The camera panel says what the model was looking at, the bird's eye panel where it put the box. A
miss you can see in the image and a miss hidden behind a truck score the same and look nothing
alike here.

`--camera` picks another camera of the rig. 0, the default, is the front one in every rig.

## On every camera image

```bash
py123det-viz cameras .../predictions.jsonl -o frames/ --experiment nuscenes_av2_wod
```

![Six cameras of one frame, tiled](../images/viz-cameras.jpg)

Use this instead of `frame` when the interesting object is not in front.

Both camera modes need the 123D logs the run was scored on, because the file holds boxes and not
pixels. `--experiment` composes the same dataset the evaluation used, so the frames line up with
the ones that were scored, and `-O` passes any further Hydra override through. Reach an experiment
outside the package with `-O 'hydra.searchpath=[file:///path/to/conf]'`, and rebuild the exact
frames with `-O 'data.val=[...]'`. A frame the dataset does not hold, or one its own filters reject
when rebuilt, is named and skipped rather than drawn on whichever frame is served in its place.

An edge is drawn only where both of its corners project in front of the camera and inside the
frame, so a box leaving the view comes out partly drawn.

## In the interactive viewer

```bash
py123det-view work_dirs/petr_nuscenes_10cls/eval/nuscenes/predictions.jsonl --split nuscenes_val
```

Opens py123d's Viser viewer with its lidar, map, camera frustums, log detections and playback, and
adds the model's boxes for the frame on screen, a score slider, and an optional overlay of the
run's filtered ground truth. Serve it on `localhost` and reach it through an SSH tunnel when the
data is on a cluster. `--host 0.0.0.0` opens it to the network instead.

`PredictionsElement` extends py123d's viewer through its `_build_elements` hook rather than
replacing it, so the rest of the picture stays py123d's.

Frame numbering is the thing to get right. A token is `<scene uuid>:<iteration>`, and the iteration
counts frames of the scene as the evaluation built it, so a run scored at `frame_stride=12`
numbered every twelfth frame 0, 1, 2. Pass the same `--frame-stride` the run used, or frame 1's
boxes land on the log's second frame. Scenes are looked up by the uuid in each token and a missing
one is reported.

Viser renders in a browser, so screenshots have to come from one. `tools/capture_viewer.py` starts
the viewer, waits for you to open it and frame the scene, then takes one shot with the ground truth
overlay off and one with it on.

```bash
python tools/capture_viewer.py .../predictions.jsonl --split nuscenes_val -o docs/images
```

## From Python

The rendering is ordinary functions, so a notebook or a script can use them directly:

```python
from py123detection.torch.predictions import read_predictions
from py123detection.torch.visualize import render_bev, render_camera

for frame in read_predictions("eval/nuscenes/predictions.jsonl"):
    figure = render_bev(frame, score_threshold=0.4)
    ...
```

`render_camera(image, imu2img, predictions, ground_truth=..., scores=...)` draws onto one camera
image and returns a new array. `tile` lays a rig's cameras out in a grid, padding rather than
assuming they share a resolution, because Argoverse 2's do not.

The conversion into py123d's own types is public too:

```python
from py123detection.core.taxonomy import get_taxonomy
from py123detection.torch.visualize import add_to_viser, frames_by_token, tokens_in_order, to_detections

taxonomy = get_taxonomy("general_3cls")
frames = frames_by_token("eval/nuscenes/predictions.jsonl")

# As py123d's own type, for anything in its visualisation stack:
detections = to_detections(frames["<scene uuid>:118"], taxonomy, score_threshold=0.4)

# Or straight onto a running viser server, as a wireframe overlay:
handle = add_to_viser(server, frames["<scene uuid>:118"], score_threshold=0.4)
```

`tokens_in_order` sorts tokens by frame number rather than as text. `add_to_viser` takes an
`origin` because py123d draws a scene relative to its centre, and an overlay that skips it lands
hundreds of metres away.

py123d's label vocabulary is coarse on purpose, `VEHICLE` and `TWO_WHEELER` rather than car, truck
and bus, so a fine grained taxonomy cannot round-trip through it. `mixed_8cls` loses four of its
eight classes and `nuscenes_detection_10cls` all ten. Those boxes still draw, as `GENERIC_OBJECT`,
they just stop being told apart by colour. `unmapped_classes(taxonomy)` says which classes are
affected.

## A note on matplotlib

The `viz` extra needs matplotlib 3.8 or newer. Older versions raise on `np.Inf`, which NumPy 2.0
removed, inside matplotlib's own title positioning. If a render fails with that error, the
matplotlib in your environment is too old for its numpy.
