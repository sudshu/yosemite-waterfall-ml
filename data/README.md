# data/

Source video for the experiments.

| file                    | size     | description                                                         |
| ----------------------- | -------- | ------------------------------------------------------------------- |
| `yosemite_bridal.MOV`   | ~40 MB   | 60.8 s of Bridalveil Falls at 1080×1920, 30 fps. Recorded handheld. |

Stats:

- 1,824 frames total.
- 30 frames per second.
- VP9 codec, MOV container.

To decode the MOV into a numpy cache for downstream scripts:

```bash
cd src
python extract_frames.py      # writes ../cache/frames_192x320.npy
```

If you'd like to substitute your own video, anything 30+ seconds of a
roughly stationary turbulent flow at 30 fps will work — pass `--video
/path/to/your.MOV` to `extract_frames.py`.
