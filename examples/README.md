# Examples

Three DAVIS 2017 clips (CC BY 4.0) at 960×540, 64 frames, 24 fps. Masks are white where the model should fill.

| Folder | Task | Mask |
|---|---|---|
| `restore/` | Background restoration: two free-form regions are missing in every frame | mask video |
| `remove/` | Object removal: the tennis player and the player's shoe shadows | mask video |
| `overlay/` | Overlay removal: a synthetic camera timestamp and channel logo burned into the video | **one** mask image for all frames |

```bash
pvi-dpo -i examples/restore/video.mp4 -m examples/restore/mask.mp4 -o results/restore.mp4 --comparison
pvi-dpo -i examples/remove/video.mp4  -m examples/remove/mask.mp4  -o results/remove.mp4  --comparison
pvi-dpo -i examples/overlay/video.mp4 -m examples/overlay/mask.png -o results/overlay.mp4 --comparison
```

`--comparison` also writes a side-by-side *input + mask · result* video next to the result.
