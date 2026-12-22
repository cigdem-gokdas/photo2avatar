# Examples

No real person appears here. The input "photos" are renders of synthetic MakeHuman characters
(MPFB, CC0 assets), made with:

```bash
blender -b -P scripts/make_examples.py -- examples/inputs
```

| Input | What it tests |
|---|---|
| `inputs/ayla.jpg` | a table and a cup in front of the person (object masking) |
| `inputs/deniz.jpg` | camera rolled 8° (eye levelling), no props |
| `inputs/kerem.jpg` | camera rolled −5°, table and cup |
| `inputs/elif.jpg` | full body, crop top and leggings, arms away from the sides |
| `inputs/mert.jpg` | full body, overalls |
| `inputs/deren.jpg` | full body, shorts, short hair |
| `inputs/selin.jpg` | full body, the hard case: arms against the body, hands resting on a skirt, long hair |

`full_body.jpg` is made with `scripts/make_full_body_figure.py` from the screenshots of
`scripts/talkinghead_check/run.mjs --full`.

`talking.gif`, `before_after.jpg` and `avatar/*.jpg` are regenerated from `out/NAME/avatar.glb` by
`scripts/readme_media/` (usage at the top of `make_media.mjs`).

`prep/*.jpg` are the previews from `photo2avatar prep`: the original, the cut-out after eye levelling and
cropping, and the person-part labels with face landmarks.

These images are CC0, like the assets they were made from.
