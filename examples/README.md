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

`prep/*.jpg` are the previews from `photo2avatar prep`: the original, the cut-out after eye levelling and
cropping, and the person-part labels with face landmarks.

These images are CC0, like the assets they were made from.
