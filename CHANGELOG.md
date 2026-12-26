# Changelog

## 0.1.0 (unreleased)

First usable version.

- `photo2avatar build photo.jpg`: photo preparation (cut-out, objects masked, eye-levelled crop, face
  landmarks), shape generation with TripoSG (own MIT implementation of the networks, sampler and surface
  extraction; MIT weights), Blender clean-up with metric scale, UVs and the photo as texture, face template
  fitted to the shape (52 ARKit + 15 Oculus visemes, eyes, teeth, tongue, lashes), Mixamo skeleton with eye
  bones, GLB compressed to ~3 MB.
- Full bodies from head-to-toe photos: joints from the photo, hands with fingers, shoes.
- The face takes the photo's own proportions; the skin beside it and a crown flattened by sunglasses are filled to match.
- Side light is evened out on the face, faces get a real head's relief, and the head follows the photo's silhouette.
- Optional `photo2avatar setup-head`: a head fitted to the photo with Google's GNM (Apache-2.0) gives the face its own
  relief; builds use it when it is set up (`--head auto|gnm|template`).
- Coloured stage or neon light is taken off a photo when the face shows it.
- The rig step needs 2 GB of memory instead of 7 for a full body.
- Shoes stay whole in full-body photos; their tips used to be cut off with the background.
- One clean surface under the jaw and down the neck, where statue and face template used to cross.
- Smooth throats, even hair borders on the cheek, loose strands laid back, long hair on the back in its own colour, and
  the weave of a garment on the sides the photo does not show.
- `--pose auto|keep|free`: a full body whose arms or legs touch something keeps the photo's pose, or is cut free on
  request. `--light` for photos taken in the shade.
- No mask: the skin beside the face takes the face's own light and hue, a fine skin pattern runs over both, and the
  cheeks come in to the photo's outline, so faces are no longer square.
- Glasses are taken off the photo and built again as an object on the head. Dark glasses give a warning instead.
- Hair is an object of its own: locks combed over an even volume, on a head that is clean skin all round, so hair and
  skin no longer run into each other. Its length, outline and colours are the photo's; the strands are made up. Under a hat the statue's own hair stays.
- Hair with lighter ends keeps them, a bare crown stays bare, rosy cheeks are no beard, and glasses under a cap stay glasses.
- Likeness check: the finished face is measured against the photo; a build that misses it ends with a warning.
- Beards go on round the jaw, hats keep their own colour, and hair or a hat close to the face no longer tears.
- Our own skeleton and skin weights, ten motions inside the GLB, and our own web player (`photo2avatar/player`) with
  Turkish and English lip sync, blinks, gaze and moods.
- `--where hf`: shape from the TripoSG, TRELLIS or Hunyuan3D-2.1 Hugging Face Space, oriented automatically
  (experimental).
- `photo2avatar view`: local page with the photo, the statue and the avatar talking in English or Turkish.
- `photo2avatar doctor`: checks GPU, CUDA, Blender + MPFB, Node.js, disk and RAM and says how to fix gaps.
- Colab notebook and setup script for a free T4.
- A container image with everything the pipeline needs. Installing no longer takes the CUDA toolkit.
- Claude Code plugin: skill plus MCP server (`check_setup`, `install`, `build_avatar`, `preview_avatar`).
- No dark cracks while the avatar talks: scraps of the statue's skin on the jaw are gone, the closed mouth's line is
  lifted off the lips, and neighbouring texture islands no longer bleed into each other.
- The hair starts on the forehead: its front border lies on the head, with fine painted hairs before it instead of a grey band.
- Full bodies walk and tap: `player.walkTo(x, z)` on feet that do not slide, `player.tap(point)` with the index finger.
- `--face photo.jpg`: a full-body photo gets its face from a closer or better lit photo of the same person.
- `--pose free` leaves capes and wide coats whole: the cloth follows the arm instead of being cut.
- Boots that the photo's labels take for clothes are built as shoes.
