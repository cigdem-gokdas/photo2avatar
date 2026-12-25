# Devlog

## Milestone 1: skeleton + doctor

- Package `photo2avatar` (hatchling, uv), CLI with `build`, `view`, `doctor`. `build` and `view` only define
  their arguments for now.
- `doctor` checks Python, NVIDIA GPU and which backends fit in its VRAM, CUDA toolkit, PyTorch, Blender 4.2+,
  the MPFB extension with the CC0 packs `makehuman_system_assets`, `faceunits01`, `visemes02`, Node.js 20+,
  ffmpeg, disk and RAM. Exit code 1 if anything blocks the pipeline; `--json` for scripts.
- WSL details it catches: the Windows `node` leaking in through `/mnt/c`, the virtual disk reporting ~1 TB
  while the Windows drive holding it is the real limit, and the default RAM cap.
- Default backend: TripoSG (MIT, fits an 8 GB card). Hunyuan3D-2.1 and TRELLIS will need a remote runner
  on such cards.
- Reference machine: RTX 4060 8 GB, WSL2 Ubuntu 22.04, Blender 4.5.18 LTS, CUDA 12.8.

## Milestone 2: photo preparation

- `photo2avatar prep <photo>` writes `person.png` (RGBA 1024², the backends' input), `parts.png`,
  `face.json` (478 landmarks in the output frame, head pose, source->output transform, warnings) and
  `preview.jpg`.
- Face: MediaPipe Face Landmarker; the largest face wins. Eyes are levelled with the iris centres.
- Cut-out: BiRefNet portrait (ONNX) gives clean edges but keeps any salient object, so it is limited to the
  person component of MediaPipe's multiclass segmenter that touches the face. That model calls a held cup
  an "accessory", so accessories only count around the head (glasses, earrings, hats).
- BiRefNet at 1024² needs more than 5 GB of VRAM. On an 8 GB card under WSL the second run onwards spilled
  into shared memory and took 10-20 s; exact-size allocation plus shrinking the arena after each run brings
  it to ~1 s. On the CPU it went past 7.4 GB of RAM and was killed, so Linux x86-64 installs
  `onnxruntime-gpu` with its CUDA/cuDNN wheels.
- MediaPipe's native library links `libGLESv2` even on the CPU: `doctor` now checks it (Ubuntu: `libgles2`).
- Frontalisation is not done: a turned head only produces a warning. Revisit if backends struggle with it.
- Examples are renders of synthetic MakeHuman characters (`scripts/make_examples.py`), so the repository
  never holds a real person's photo.

## Milestone 3: TripoSG, photo -> raw mesh

- `photo2avatar build` runs prep, TripoSG and a clay turnaround render (`blender/render_views.py`).
  Output: `out/<name>/triposg/raw.glb`, `condition.png`, `generate.json`, `views.png`.
- Licensing: TripoSG's weights are MIT, but its inference code is partly derived from HunyuanDiT and
  FlashVDM (Tencent community licenses, not valid in the EU, UK or South Korea). The code is therefore not
  vendored: it is downloaded on first run from a pinned commit, checksum-verified, and only `triposg/`,
  `LICENSE`, `NOTICE` are unpacked. README states this in the license table. A clean-room rewrite
  (diffusers' Apache-2.0 components, no FlashVDM) is planned for milestone 7.
- 8 GB VRAM: the stock pipeline peaked at 11.9 GB (spilling to shared memory under WSL). Moving the
  transformer and DINOv2 to the CPU after the last denoising step and using the hierarchical extractor at
  depth 9 instead of the flash one gives 4.4 GB peak and the same surface (1.3-1.5 M faces), ~70 s.
  Depth 8 with the flash extractor was faster but visibly blocky.
- RAM (7.6 GB under WSL): loading the fp32 weights peaked around 7 GB. They are converted to fp16
  tensor by tensor after download and the fp32 copy is deleted; the process now peaks at ~5 GB, and the
  pipeline is unloaded before Blender runs.
- Environment: torch 2.9.1+cu128 pinned (diso is compiled against exactly that version), diffusers <0.34
  and transformers <4.53 (TripoSG dates from April 2025). uv-managed Python, because the system Python had
  no headers for building diso.

## Milestone 4: clean, metric, textured statue

- `post/`: fit an orthographic front projection to the cut-out's silhouette (IoU 0.94-0.96 on the
  examples), lift the face landmarks onto the mesh, keep the largest component, cut and cap the ragged
  bottom, scale so the irises are 63 mm apart (busts come out 0.6-0.76 m tall), origin on the cut floor
  between the eyes. Blender (`uv_bake.py`) decimates to 60k triangles, Smart UV + concave packing, and
  bakes per-texel position and normal maps (~25 s).
- Texture: photo where the surface faces the camera, the Embree ray to the camera is free and the cut-out
  is solid; elsewhere a harmonic fill over the welded mesh (UV seams split vertices, filling per island
  left islands without sources black). Fill sources must face the camera more and sit inside the eroded
  cut-out, otherwise background-tinted silhouette pixels speckle shoulders and arms. Hidden surface above
  the brows is filled from hair-labelled sources only.
- The generated faces were 7-15 px (up to 30) off the photo's features, which painted the eyes beside
  the sockets ("ghost eyes"). MediaPipe on a clay render through the same projection gives the geometry's
  own landmarks; a thin-plate warp, fading out around the face, moves the photo's features onto them. Each
  eye moves as a group because lids on a clay render are guesses (per-point shifts squashed eyes into
  slits). The 3D landmarks in `post.json` now come from the geometry, not from the photo.
- Uncompressed statue.glb is ~4 MB with a 2048² PNG; meshopt + WebP come with the export step.
- Known limits: the back has no detail (a striped shirt has a plain back); lighting baked into the photo
  stays in the texture.

## Milestone 5: face rig and skeleton

- Template: MPFB human (CC0) built headless with TalkingHead's CC0 rig (`talkinghead.mpfbskel` +
  `.mhw`, pinned commit, checksummed), low-poly eyes, teeth, tongue, eyelashes, 52 ARKit faceunits and
  15 Meta visemes interpolated onto the proxies. MPFB only looks for custom rigs in its user data folder;
  its cached list is pointed at our copy instead of writing there. Bone rolls follow the A-pose axis table
  of TalkingHead's add-on (read with `ast`, never executed). Built once per machine (~15 s) and cached
  with its landmarks: MediaPipe finds 476/478 points on a clay render of the template.
- Fit (`rig/fit.py`, ~1.5 s): Umeyama similarity on the landmarks, a linear-RBF warp of the residuals
  fading out down the neck, then sparse least squares: face vertices onto the statue surface, the rest of
  the kept head just inside it, landmarks as soft constraints. Lessons:
  - front rays through the closed lips land in the template's mouth (90 mm off) and iris rays in the eye
    socket: inner lip contour and lid/iris points are left out;
  - the statue's eyes are closed-looking blobs: pulling lids onto them shut the eyes, so lids keep their
    shape and only the eye corners count;
  - a thin-plate (bi-Laplacian) energy carried the lip slope into the free mouth cavity and inflated it by
    7 mm; a membrane (graph Laplacian on the displacement) does not overshoot;
  - "face" must be seen from the front, or the back wall of the mouth counts as face.
- Template head UVs: MakeHuman's layout gives the face 2% of the texture. A second UV layer on the kept
  head and neck, unwrapped on a copy with the face blown up 2x in 3D (smart project sizes islands by area;
  the pack operator did nothing in background mode), gives the face oval 27%.
- Shell: statue faces close to the template face are cut out; island filtering must run on the
  position-welded mesh or UV islands of the shirt disappear. A 0.6 mm step at the cut showed as a dark
  line, so the statue now dives 2.5 mm under the template towards its cut edge.
- TalkingHead specifics found with a headless check (`scripts/talkinghead_check`): it sets `Hips.position`
  to y = 1 and then lowers the hips until the lowest skinned point touches the floor, so a bust sank out
  of view. Two tiny toe triangles keep the lowest point at the feet. Bone rotations are absolute, so bone
  directions keep the template's upright axes rather than the photo's head tilt. The CDN build loads the
  lip-sync module asynchronously; wait for it before `speakAudio`.
- Blender's glTF importer adds an icosphere as bone display shape: preview framing must skip it, and
  framing uses evaluated (skinned) meshes.
- Result: all three examples load in TalkingHead without warnings, viseme peaks ~0.6-0.9, both eyes blink
  fully; final GLBs 2.7-3.1 MB after meshopt + WebP. Full build ~190 s on the RTX 4060.
- Known limits: photo lighting stays in the texture (bright synthetic photos look pale under TalkingHead's
  lights), faint seams can remain at the forehead in path-traced renders, arms are rigid with the chest.

## Milestone 6: viewer

- `photo2avatar view out/<name>`: a small threaded HTTP server (standard library) serves a static page and
  exactly three files of the build (photo, statue, avatar); anything else is a 404, path tricks included.
  Inside WSL the Windows browser is opened with `wslview` or `explorer.exe` (WSL forwards localhost).
- Page: photo | statue turntable (three.js, meshopt decoder) | TalkingHead avatar. Talking needs no API
  key: browser speech synthesis (tr-TR / en-US voice if installed) plays the sound, and TalkingHead gets a
  silent buffer with word timings estimated from syllables (vowel groups, ~210 ms each), so its Turkish
  and English lip-sync modules pick the visemes. With an audio file the same timings are stretched over
  its length. Real word timings (TTS with boundaries) would sync better; that is for later.
- TalkingHead's "F" body poses sway the hips sideways, which pushes a bust out of the frame; the "M"
  poses and the head camera suit a bust. Its own MPFB sample is framed off-centre the same way.
- Checked headless: page loads, Turkish text drives the avatar, no console errors or warnings.

## Milestone 7: own TripoSG implementation, Colab and Hugging Face runners

- `backends/tsg`: TripoSG's DiT, the decoding half of its VAE, the rectified-flow sampler and the surface
  extraction, written for photo2avatar (MIT). Sources: the paper, the MIT checkpoint's configs and tensor
  names/shapes, and the original modules run as black boxes (inputs and outputs recorded with hooks); the
  Tencent-licensed source files were not read. What the observations settled:
  - time: a 2048-d sin|cos embedding (no frequency shift), an MLP with exact GELU, prepended as a token;
  - attention: per head, q, k and v are consecutive slices of the concatenated projections (k|v for cross
    attention), RMSNorm on q and k per head; the naive head split was 95% off;
  - long skips: `skip_linear(cat[skip, x])` then LayerNorm, blocks 11-20;
  - sampler: t from 1000 to 0 in equal steps, `x += (t - t_next)/1000 * v`, guidance against all-zero image
    features, uncond first;
  - decoder: xyz, then sin and cos of xyz * 2^k (x-major); its head predicts minus the field.
  Each step matches the original to fp16 precision (~4e-4 relative per call; starting noise and DINOv2
  features bit-identical); over 50 steps at guidance 7 the differences grow chaotically (latents 18% apart,
  meshes 0.4% of their size).
- Extraction: field on a 129^3 grid, then twice: interpolate up, re-evaluate only near the surface, then
  marching cubes (diso) at 513^3. "Near" first meant a sign change among a cell's corners: a shirt that is
  a thin layer over the body slipped between coarse samples and left rectangular holes in the chest. Cells
  with any corner closer than 2 to zero are now refined too (6% more queries). 8-10 M queries, ~10 s,
  3.4 GB VRAM peak; the build's peak RAM went from 6.4 to ~5.5 GB, and `diffusers` and five other
  packages left the dependencies.
- `--where hf`: TripoSG, TRELLIS and Hunyuan3D-2.1 through their public Spaces (`gradio_client`); only the
  shape is used. Axes differ per Space and change between revisions, so the mesh is oriented by trying the
  24 axis-aligned rotations on a numpy splat render (back faces culled, splat size from edge length) and
  keeping the one where MediaPipe finds an upright, frontal face: recovered every hidden rotation in tests,
  also on a 60k-face mesh, in 7-10 s. The Spaces themselves could not be tested to the end: anonymous
  ZeroGPU quota ran out, Hunyuan had no free GPU; needs an HF token.
- Colab: `scripts/setup_colab.sh` (uv, apt libraries, `uv sync`, Blender 4.5 tarball, MPFB extension, its
  CC0 packs, Node.js) and `notebooks/colab.ipynb`. The pack zips' layout was checked; the script itself has
  not run on Colab yet.
- Review fixes (from an independent review pass): viewer static files are a whitelist (a request line
  without a leading slash could reach files under `/`), Host header check against DNS rebinding, speech
  restarts cleanly, compression timeout no longer crashes the build, NaN barycentrics from zero-area
  triangles are skipped.

## Milestone 8: Claude Code plugin

- `plugin/` (marketplace entry in `.claude-plugin/marketplace.json` at the repository root): a skill
  (`photo-to-avatar`, the playbook) and an MCP server with `check_setup`, `install`, `build_avatar`,
  `preview_avatar`. `claude plugin validate` passes for both the plugin and the marketplace.
- An installed plugin is copied into Claude Code's cache, so it cannot point at a clone. The server is a
  single script with inline dependencies (`mcp`, Pillow) run by `uv run --script`; the heavy install lives
  in a clone the `install` tool makes in `$CLAUDE_PLUGIN_DATA` (or `PHOTO2AVATAR_PROJECT`), and the tools
  call the CLI there. The `VIRTUAL_ENV` of the server's own uv environment has to be dropped before
  calling `uv run --project`, or uv warns into the output.
- The Python MCP SDK is at 2.x: `FastMCP` is now `MCPServer`, client fields are snake_case.
- `build_avatar` returns the log and a 1024 px JPEG of the four views, so Claude can judge the result;
  `preview_avatar` runs `photo2avatar view` as a child process that ends with the session.
- Tested through a real stdio MCP client: tool listing, `check_setup` (parsed doctor report),
  `install` into an empty data folder (clone + `uv sync`), a full `build_avatar` (199 s), `preview_avatar`
  serving the page, and the viewer stopping when the session closed.

## Milestone 9: release preparation

- README opens with a GIF of the three examples talking and a photo/avatar comparison, badges (CI, Colab,
  license) and a five-line quick start. CONTRIBUTING, issue forms (bug report asks for `doctor --json` and
  the log, and for consent before attaching a photo of a person), PR template, CHANGELOG, version 0.1.0.
- CI (GitHub Actions): CPU-only install without torch; GPU tests skip themselves. Simulated locally in a
  clean worktree and environment: 53 passed, 3 skipped.
- The GIF: headless Chromium renders a frame in ~250 ms with SwiftShader, so real-time capture gave 3-4
  fps. Playwright's fake clock drives `requestAnimationFrame`, so pausing the page clock and advancing it
  80 ms per screenshot records TalkingHead at a true 12.5 fps however slow the renderer is.
- Not done here, waiting for the owner: the `v0.1.0` tag and GitHub release, and a Hugging Face Space.

## After 0.1.0: audits and full body, first version

- Three fresh-eyes reviews (code, output quality, a clean clone run as a new user). Fixed: the plugin's
  `install` now works without a GPU (hf extra; triposg only with nvcc and a GPU), `check_setup` cannot be
  hidden by a failed build, `preview_avatar` never reports another folder's server, MPFB found in any
  extension repository, build errors print one line instead of a traceback, partial downloads are removed,
  doctor notices stale TripoSG weights, 16-bit and transparent photos load correctly, native log noise
  (ONNX Runtime, MediaPipe) is filtered from the terminal, plugin install line corrected.
- Head/neck: the skeleton is now one rigid translation of the template's, taken at the Head joint. The
  per-joint displacements had bent the Neck->Head offset forward by up to 20°, so the head swung about a
  pivot behind it whenever TalkingHead moved the neck.
- Full body: TripoSG handles standing people well (arms apart from the torso, clean legs). New pieces:
  zoomed face search for small faces, framing detection, feet kept, zoomed mesh-face render, MediaPipe Pose
  joints with ray-cast depth, limbs in the photo's pose, bone-heat weights, re-pose to the A-pose and apply
  as rest. Heat weights failed at first: glTF import splits vertices at UV seams, so the surface was in
  hundreds of islands; welding before the solve fixed it (Blender keeps UVs per corner).
- glTF-Transform's weld step merged vertices of the full-body outfit with the wrong joints (the torso stayed
  behind while the hips moved); compression now runs with `--weld false` (size unchanged, 3.1 MB).
- TalkingHead puts the hips at 1.0 m in its standing poses; a 1.59 m avatar floated 24 cm. The viewer scales
  the poses' hip height to the avatar's.

## Full body: hands, skin colour, feet, checks

- Skin was pale in TalkingHead (its lights wash colour out): the texture now gets a 1.6 chroma gain in linear
  light, brightness kept. The mouth colour is darker, the iris colour is sampled only inside the visible eye
  opening, and the face texture is taken from the full-resolution photo when there is one (`prep/source.jpg`).
- Feet keep the template's shape, turned to the photo's heading, with the ankle at the template's height.
- Hands: the image-to-3D hands are cut away and the template's hands (MPFB, CC0) put on the hand bones,
  with a wrist stub that overlaps the cut. Their colour comes from the statue's own texture on bare forearms,
  else from the photo's skin. A hand-on-skirt photo (`examples/inputs/selin.jpg`) was the test: before, the
  re-pose pulled the skirt out with the hands; heat weights reach through any contact, so arm weights are now
  held inside a capsule per arm bone, the photo's hands are masked out of the texture, and faces stretched
  2.5 times by the re-pose are cut and the holes closed.
- `prep` warns when an arm touches the body (no background between wrist or elbow and the hips' middle).
- Checks: `scripts/talkinghead_check --full` (skin stretch, feet on the floor, hands attached, per gesture)
  and `scripts/threejs_check` (plain three.js, no TalkingHead) pass on all four full-body examples and the
  busts. The viewer now rebuilds TalkingHead's base poses after scaling the hips, or the scaling had no effect.

## Motions: our own clips in the GLB

- `photo2avatar/blender/motions.py` writes `idle`, `wave` and `turn` as glTF animations. Poses are given as
  world directions (the hand up, the palm to the front, the thumb towards the body's middle) and solved into
  local bone rotations in Blender, so they fit each avatar's proportions; the turn rotates the hips and adds
  alternating steps. The exporter is told to drop constant channels, so a clip animates only its own bones
  (otherwise every bone was baked and the clip froze the rest of the body in players that layer it).
- TalkingHead plays clips through a three.js mixer, but the mixer only writes a value when it changed since
  the last frame and TalkingHead rewrites every bone from its pose each frame: the held upper arm of the wave
  sank back into the standing pose. The viewer writes the clip's current values again in TalkingHead's
  `update` hook, after the mixer.
- Checks: `scripts/threejs_check` plays the clips with a plain mixer (the waving hand above the head, the
  hips facing backwards halfway through the turn) and all avatars pass; the TalkingHead checks still pass.
- README media (GIF, stills, before/after) are now made by `scripts/readme_media`, with the camera at eye
  height so the avatars look at the viewer.

## Texture: parts on the hidden side

The back of a model used to be one blended colour of everything the photo showed: shirt, hair, skin and
trousers ran into each other. Now each hidden vertex takes the part (hair, skin, clothes) that is nearest
along the surface, and each part is filled only from its own visible colours. Clothes are split into
garments by hue (not brightness, so a lit and a shaded side of one shirt stay one garment), which keeps a
blue top and grey leggings apart on the back. Skin carries onto the back only where it wraps round the
body in the photo (arms, neck, a bare midriff), not behind an open collar. On the front, a texel takes
the colours of its own triangle instead of the nearest vertices in space, which could lie on the legs
inside a skirt; a wider hand mask keeps fingers resting on clothes out of the texture. `scripts/rebuild.py`
redoes the post, rig and previews for existing build folders.

## Motions: arms down

Full bodies are rigged in the A-pose, and players that only play our clips (plain three.js, game engines)
showed the arms stuck out at 45°. Idle, wave and turn now lower both arms to hang beside the body: the
angle from vertical is the smallest that keeps the wrist 5 cm clear of the hips or skirt at that height,
elbows slightly bent, palms to the thighs. The arms drift out a little with each breath; a held pose would
be dropped by the glTF exporter, which leaves out channels that never change.

## Eyes: closed lids cover the eye

A review of blinks showed the iris through the closed lid on six of seven avatars. The eyeballs moved
rigidly with the face fit while the lids followed the statue's surface; where that was flatter than the
template, the eye sat in front of its own lid (the sclera also showed round the open eye). The eyes now
follow their own lids (the opening and the ring around it) instead of everything near the eye's centre,
which took in brows and fringes of hair. After the fit, each eye moves back until three quarters of the
closing lid lies in front of it, and the lid is brought forward a little (at most 2.5 mm, in proportion
to how far each vertex moves in the blink, so it stays smooth) for the rest. `rig.json` records both per
eye. Still open: a creased closed lid on some faces (the fitted open lid, not the push), and faces the
statue's hair covers (deren's fringe).

## Eyes: the photo's iris colour

Eye textures were picked from MPFB's nine by the nearest iris colour, and every brown eye in the test
photos came out a light hazel. Now the nearest texture keeps its iris pattern (light and dark fibres,
relative to its median) and takes its colour from the photo: hue half the photo's, half the texture's own
(the photo's is tinted by skin, lids and blur), brightness the photo's, darkened a quarter for the eye
shader's gloss.

## Texture: the back of the head

Hidden surface above the brows was already filled from the hair, but the lower half of the back of the
skull took skin from the neck and face. Now hidden surface above the upper lip, behind the ears and within
the head's width is hair too: the nape lies about as high as the mouth.

## Texture: legs inside a skirt, hand colour

Selin's skirt kept skin-coloured streaks after the hand mask: the legs inside the generated skirt poke
through its front in places, and the skirt texels just behind them counted as hidden and were filled from
the legs. A point now counts as seen when every surface in front of it is within 6 mm, both face the
camera, and the frontmost is itself unblocked; hair hanging behind a shoulder or the back of a shirt stays
hidden. Masked hand pixels no longer bias the part labels. The template hands were tinted against the
median of the whole MPFB skin texture, which is mostly its flat background; now against the hands' own
texels, which brings them from pale to the forearm's colour.

## Seams, skin brightness, shoes

- Dark crack lines along the hairline and jaw: the statue's cut edge was pushed under the face by a
  distance measured from the statue, and its vertices, about one 6 mm edge from the hole, barely moved.
  The cut edge is now taken a fixed depth behind the fitted face itself (`dive_shell`); under 2 % of edge
  vertices are left in front of it, against 37-63 % before.
- Skin in TalkingHead came out white on light faces and orange and too bright on dark ones: photo colours
  are already lit, and the viewer's lights and ACES tone mapping lit them again. `to_albedo` now scales
  brightness by 0.5 in linear light before the colour gain; Kerem's cheek went from V 0.89 to 0.77 on
  screen (photo 0.59) and lost the orange cast. The face's photo colours are matched to the statue's
  texture on average, which removes the lighter mask round the nose and mouth.
- Full bodies: the hidden part of each foot below the top of the visible shoe is shoe, from the shoe's
  own colours (busts skip this: their label 5 is a mug or a bag).

## Motions: nod, shake, OK

Three more clips: `nod` and `shake` for every avatar (head and neck, the neck taking 40 %), and `ok` for full
bodies. Finger poses differ between rigs, so the OK sign is solved on each rig in Blender: the bend direction
that moves the index fingertip to the palm side, then a small search over the index bend and two thumb
angles for the pose that brings thumb and index tips together (about 11 mm between the joint points on the
template and the test avatars). `solve` gained a "curl" target: a turn about an axis that the parent bone
carries, for finger joints.

## Full body: template shoes

Generated feet were flat flippers or sock-like stumps, and painting shoe colour on them did not help. When
the photo shows shoes (label 5 at the feet, more than skin), the statue's feet are cut below the ankle and
MPFB's CC0 `shoes05` sneaker (without its sock) is put on the fitted foot bones like the template hands:
scaled with the foot, its sole snapped to the old lowest point, skinned to Foot/ToeBase, and tinted to the
median shoe colour of the photo (its own light and dark pattern kept). Trouser flaps lying over the shoe
are cut too, and the leg end inside the shoe follows the foot. The texture step's shoe fill is gone; it
only painted socks. Left: one colour per shoe, one shape for every shoe, ragged trouser hems where they are
cut over the shoe.

## Face: no more cracks when it talks and blinks

Dark slits opened under the chin and round the mouth while speaking, and lids creased in a blink. Looking at
the avatars in TalkingHead's own light, close up, with single morphs set (`scripts/face_sheet`), showed what
the earlier Blender turnarounds hid:

- **A rim of statue skin stood still.** The skin kept from the statue (jaw, throat, temples) had no morphs, so
  the chin dropped away from it. The skin near the face now carries the face's shape keys, fading with
  distance, in a small mesh of its own (`outfit_face`), and its normals blend into the face's.
- **The "box" round the mouth was the mouth's own lining.** Only visible skin is fitted; where that sank the
  lips and cheeks, the cavity behind stayed (up to 10 mm too far forward) and came out through them. It is now
  kept 3 mm behind the skin and painted dark.
- **Lids and eyeball were bent apart.** Each eye (lids, socket, eyeball, lashes) now moves as one piece, so a
  blink is exactly the template's. The earlier fixes that pushed the eye back and the lid forward are gone.
- **Lit hair was labelled "accessory".** The segmentation took a silver fringe for a hat and the lit top of
  grey hair as well. Such pieces are hair again if they touch the hair, lie above the chin and share its hue;
  the face is not fitted to hair, only kept under it, and an eye behind a fringe takes the other eye's pose.
- Shape-key normals are exported, statue skin inside the face outline is always removed, and the tongue,
  teeth and lashes are darker: a viewer has no shadow inside the mouth. Eyes too small to read get a plain
  brown instead of a red one.

## Motions: how the arm gets there

Sampled frame by frame, `wave` and `ok` had good end poses and an odd way there: the straight arm swung out
sideways with the palm turning up, and in the wave the upper arm rose so high that the shirt stretched like a
sail. The hand now goes up in front of the body with the elbow by the side (`half_raised`), and the wave keeps
the upper arm just below the shoulder. The viewer has a white, softer key light: TalkingHead's default is a
strong blue one from the side, which made hair and clothes look purple.

## Hidden skin that had taken the hair's colour

What the photo does not show is coloured from the nearest part it does show. Beside long hair or cropped
sides that part is hair, so jaws had brown patches and one avatar grey ears. The fitted template knows where
cheeks, jaw and ears are: hidden (or grazing) statue skin there is now compared with the skin well inside the
face and repainted where it differs (`bare_skin`, `paint_skin`). Where the photo shows the ear, only the ear
itself and the skin below it count, so sideburns stay.

## Backs, wings and hems

- **Backs are read from the outline.** Hidden points used to take the colour of the nearest visible one, which
  gave ragged shirt hems and blue stripes along bare arms. The photo is now read row by row just inside the
  outline of each limb, which gives the materials and the heights where they change (`post/hidden.py`). A
  hidden point takes its row's material, and borders settle in the nearest crease of the surface, usually the
  real hem. Hidden hair keeps the photo's hue and gets faint strands. A print becomes one plain colour at
  the back; stripes go round (below).
- **The "wings" beside the collar were the template's own shoulder tops**, hidden under the statue at rest and
  out in the open when the shoulders moved. Below the neck joint only the neck is kept (`neck_column`).
- **Speckles on hems and skirts were UV overlaps**: Smart UV Project had laid up to 4 % of the texels under two
  surfaces. Overlapping layers now get charts of their own, as do triangles squeezed to a sliver
  (`blender/charts.py`).
- **Straight edges.** The arm's rim slides onto the wrist's plane, and the template wrist takes the arm's
  outline there. Slicing the arm there did not work: the slivers it left made the bone heat solve fail for a
  whole body, silently, so an empty solve is an error now. Legs are sliced at the shoe, after the weights
  are made; wide trouser legs get a tilted hem that clears the shoe.
- Clothes and hair are matt: rim light laid a white sheen over them. The strip of statue skin round the face
  keeps the face's gloss, or it shows as a jagged line across the forehead.

## Two photos with real backgrounds, and what they broke

The examples stand in front of plain walls under even light. Two new test photos (synthetic people again, but
lit by and placed in photographed scenes: a street with shrubs and a bollard touching one arm, a room with a
window on one side) were cut out cleanly and looked like their photos from the front, but had flaws the examples
never showed:

- **Light from one side made one shirt into two materials**, and the shaded half ended up as skin: a bare back.
  Two outlines at the same height with the same tint and different brightness are one garment now, and cloth
  never falls back to skin.
- **A band of skin across the back** where a bare arm still touched the shirt in the photo's rows. Such rows go
  to the arm and the torso separately (`split_arms`).
- **The hairline label sat too low**, so the top of the forehead was toned like hair and looked grey. Pixels
  labelled hair but plainly skin-coloured go back to the face (`settle_hairline`). Dark hair in the strip round
  the face is matt again; the skin's gloss had greyed it too.
- **Long hair**: its rim, outside the label, was read as a dark garment; its lower end on the back took the
  shirt's colour.
- **Boots** are higher and wider than the template shoe and stood out around it. They are drawn in to the
  outline of the leg above.

## Stripes, skirts, cuffs

- **Stripes go all the way round.** `find_stripes` looks for a window whose brightness repeats along x and hardly
  changes along y, and keeps one repeat. Each limb gets a whole number of repeats round its own axis, shifted to
  meet the front. Only stripes: a logo says nothing about the back.
- **A skirt follows both legs.** Bone heat gave each half to one thigh, so it tore when the legs crossed. Its
  weights now pass smoothly from thigh to thigh, the lining moves with the cloth, and the legs inside end just
  above the hem (`soften_skirt`).
- **Hands on a hip**: forearm, hand and the body behind them are read apart, so cuffs and skirt keep their own
  colours. The hole a hand leaves is closed by a patch with no place in the texture; vertex colours now match
  every corner of it to its surroundings.
- **Skin**: the colour gain is for pale skin. Tanned legs got it as well and turned orange.
- **A line in front of the ear**: skin hidden beside the ear is repainted where it differs from the face, but the
  threshold left the half-way tones between hair and skin, which drew a contour. The threshold is lower and the
  paint reaches two points into the skin next door. Small patches of hair that moved and shone with the face
  are found by position, since a texture seam doubles its points.

## Our own player and skeleton

Until here the viewer was TalkingHead, and the template carried its rig, weights and bone axes. Both are gone; the
code for them was written new, from what an avatar has to do, not from that project's source.

- **Player** (`photo2avatar/player`). three.js's mixer averages clips that move the same bone, so a wave over an idle
  loop is half a wave. Our player samples the clips itself and lays them over each other: rest, idle, motions
  fading in and out, the head's own turns. A manual clock and a seed make every check repeatable.
- **Lips**. Turkish needs one table; English about ninety spelling rules. Words are placed over the parts of a
  recording that are not silent, which a plain stretch over its length got wrong at every pause.
- **Tone mapping**. Film curves shifted the shirts' blue towards cyan; the neutral one stays nearest the photo.
- **Skeleton**. The base mesh marks its joints with cubes; the markers of the spine crowd the waist, so the back is
  divided by our own shares. How bones face is one rule instead of a table of 60 vectors.
- **Weights**. Bone heat alone gave the chin to the neck and let fingers pull each other. Three rules on top fix
  that. A bare arm's last 5 cm are rebuilt to run into the hand's own outline (the statue flares where its own hand
  began), and arm end and hand bend by the same rule, so a bent wrist shows neither step nor gap.
- **Hands**. The finger bones were scaled with the face, the hand mesh with the forearm: up to 18% apart, so fingers
  bent beside their knuckles. Both now follow the forearm, and the mesh
  is laid on all finger joints at once; going by the hand bone's axes had left it turned by some 25 degrees, which
  showed only when an OK ring that measured closed was open in the picture.
- **Gestures**. Fingers curl square to their own direction: bent about the knuckle line, which is slanted, the index
  finger of a fist stuck out. The angles of a fist are searched per hand, so that the tips rest on the palm.

## Likeness, and photos where limbs touch

- **Whose face?** In a full-body photo the shape model gives the face some hundred points, and it came out narrower,
  with a longer nose and a sterner mouth. We had warped the photo onto that face, which hid the misfit in numbers and
  showed it to everybody else. Now the statue is warped onto the photo instead: x and y by the same landmark
  warp, depth by MediaPipe's relief fitted to the statue's own.
- **A mask**. Hidden skin had one flat tone per limb, so the photo's face ended in a visible rim. The colours of the
  face now run on round the head (a harmonic fill drawn towards the usual tone). Texels just outside a UV island had
  kept the old colour after a repaint, which drew dashed dark lines along the seams.
- **Half a head**. Sunglasses pushed up made a flat top with a peak. The template's skull, placed by the landmarks,
  says how high a head must be; whatever is lower is pushed out, nothing else is touched.
- **Touching limbs**. Arms and legs can be cut free with thin sheets along the limb, but what was hidden has to be
  guessed, and with crossed legs under a skirt the result was worse than none. Keeping the photographed pose is
  the default there; freeing the limbs is a choice.
- **The mask came from the light.** A face lit from one side is half in shadow (9 against 20 in linear light, on a real
  photo), and we painted that shadow on. The light is evened out over face and neck before anything is painted
  (`post/light.py`), towards the better lit half, leaving eyes, brows and mouth out of the measurement.
- **Flat faces.** From the tip of the nose to the jaw's corners generated faces have 55-60% of a real head's depth, and
  MediaPipe's depths, about 73%, are no yardstick either. Two thirds of the relief now come from the template head,
  one third from the photo's landmarks. A single front view does not show a profile, so this is a likely one.
- **The silhouette is evidence.** Row by row the head is made as wide as the cut-out in the photo (`match_outline`);
  the generated skull narrowed above the brows, and hair lay flatter than it does.
- **A mushroom.** Filling a crown with one centimetre of hair for everybody made cropped hair bulge over the temples:
  the thickness is now measured round the temples.
- **Your own depth.** The typical relief is right on average and wrong for everybody. GNM, Google's parametric head,
  is fitted to the photo's landmarks, and the photo's 478 points are cast onto it; near the outline, where the rays
  graze the cheek, the nearest skin facing the camera counts instead. It is optional: it wants Python 3.12 and 6 GB.
- **A flap under the chin.** Below the jaw two skins crossed, the statue's and the template's, and strips of either
  came to the front. The template is now laid onto the statue there and replaces it down to the neck (`rig/jaw.py`).
- **Purple skin.** In front of a stage wall the face had more blue than green, which no skin has in white light. That
  rule finds coloured light without guessing about anybody's tone; every other photo is left as it is. One factor for
  the whole photo turned a grey coat yellow, as the light was warm from one side and blue from the other: skin is now
  brought to its usual hue place by place, and the rest only loses its excess of blue (`prep.colour_cast`).
- **Seven gigabytes for a neck.** Looking for the nearest point of the head from the feet makes most of its triangles
  candidates for each vertex. Only vertices near the head are asked now, in portions: 2 GB at the peak.
- **Everybody lost their toes.** The part labels call shoes "accessories", like cups and bags, and accessories were
  kept only around the head. A pale pair on a white floor vanished completely; darker ones merely lost their tips, in
  every full-body example, and nobody had noticed. What the legs end in is kept now (`prep/mask.py`).
- **Lines on the throat.** Rendering colour, light and shape apart showed three causes: the photo's own compression
  blotches and cords, lit a second time; the template's throat, painted in the face's pink and ending in a step; and
  the end of that throat standing off like a collar. Each has its own remedy (`calm_neck`, `bare_skin`, `settle`).
- **Twigs.** The generated shape turns a loose strand into a stick. What is thinner than a lock is laid back onto the
  hair (`post/wisps.py`), and hair hanging down the back, once painted as shirt, is found by standing out from it.
- **Still a mask, though the light was even.** Rendered as clay the head was one smooth surface; only its colour changed.
  The filled cheek had luminance 0.53 where the photographed front had 0.38, and no pores. The sides now take the
  front's light and hue along the surface (`rig/texture.py`, `even_tone`), and the skin's own fine pattern.
- **Square faces.** The template followed the photo's jaw to a millimetre, but the statue's cheeks stood 3-6 mm past it
  on both sides. Its skin is drawn in to the photo's outline (`rig/outline.py`), not on heads turned away.
- **Half a pair of glasses.** Part labels catch scraps of a frame, and the generator turns them into bumps. The rims are
  traced from the middle of each lens, filled with clean skin before the shape is made, and built as rounded bars
  that hang on the head bone (`prep/glasses.py`, `rig/glasses.py`). Eyes behind dark lenses cannot be known.
- **Beards and hats.** A beard was taken for shadow and a beanie for skin or hair. Both have masks of their own now.
- **Shards at the temples.** Skin follows the photo, hair a few millimetres over it does not, and the triangles between
  them folded. The move is evened out there, near the face only: further off, locks sank into the shoulders.
- **Colours running into each other.** The statue is one skin over head, hair and clothes, and the photo's border
  between hair and cheek never quite meets the shape's. Every repair of that border left another seam. Now the head is the
  clean template all round, and the statue's hair only says where hair is: it becomes an even volume with locks combed
  over it (`rig/hair.py`). The statue's neck stays, its cut edge laid under the jaw.
- **A repair that made folds.** Evening out a move along the mesh, sliver by sliver, turned 75 folded triangles into
  577, and they were the scratches on the throat. Averaged over distance in space they go down to one.
- **Is it them?** Every build now ends with a measurement: the avatar's face is drawn from the front, read by the
  detector that read the photo, and both sets of features are laid over each other. Thirteen builds came out 0.6 to
  3.3% of the eye distance apart; two different people are about 6% apart, so a warning starts at 5%. It measures
  proportions, not skin or hair (`likeness.py`).
