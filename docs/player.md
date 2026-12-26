# Viewer, player and motions

[Back to the README](../README.md)

## Viewer
```bash
photo2avatar view out/selfie       # http://127.0.0.1:8765/ opens in the default browser
```

![Viewer](../examples/viewer.jpg)

The photo, the statue on a turntable and the avatar side by side. Type a sentence, pick English or
Turkish and press *Speak*: the browser's own speech synthesis talks, if a voice for that language is installed
(otherwise the lips move alone), or pick an audio file of the text. Choose a mood, a camera and a motion. The page
loads three.js from jsDelivr; the server only hands out the files it shows.

## Player

The player is one small module you can take along (`photo2avatar/player/`: `player.js` and `lips.js`). It needs
three.js in the page's import map and nothing else:

```js
import { Player } from "./player/player.js";
const p = new Player(document.getElementById("stage"));
await p.load("avatar.glb");
p.say("Merhaba!", { lang: "tr" });              // the browser's voice, or { audio: anAudioBuffer }
p.play("wave");                                 // p.motions lists what the file has
p.mood("happy");  p.view("upper");              // neutral happy sad angry surprised; head upper full
```

- **Lips** (`lips.js`): Turkish is read letter by letter as it is written, English by about ninety spelling rules;
  numbers are spelled out. Neighbouring sounds blend into each other, and the lips really close on p, b and m.
  With a recording, words are laid only over the parts where something is heard and vowels open with its
  loudness; with the browser's voice, the lips are pulled back in step at each word it reports. If your speech
  service gives word times, pass `words: [["merhaba", 0.1, 0.6], ...]`.
- **Life**: breathing and a slight sway, blinks (sometimes double), small eye movements, eyes and part of the head
  turned to the camera, little nods while talking.
- **Layers**: rest pose, idle loop, motions fading in and out, then the head's own turns, so a wave can start in
  the middle of a sentence or of another motion.
- **Walking**: `await p.walkTo(x, z, { face, pace })` goes to a point on the floor (metres) on feet that do not slide and
  turns to `face`; `await p.tap(point)` lifts the hand and touches a point in space with the index finger;
  `p.focus = point` looks there instead of at the camera. Points are `THREE.Vector3`; the
  avatar has to be a full body with free limbs.
- `new Player(el, { manual: true, seed: 7 })` runs only when you call `tick(seconds)` and repeats exactly: that is
  how the checks and the pictures here are made.

Bone and shape names follow common conventions, so the file also works in other avatar players, for example
[TalkingHead](https://github.com/met4citizen/TalkingHead).

## Motions

Every avatar carries its own animations inside the GLB, made in Blender for that avatar's proportions: `idle`
(breathing and a slight sway), `nod` (yes) and `shake` (no) for all, and for full bodies `wave`, `turn` (a full turn
in place on small steps, pivoting on the planted foot), `ok`, `handup`, `thumbsup`, `shrug`, `namaste`, `tap` (the index finger touches
something) and `walk` (one stride on the spot, a loop). Poses are
given as directions in space and solved on each avatar's own bones: where the wrists have to be so that the palms
meet in front of this chest, which way this hand's fingers curl. They are ordinary glTF animations, so three.js
(`AnimationMixer`), model-viewer, Blender or a game engine play them as they are; only the bones a motion needs are
animated.
