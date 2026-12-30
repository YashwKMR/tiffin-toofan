# Tiffin Toofan

A 3D cycling game for phones. You are a Mumbai dabbawala with ten tiffins, riding from Dadar to Nariman Point before one o'clock. Dodge taxis, buses, cars, cows and app riders, wipe paan off the screen, and drink cutting chai for a burst of speed.

<table>
<tr><th width="25%">Start</th><th width="25%">Crawford Market</th><th width="25%">A delivery</th><th width="25%">Chai break</th></tr>
<tr>
<td><img src="screenshots/title.jpg" alt="Title screen with the rider and three instructions"></td>
<td><img src="screenshots/crawford-market.jpg" alt="Riding towards the yellow Crawford Market board"></td>
<td><img src="screenshots/delivery.jpg" alt="Riding through a marigold gate as an app rider pulls alongside"></td>
<td><img src="screenshots/cutting-chai.jpg" alt="Close-up of the rider drinking cutting chai"></td>
</tr>
<tr><th width="25%">Paan on the lens</th><th width="25%">Toofan speed</th><th width="25%">Marine Drive</th><th width="25%">The result</th></tr>
<tr>
<td><img src="screenshots/paan.jpg" alt="A red paan splat covering most of the screen"></td>
<td><img src="screenshots/toofan.jpg" alt="A bus knocked into the air during a chai boost"></td>
<td><img src="screenshots/marine-drive.jpg" alt="Palms and the sea on Marine Drive"></td>
<td><img src="screenshots/result.jpg" alt="Result screen: 9 tiffins hot, 1 went hungry, 630 rupees"></td>
</tr>
</table>

## Play

The game is a static page with nothing to install or build. Serve this folder with any web server:

```
python3 -m http.server 8000
```

Then open http://localhost:8000. Double-clicking `index.html` won't work, because browsers block a page opened from disk from loading its models.

You need a browser with WebGL 2 and an internet connection, since three.js and the fonts load from public CDNs.

| | Phone | Keyboard |
|---|---|---|
| Steer | Drag | Left and right arrows, or A and D |
| Throw vada pav | Burger button | Space |
| Drink cutting chai | Glass button | Up arrow, W, C or Enter |
| Pause | Pause button | P or Esc |

The game lowers its own graphics setting if the phone can't keep up. You can also switch it by hand from the pause menu.

## What's in here

- `index.html` is the whole game: screens, rules, renderer and shaders. Edit it directly.
- `models.json` holds every 3D model, packed.
- The `.jpg` and `.webp` files are textures, skies and button icons. The `.mp3` files are the music and the sounds.
- `screenshots/` has the pictures above, taken from the game itself.
- `source/` has the scripts that made those files. You only need it to change a model, a texture or a sound.

## Rebuilding the assets

Run each script from inside its own folder. It overwrites the finished file at the top of the repo.

```
pip install numpy scipy opencv-python pillow soundfile pyfqmr bpy

cd source/models      # models.json, then the three button icons
python3 mk_rider.py && python3 pack.py
python3 icons.py

cd ../textures        # skytex.py also needs gcc
for f in tiles surf roadtex leaves skytex; do python3 $f.py; done

cd ../audio           # needs ffmpeg
python3 music.py && ffmpeg -y -i music.wav -b:a 96k ../../music.mp3
python3 sfx.py && ffmpeg -y -i sfx.wav -b:a 64k ../../sfx.mp3
```

`bpy` is Blender as a Python package, and each release supports one Python version. These were made with bpy 5.3.1 on Python 3.13.

A few things to know before you change something:

- The `.pkl`, `.npy` and `.npz` files are saved results of slow cloth simulations. To redo them, run `drape_pyjama.py` and `drape_kurta.py` for the rider, and `people.py` then `weights.py` for the crowd.
- `say.py` made the voice clips in `source/audio/voice/`. It needs the Kokoro model files named at the top of the script.
- `sfx.py` writes `sfx.json`, the start and length of each sound. If a length changes, copy the new numbers into `SFX` in `index.html`.
- `WANT` in `index.html` is the total size of the models and textures. The loading bar uses it, so update it if they change much.

## Credits

- [three.js](https://threejs.org) r128 and [pako](https://github.com/nodeca/pako), MIT licence
- [Baloo 2](https://fonts.google.com/specimen/Baloo+2) and [Yatra One](https://fonts.google.com/specimen/Yatra+One), SIL Open Font License
- Human bodies start from the [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh, CC0
- Spoken lines are original and use stock Hindi voices from [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), Apache 2.0

Everything else, including the music, was made for this game by the scripts in `source/`.
