# Snowfall to Snowflake

Thousands of small dots fall like snow, swirl together and build a glowing ice crystal, then crumble back into snow and start again. Underneath, the code that draws it types itself out in step with the animation.

It is a single Python file that opens a live window or saves a vertical video ready for Reels, Shorts and TikTok.

![Left and centre: the snowflake with the code panel. Right: the snowflake on its own.](preview.png)

*Left and centre: with the code panel (default). Right: `--no-code`.*

## Setup

You need Python 3.8 or newer. Download or clone this repository, open a terminal in its folder, and run:

```
pip install -r requirements.txt
python snowflake.py
```

If you already have the older `pygame` package, remove it first with `pip uninstall pygame`. It conflicts with `pygame-ce`, which this project uses.

## With or without the code panel

| What you want | Live window | Save as video |
|---|---|---|
| Snowflake **with** code | `python snowflake.py` | `python snowflake.py --save` |
| Snowflake **only** | `python snowflake.py --no-code` | `python snowflake.py --save --no-code` |

The panel shows real functions from `snowflake.py`: the falling code during the snowfall, the gathering code while the crystal forms, and so on. To hide it permanently, set `SHOW_CODE = False` at the top of the file.

## Saving a video

`--save` writes `snowflake.mp4` in the current folder: 1080x1920, 60 fps, one full loop of about 24 seconds, no audio. It replaces an existing file with the same name.

```
python snowflake.py --save my_video.mp4
python snowflake.py --save --fps 30
python snowflake.py --save --size 1080 1080
```

No window opens while it saves; progress is shown in the terminal. A slower computer takes longer, but the video is just as smooth.

## Keys

| Key | Action |
|---|---|
| Space | Restart |
| P | Pause or resume |
| F | Fullscreen on or off |
| Esc | Quit |

## Options

| Option | What it does |
|---|---|
| `--no-code` | Hides the code panel |
| `--save [FILE]` | Saves a video instead of opening a window |
| `--size W H` | Window or video size in pixels |
| `--fps N` | Frame rate of the saved video (default 60) |
| `--quality LEVEL` | `auto` (default), `high`, `medium`, `low` or `lowest` |
| `--software` | Draws without the graphics card |

## Performance

At start-up the script times itself and picks the best quality that stays smooth. It draws with the graphics card through OpenGL 3.3, and switches to the processor if that isn't available. The current fps is shown in the window's title bar.

If it still feels slow:

- Try `--quality low` or `--quality lowest`.
- Use a smaller window, for example `--size 405 720`.
- On a Windows laptop with two graphics chips, set `python.exe` to "High performance" under Settings > System > Display > Graphics.

## Make it your own

The settings are at the top of `snowflake.py`:

| Setting | Changes |
|---|---|
| `DENSITY`, `DOT_SIZE` | How many dots, and how big |
| `FLAKE_SIZE` | Size of the snowflake |
| `AMBIENT_SNOW` | Background snow |
| `BLOOM`, `TRAIL` | Glow, and streaks behind flying dots |
| `CODE_SIZE`, `CODE_HEIGHT` | Text size and height of the code panel |
| `SNOW_ONLY`, `GROW_START`, `GROW_END`, `RELEASE`, `CYCLE` | Timing, in seconds |
| `SKY_...`, `ICE`, `LAVENDER`, `ROSE` | Colours |

## How it works

1. **Shape:** one arm of the crystal is built from faceted bars covered in dots, then copied six times.
2. **Motion:** each dot has a falling path and a place in the crystal. It leaves the snowfall at its own moment and curls into place, from the centre outwards.
3. **Light:** every dot knows which way its ice face points, so glints move across the crystal as it sways in 3D.
4. **Drawing:** the dots are drawn as soft points of light, with a glow added on top.

## Files

- `snowflake.py`: the whole program
- `requirements.txt`: the packages it needs
- `preview.png`: the image above
