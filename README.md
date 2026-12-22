# rustjay-audio-model

Training data, labels and scoring for rustjay-engine's audio tracker (the engine's `AUDIO_ML.md`, M1).
Python, plus `ffmpeg` and a release build of transit's `transit-cli`. The scripts are stdlib only, except
`features.py`, which declares numpy inline: run it with `uv run --script`. Audio lives on the data drive
(`/Volumes/Vid_archive/ColdStore/rustjay-audio-model/`), never in git.

| Script | What it does |
|---|---|
| `render.py SONG.toml OUT [--seed N] [--bpm X]` | outline song → `.dawproject` → transit: mix and stems (24-bit FLAC, 48 kHz) and `labels.json` |
| `render.py --train OUT FIRST COUNT` | `outline.py --random` songs, one per seed, each at a seeded tempo from 110 to 175 BPM; a rerun skips finished ones |
| `fetch_slakh.py DIR` | Slakh2100 from Zenodo in 8 parallel byte ranges (Zenodo serves ~150 kB/s a connection), md5-checked and unpacked; a rerun resumes |
| `score.py LABELS.json BEATS.csv` | the engine tracker's beats (`cargo run -p rustjay-audio --release --example listen -- --file mix.f32 48000`) against the labels, per section |
| `features.py AUDIO OUT.npy` | the engine's log-mel (80 bands, 100 fps, float16 `(frames, 80)`), at the file's own rate; `--slakh DIR OUT_DIR` caches every Slakh mix |
| `slakh_labels.py DIR OUT_DIR` | Slakh2100 labels in the renders' `labels.json` form |

The self-checks:
- `python3 render.py --check`;
- `python3 score.py --check`;
- `python3 slakh_labels.py --check`;
- `uv run --script features.py --check LISTEN`, where `LISTEN` is a release build of the engine's `listen` example. It compares against the engine's own log-mel (`listen --mel`) at 44.1 and 48 kHz: the max difference is 1e-5, and a one-sample frame shift reads 0.016.

## Renders

transit opens a `.dawproject` with notes, tempo and markers but no devices (transit's known issue
K117): every track plays the default instrument. `render.py` puts a sampler with one drum sample on
each of outline's drum tracks (Kick, Clap, Hats: all on note 36, a new kit's first pad), a random
`macro_oscillator` patch on the others, random track volumes, and a random compressor on a master
track it adds. Each choice is recorded in `labels.json` under `render`.

- **Kit folders hold copies.** transit's kit loader skips symlinks, and a failed load is a reply,
  not an error: `render.py` checks each one loaded.
- **Paths are absolute.** transit resolves a relative kit folder against the session's folder.
- **Stems are bounced with the master compressor bypassed.** transit's stems carry the master's
  processing, and a compressor run on one stem is not that stem's part of the mix. They do carry
  the track's fader (−20 dB on the fader is −20 dB in the stem): a stem is its track's part of the
  mix before the master.
- **Track ids come from a first pass** that opens the project, adds the master and saves: transit's
  ids follow the import's own (the master is not track 8 of 8).
- About 3.5–4.5× real time: 54 s for a 232 s song, 230–260 MB of FLAC.
- Every random song shares outline's one arrangement (four-on-the-floor kick); Slakh brings the other genres.

## Labels

Exact, from the notes. An onset is the note's time plus its sample's attack: the first sample at a
tenth of its peak, measured at the file's own rate. Beats and downbeats come from the tempo (outline
writes one tempo, 4/4). The render is sample-accurate: every hit of a sample lands at the same offset
from its note (spread 0.02 ms).

## Slakh2100

`slakh/slakh2100_flac_redux` on the drive is the redux release: duplicated MIDI moved to `omitted`, leaving 1289 train, 270 validation and 151 test tracks, 118 hours. Mixes are mono 16-bit at 44.1 kHz.

`slakh/labels/<split>/<track>.json`:
- **Beats and downbeats** come from the stem MIDIs' tempo map and time signatures (not `all_src.mid`'s, which is off the audio on 874 tracks): a beat on every 1/denominator note, a downbeat on every bar. 1375 tracks are 4/4 throughout; 1196 have one tempo, with a median of 110 BPM.
- **Onsets** are the MIDI note-ons of the stems the mix renders (`audio_rendered`):
  - Kick: drum notes 35–36;
  - Clap (snare and clap): 37–40;
  - Hats: 42, 44, 46 (43 and 45 are toms);
  - Bass: every note of an `inst_class: Bass` stem.

  1677 tracks have drums and 1596 have bass.
- Tempo and time-signature events that aren't 3 and 4 bytes long are skipped (Track00444 has a corrupt one).

`slakh/features/<split>/<track>.npy` is the log-mel cache.

**The engine's DSP tracker on the test split** (engine e9430fb, `listen --file`, scored with `score.py` and per-class onset F within −30/+70 ms of the label). This is the baseline AUDIO_ML's M2 has to beat:

| Test tracks | Beat F | Acc1 | Acc2 | Downbeat F | Kick F (P / R) | Snare+clap F (P / R) | Hats F (P / R) |
|---|---|---|---|---|---|---|---|
| all 151 | 0.763 | 0.647 | 0.934 | 0.478 | 0.28 (0.18 / 0.80) | 0.34 (0.23 / 0.89) | 0.68 (0.61 / 0.89) |
| 81 in 4/4, one tempo, with drums | 0.777 | 0.664 | 0.970 | 0.487 | 0.30 (0.19 / 0.83) | 0.35 (0.23 / 0.91) | 0.70 (0.64 / 0.88) |

The band stand-ins' onsets are imprecise on real arrangements: the Kick band fires on bass and toms too.

## Sets

| Set | Drums | Use |
|---|---|---|
| train | Bitwig factory one-shots (`Bitwig Drum Machines/{Kicks,Claps,Hi Hats}`) | training |
| eval | two CC0 Freesound kits, never in training: `eval-kits.csv` (basic01: spaghettiSFX's Basic Drum Sample Pack 01; cr78: oceansonmars' CR78 Drum Kit, its snares on the Clap track) | regression numbers, published with labels |

Bitwig's samples are licensed for music made with them, not for redistribution: train renders stay
on the drive.

An eval render takes its kit from `KITS`, a folder with `Kicks/`, `Claps/` and `Hi Hats/`:

    KITS=.../kits-eval/basic01 python3 render.py song.toml out --seed 1

## Credits

Slakh2100: E. Manilow, G. Wichern, P. Seetharaman and J. Le Roux, "Cutting Music Source Separation Some
Slakh: A Dataset to Study the Impact of Training Data Quality and Quantity", WASPAA 2019.
<https://zenodo.org/records/4599666>, CC BY 4.0.
