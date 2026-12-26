# Weights

`voice.dfnn` is the network of stage 2: 512 units, 48 kHz, steps of 64 samples (1.33 ms). It is used together with the canceller and the cuts of `dfb-core` (`Canceller::load`, then `cut_howls(true)`), in the benchmark as `live:models/voice.dfnn`.

It was trained on public recordings only. No voice, room or instrument of our own is in it. Weights that learned from our people's voices do not belong here (see `AGENTS.md`).

## How it was made

Trainings one after the other, each from the end or a mixture of the ones before, on loops made of public voices, instruments, measured and simulated halls (`training/dfbtrain`): 256 units, the same network widened to 512, then runs in which every loop has the canceller, the microphone often stands in front of the loudspeaker, and whistling beside the words costs extra (`--beside 0.02`). In the last run half of the music behind the voice comes through a hall. `voice.dfnn` is the mean of two means: one half the last two kept steps (12,000 and 14,000) of the last run, the other half three steps (1,000, 2,000, 4,000) of the run before. A mean of several states is steadier than each of them, at no cost while it runs.

It was chosen on the valid halls and voices, before the numbers below were taken: it must pass `harm` on all 17 recordings kept for that, then the best `clean` in the worst tenth where the microphone stands in front of the loudspeaker. A later run did not beat it.

## What it does

How much louder the voice may be in the hall until more whistles beside the words than today's channel lets through at its working gain (`clean`). Test halls and voices, never used for training or choosing, 40 cases each, taken once on 26.12.2026. The hall was heard for 16 s before, except where it says so; for singing it was heard from somebody who speaks.

| | clean, median (worst tenth) | until 4 dB whistle beside the words | a notch filter as consoles have it, clean |
|---|---|---|---|
| speech | **+8.7 dB** (+3.9) | +9.5 dB (+5.9) | 0.0 dB (0.0) |
| speech, microphone in front of the loudspeaker | **+7.9 dB** (+1.0) | +12.3 dB (+7.7) | 0.0 dB (0.0) |
| speech, walking | **+6.1 dB** (+4.1) | +8.3 dB (+4.9) | 0.0 dB (-0.3) |
| speech, just switched on | **+4.8 dB** (+1.6) | +6.8 dB (+3.7) | 0.0 dB (0.0) |
| singing | **+2.3 dB** (-0.5) | +3.2 dB (-1.0) | -0.8 dB (-8.1) |
| singing, just switched on (20 cases) | **+0.7 dB** (-0.8) | | |

The next table says when the loop runs away and how fast a howl ends. **It is no gain:** long before that, tones whistle with every word. 20 cases each, just switched on.

| | useful, median (worst tenth) | the voice loses at normal gain, 6 dB louder | howls that stay when it is switched on into them |
|---|---|---|---|
| speech, measured halls | +14.8 dB (+8.8) | 0.3, 0.6 dB | 2 |
| singing, measured halls | +11.2 dB (+7.4) | 0.2, 0.6 dB | 2 |
| speech, simulated halls | +14.0 dB (+12.0) | 0.4, 0.8 dB | 0 |

A howl that ends does so within 0.2 s in the middle. None stayed after somebody steps in front of a loudspeaker.

Time for one step of 1.33 ms on a Ryzen 9 7950X with Windows at 96 kHz, an hour in real time: median 0.29 ms, 99.9 % under 0.62 ms.

### Where it is weak

- **A voice and a microphone it does not know:** with recordings of one of our own handhelds it reaches about 3 dB less than with the public voices in the same hall.
- **Singing** gains little, and next to nothing before the hall is known from speech. A held note and its own return have the same partials, and it turns both down.
- Where nothing rings it should leave the sound alone: at most 0.5 dB in the voice, 1 dB in the pauses. It keeps to that on all 17 recordings used for choosing, but on 2 of the 12 kept for the end (a guitar beside speech, drums beside singing) the voice gets 0.7 dB quieter.
- In the first seconds after switching on it does less than later: it has to learn the hall.
- Switched on only when a microphone is already howling, it does not end every howl. Running from the start it holds far more.
- Above the ringing point the voice loses some of its level; `useful` counts that in.

## Learned from

All CC BY 4.0. Cut to pieces, resampled to 48 kHz, set to one level and mixed; the network holds none of the recordings.

| What | Source |
|---|---|
| Speech | CSTR VCTK Corpus, J. Yamagishi, C. Veaux, K. MacDonald, https://datashare.ed.ac.uk/handle/10283/3443 |
| Singing | VocalSet, J. Wilkins, P. Seetharaman, A. Wahl, B. Pardo, https://zenodo.org/records/1193957 |
| | Larynx Microphone Singer-Songwriter Dataset, S. Schwär and others, https://zenodo.org/records/20287765 |
| | vocadito, R. Bittner and others, https://zenodo.org/records/5578807 |
| | Jingju a Cappella Recordings Collection, R. Gong, R. Caro, Y. Yang, X. Serra, https://zenodo.org/records/6536490 |
| | Extreme Metal Vocals Dataset (EMVD), M. Tailleur and others, https://zenodo.org/records/17813678 |
| Halls | ChurchIR, R. Giampiccolo, S. Parrinelli, F. Antonacci, https://zenodo.org/records/14901751 |
| | Spatial Room Impulse Responses at Detmold University of Music, S. V. Amengual Gari, B. Sahin, D. Eddy, M. Kob, https://zenodo.org/records/4116247 |
| | OK5, S. de las Heras, N. Meyer-Kahlen, T. Lokki, J. M. Arend, https://zenodo.org/records/18622201 |
| Instruments | GuitarSet, Q. Xi, R. M. Bittner, J. Pauwels, X. Ye, J. P. Bello, https://zenodo.org/records/3371780 |
| | Groove MIDI Dataset, J. Gillick, A. Roberts, J. Engel, D. Eck, D. Bamman, https://magenta.tensorflow.org/datasets/groove |

Simulated rooms and chords come from `training/dfbtrain`. Only for choosing and testing: the St. Nicholas Chapel of Aachen Cathedral (https://zenodo.org/records/23312556), Auditorium A of the Niels Bohr Institute (https://zenodo.org/records/14212820) and the Arvedi Auditorium in Cremona (https://zenodo.org/records/20098848).
