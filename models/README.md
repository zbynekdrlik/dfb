# Weights

`voice.dfnn` is the network of stage 2: 512 units, 48 kHz, steps of 64 samples (1.33 ms). It is used together with the canceller and the cuts of `dfb-core` (`Canceller::load`, then `cut_howls(true)`), in the benchmark as `live:models/voice.dfnn`.

It was trained on public recordings only. No voice, room or instrument of our own is in it. Weights that learned from our people's voices do not belong here (see `AGENTS.md`).

## How it was made

Trainings one after the other, each from the end or a middle step of the one before, on loops made of public voices, instruments, measured and simulated halls (`training/dfbtrain`): 256 units, the same network widened to 512 (16,000 steps), and 20,000 more steps with every kind of loop in its fixed share. `voice.dfnn` is the mean of the weights at steps 6,000 and 12,000 of the last one. The mean of two states of one training is better than either of them, at no cost while it runs.

It was chosen among eight candidates by a rule written down before the last of them existed: it must pass `harm` on all 17 recordings, then the highest mean of `useful` over 80 cases of the valid halls and voices, and among those within 0.3 dB the one with the fewest howls that stay (ticket #1).

## What it does

**It keeps a loop from running away. It does not yet make the voice usefully louder.** Long before a loop runs away, tones whistle with every word. How much louder the voice may get until that is worse than today (`clean`, 24 cases each of the valid measured halls):

| | clean, median (worst tenth) | a notch filter as consoles have it |
|---|---|---|
| speech | **+2.4 dB** (-0.6) | 0.0 dB (-6.2) |
| singing | **+0.3 dB** (-1.2) | -0.3 dB (-14.7) |

The next training aims at this number. The table below says when the loop runs away, not how loud a hall may have it; the first version of this page gave these numbers as the gain, which was wrong.

| | useful, median (worst tenth) | a notch filter as consoles have it | howls that stay when it is switched on into them (notch filter) |
|---|---|---|---|
| speech, 60 measured halls | **+14.8 dB** (+9.8) | +4.8 dB (+2.5) | 4 (19) |
| speech, 60 simulated halls | **+14.8 dB** (+9.8) | +2.2 dB (+0.9) | 5 (46) |
| singing, 100 measured halls | **+13.2 dB** (+7.0) | +3.5 dB (+1.0) | 9 (38) |
| singing, 40 simulated halls | **+12.6 dB** (+9.0) | +1.6 dB (0.0) | 0 (23) |

No howl stayed after somebody steps in front of a loudspeaker. At a normal gain the voice loses 0.1 dB, 6 dB louder 0.2 to 0.3 dB. One step of 1.33 ms takes 0.43 ms on a small quiet processor (Ryzen 3 4100), 99.9 % of them less than 0.62 ms.

`useful` is how much louder the voice comes out of the loudspeaker just before the loop runs away, against today's channel. At that level it already whistles with the words. The numbers come from the halls and voices that were never used for training or for choosing, and were taken once.

### Where it is weak

- Switched on only when a microphone is already howling, it does not end every howl. Running from the start it holds far more.
- Where nothing rings it should leave the sound alone: at most 0.5 dB in the voice, 1 dB in the pauses. It keeps to that on all 17 recordings used for choosing, but on 2 of the 12 kept for the end (instruments beside the voice) the voice gets 0.5 to 0.6 dB quieter.
- In the first seconds after switching on it takes too much from some held notes (9 of 42 of the valid ones).
- Above the ringing point the voice loses some of its level; the table counts that in.
- Made-up rooms that return the highest treble (14 to 24 kHz) at full level make it ring. None of the 2160 measured ways from a loudspeaker to a microphone is like that.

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
