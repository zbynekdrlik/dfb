# dfb: a neural network that lets only the voice through

Status: approved by the owner on 2026-12-22 (#1). Decisions marked **owner** are the owner's; everything else is Claude's call and can be changed.

## Intent

A microphone hears its own loudspeakers. Above a certain gain that loop howls, so the FOH engineer has to keep voices quieter than wanted. dfb removes the loudspeaker sound from the microphone before it goes round again, so the voice can be louder before anything rings.

The owner wants our own solution, not a purchased plug-in. It may stand on existing work and be trained further (**owner**, 22.12.2026). The chosen way is a small neural network on each microphone that passes the voice and removes the rest (**owner**, 22.12.2026).

## Goals

1. **More gain before feedback.** At least 6 dB more on Hand 1 in our hall: the extra stable gain with the network on, minus whatever voice level the network takes away. Vendors of similar products claim about 10 dB; that is the later target.
2. **Added delay of at most 3 ms** (target in the approach the owner chose). This design adds 1.33 ms when Live hands over whole blocks, and 2.67 ms at worst.
3. **No clicks.** The owner's rule for the PA is zero (dasio#22). The plug-in never makes Live miss a block.
4. **The voice stays natural,** also with the gain raised by 6 dB, because that is how it will be used. At normal gain the engineer cannot tell on from off, or prefers on. The stage sound around the voice stays too: the network is no gate (**owner**, 22.12.2026).
5. **Speech and singing** with one network. Speech is proven first.

## Non-goals

- Instruments, choirs and room microphones.
- Subtracting the loudspeaker signal with the PA feed as a reference. It may become a second stage later.
- A hardware box, macOS, a product for sale.
- Fixing the existing stalls of band Live (dasio#22) or dropouts on the PA path (dasio#207).

## Anti-goals

- A voice from our recordings leaves our machines: no cloud training, no public upload link, no audio in git. The repository is public since 22.12.2026, so weights trained on our people's voices stay out of it too, unless the owner says yes to that. Weights trained only on the public CC BY voices may be in it.
- Code copied from No-Feed. It has no licence. Only its published method and results are used.
- A result that is good only in simulation and is called done.

## Where it runs

The PA path of Hand 1 (dasio#207): UHF receiver, Dante, Yamaha AIC128-D card, **master Live**, the same card, Dante, PA. Read on the FOH PC on 22.12.2026:

| | master Live | band Live |
|---|---|---|
| Sample rate | 96 kHz | 96 kHz |
| Block | 128 samples (1.33 ms) | 256 samples |
| Delay reported by Live | 3.33 ms | 14.0 ms |
| CPU | about 1 thread | about 4.2 threads |
| Known trouble | dropouts being logged (dasio#207) | stalls at song start and stop (dasio#22) |

So the first live test is **Hand 1 in master Live**: one microphone, speech, the shorter path and free CPU. The singers in band Live follow only when the plug-in has proven itself and dasio#22 allows more load. Changes in a Live set go through fohmixer.

**The chains, read from the saved sets on 22.12.2026:**
- Hand 1 (master): Trim In, Pro-Q 4, Gate, Compressor, card. The dfb plug-in goes **right after Trim In**, before the EQ and the gate.
- A singer (band): Trim IN, high-pass, Gate, Pro-Q 4, Auto-Tune, group, then master and its room EQ. The plug-in goes right after Trim IN.
- Live records a track's input, so all recordings are from before these devices.
- "Off" in every measurement means today's chain, with its gate and compressor on. The simulated loop contains a gate and a compressor too, because they change when it rings.

## Data

**Our recordings** on the FOH PC, outside this repository:
- More than 600 GB of single vocal microphones, over ten singers, 2021 to today.
- About 19 GB of speech from the hand microphones in 2026, roughly 18 hours.
- The six files checked are 96 kHz, 24-bit, mono, with content up to 20 kHz. Older files are not checked.

What the samples showed (45 s of one song from five singers, 45 s of Hand 1):
- **Singers:** each file is that singer's own raw microphone. In their pauses the stage is still there, 18 to 31 dB below the singing. No public dataset we found has this.
- **Hand 1:** a quiet room. The pauses are 45 dB below the speech and the voice fades into them smoothly, so nothing cuts them.
- **Level differs a lot.** The loud parts of Hand 1 sit near -48 dBFS, those of the singers near -26 dBFS. The network must not depend on absolute level.
- **These files are no "correct output".** They already contain the PA's return of the singer's own voice, and nobody can hear that in the pauses. As targets they would teach the network to pass the very sound it should remove.

**Public data**, only with a licence that allows any use: VCTK (speech), VocalSet, LM-SSD, Jingju a cappella, vocadito and EMVD (singing), all CC BY. EARS, GTSinger, OpenSinger and Vocal92 are non-commercial and are not used. URSing is not used either: artificial reverb was added to its voices.

**How a training example is made:**
1. **Dry voice** (since 22.12.2026 the target is the voice with its room and stage sound, as the microphone would hear it with the PA off; a dry target made the network work like a gate, which the owner did not want): public data, and new recordings of our own people with the PA off (stage 3, about 10 minutes each, same microphones, Slovak speech and singing).
2. **Stage sound:** pauses cut from our existing recordings, mixed in at the measured distances and worse.
3. **The feedback loop:** microphone, processing delay, gate, compressor, limiter, loudspeaker, room, back to the microphone. Rooms are simulated at first; loops measured in our hall are added in stage 4.

The existing recordings also set realistic levels and serve as listening tests. One share of the singers, and all recordings from the newest month, are used only for tests.

**Storage and compute:** dev1 is shared and had 117 GB free when checked. The dataset is kept at 48 kHz, 24-bit, capped at 30 GB in `~/data/dfb` (about 58 hours). It comes from the FOH PC over our own network, through the fleet gateway in pieces under 5 MB at low priority. Training runs on dev1's RTX 2070 SUPER (8 GB, idle when checked); if in-loop training is too slow there, dev2 is asked for.

## Architektúra

```
crates/dfb-core     STFT, features, network inference. Real-time safe, no plug-in code
crates/dfb-bench    command line: closed-loop benchmark, WAV in and out, CPU measurement
crates/dfb-plugin   VST3 for Ableton Live on Windows, built on nih-plug
training/           simulation of the loop, dataset, training, export (Python, PyTorch)
```

- Rust is the house stack. `dfb-core` knows nothing about the plug-in, so another host can use it later.
- **Stack exception to approve:** training in Python with PyTorch. The research code and the tools are there; Rust has no equal. Python never runs on the FOH PC.
- nih-plug is under ISC, its VST3 bindings are GPLv3. That is fine for our own use. For a sale the thin plug-in crate would be rewritten on Steinberg's SDK, which is MIT now.
- No web UI and no service, so the tray, dashboard and dcontroller contract do not apply to the plug-in.

### Signal path

- The network sees the last 21.3 ms of the microphone every 1.33 ms (2048 samples, step 128 at 96 kHz) and gives a gain for each frequency.
- The output is built with a short 256-sample window in steps of 128. When Live hands over whole blocks of 128 or 256 samples, the added delay is 128 samples, **1.33 ms**. If Live cuts blocks into odd pieces, the plug-in must buffer and the delay is 256 samples, **2.67 ms**. Stage 4 measures which one it is; the delay is then fixed.
- If the voice suffers, a 384-sample window (one more step, 2.67 ms with whole blocks) still fits the 3 ms.
- One step is one block of master Live, so every block costs the same. Band Live gets two steps per block.
- At 48 kHz the same network runs with 1024 and 64 samples. Training runs at 48 kHz, the plug-in at 96 kHz. Above 20 kHz the gain follows the highest band.
- Input level is normalised by a slow running estimate, so -48 and -26 dBFS look alike to the network.

### Network

- Start: a causal recurrent network (two GRU layers, about 1 million weights) that gives one gain per band. No-Feed shows that this size works in simulation, with a coarser step.
- Removing voice costs twice as much in training as leaving residue.
- **Trained inside the loop.** After the first round the network runs inside simulated loops, and it is trained further on what it hears there. Without this, a canceller becomes unstable at high gain (arXiv 2606.03832, 2309.16048).
- Weights from public voices live in the repository, weights from our own voices only on our machines. Every weights file names the code version, the dataset list and its benchmark result.

### Plug-in

- Mono, one microphone per instance. Parameters: Amount (0 to 100 %), Bypass, Safety drop (default 12 dB). A read-only value shows how many dB are being removed. Live's own device view is the interface; there is no window.
- No memory allocation, lock or file access on the audio thread.
- **Fault and Bypass** pass the dry microphone lowered by the safety drop. At full level it could howl, because the gain was raised with the network on; muting would lose the preacher. The engineer sets the drop to 0 for comparisons at normal gain. Live's own on/off switch of the device cannot be protected this way, and the label says so.
- It does not report its delay to Live by default, because Live would then delay all other tracks.

## The benchmark comes first

The same closed-loop benchmark judges every version, from the first day:

1. **Useful extra gain:** a voice speaks or sings while the gain rises until the loop rings, without and with the processing. The result is how much louder the hall hears the voice just below that point, read at the loudspeaker. A box that only turns everything down by 6 dB scores 0.
2. **Voice damage:** level and spectrum of the voice against the dry voice, at normal gain and at 6 dB more, on people the network never heard.
3. **CPU:** the longest and the 99.9th percentile time per step.

It is run on: nothing, a simple automatic notch filter of our own, and each network. Beating the notch filter is the first real test.

## Stages and gates

| Stage | Result | Gate |
|---|---|---|
| 1. Benchmark | loop simulator, benchmark, notch filter, numbers for "nothing" and "notch" | the simulated loop starts to ring within 1 dB of the calculated limit |
| 2. First network | trained on public data and simulated rooms | at least 6 dB useful extra gain in simulation, better than the notch filter, voice level within 1 dB at normal gain and 3 dB at 6 dB more; a first CPU number |
| 3. Our microphones | stage sound from our recordings, dry takes with the PA off, training inside the loop | the numbers of stage 2 hold with real stage sound; the owner compares samples by ear |
| 4. Plug-in | VST3, tested in a separate Live or test host, then the loop of the hall measured | output equals the training code; 99.9 % of steps under 0.45 ms (a third of a block); one hour without a missed block |
| 5. Hand 1 | the plug-in on Hand 1 in master Live | goals 1 to 4 in our hall |
| 6. Singers | the plug-in on the singers in band Live | goals 1 to 4 with five instances, each step under 0.25 ms, no new misses in dasio's log |

If stage 2 misses its gate, the network or the delay is changed before anything touches the FOH PC. If the gain in the hall is much lower than in simulation, the simulator is corrected with the measured loops, and stages 2 and 3 are repeated.

**Measuring in the hall (stage 5):**
- Hand 1 on a stand at three places (pulpit, stage edge, nearest point to the PA), with a small loudspeaker in front of it that plays recorded speech. A silent microphone would overstate the result, because the network could simply close.
- At each place the gain goes up in 1 dB steps until ringing starts, with the network off and on. The PA stays under a limiter. The numbers go on the ticket.
- **Clicks:** first an hour without the plug-in, then an hour with it. The plug-in logs the time of each of its steps, so a dropout that it caused can be told from the ones dasio#207 already follows. It may cause none.

## Approaches considered

1. **Own network that passes only the voice (owner's choice).** Works as an insert on any microphone and needs no other signal. Weak spot: singing with drums in the microphone, which is why our own recordings matter.
2. **Subtracting the loudspeaker signal.** We know the PA feed exactly, and the voice stays more natural. Weak spot: a moving microphone. In Nullyn's simulation 31.6 % of runs with a walking performer howled, against 0.6 % with a static one. Kept as a possible second stage.
3. **Training a large pretrained model further (DeepFilterNet, DPDFNet).** Best cleaning, but they build their output in 20 ms windows and steps of 10 ms, and the published DeepFilterNet models also look ahead. That is too slow for the PA path. Possibly a teacher for our network.

## Risks

- **Simulation is not the hall.** All open-source results are simulated. The hall is measured in stages 4 and 5.
- **Hand 1 is an easy case.** Its room is quiet. Success there says little about singers next to drums; stage 6 has its own gate for that.
- **CPU.** No-Feed reports 10 to 15 % of a core at half our step rate, so expect 20 to 30 % of a core per microphone, 0.27 to 0.40 ms per step, before optimising. That fits Hand 1. Five singers would take 1.0 to 1.5 cores of band Live, so they need a smaller network or faster code.

## Left to the builder

Band layout, exact layer sizes, loss details, the notch filter's algorithm, how passages with low bleed are found, file formats, CI layout.
