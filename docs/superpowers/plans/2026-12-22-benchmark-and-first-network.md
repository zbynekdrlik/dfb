# Benchmark and First Network Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A benchmark that says how many dB louder a microphone can go before it rings, and a first network that gains at least 6 dB in it (stages 1 and 2 of the design).

**Architecture:** Rust holds the code that will ship (`dfb-core`) and the benchmark that judges it (`dfb-bench`). Python makes rooms, data and training, with its own batched loop on the GPU that only produces training material. Rooms and weights are files both sides read; a parity test keeps the two sides equal.

**Tech Stack:** Rust 1.100 (`realfft`, `hound`, `clap`, `rayon`, `serde`), Python 3.12 with `uv` (`torch`, `numpy`, `soundfile`, `pytest`).

**Spec:** `docs/superpowers/specs/2026-12-22-voice-network-design.md`. Ticket: #1.

## Global Constraints

- Training and benchmark run at 48 kHz: window 1024, step 64, output window 128. The plug-in will use 2048, 128, 256 at 96 kHz.
- With whole blocks the added delay is one step.
- `dfb-core` does no allocation, lock or file access while processing.
- Only CC BY data (VCTK, VocalSet). No audio and no dataset in git. No code from No-Feed.
- Data lives in `~/data/dfb`, at most 30 GB.
- Nothing in this plan touches the FOH PC.
- CI runs on our own runner. The repository is public since 22.12.2026: runs from outside contributors need an approval.

## Review Focus

1. The same voice 30 dB quieter: the network must treat it the same (Task 5).
2. The loop already howls when the network is switched on: it must end within 1 s (Task 7).
3. Long digital silence, then a voice: no slowdown, no swallowed first word (Tasks 2 and 5).
4. Invalid numbers in the input: silence for that step, then normal work again (Task 2).
5. A long sung note without vibrato: it is a voice, not feedback (Task 6).

---

### Task 1: Loop, limit and ring detection

**Files:** Create `Cargo.toml`, `.gitignore`, `crates/dfb-bench/{Cargo.toml,src/lib.rs,src/fir.rs,src/closed_loop.rs,src/limit.rs}`, `training/pyproject.toml`, `training/dfbtrain/{__init__,rooms}.py`; tests in the Rust modules and `training/tests/test_rooms.py`.

**Interfaces, produces:**
- `trait Processor { fn process(&mut self, block: &mut [f32]); fn reset(&mut self); }` in place, 64 samples a call.
- `PartitionedFir::new(ir: &[f32], block: usize)`, `fn push(&mut self, block: &[f32], out: &mut [f32])`.
- `ClosedLoop::new(room: &Room, delay: usize, gain_db: f32)`, `fn run(&mut self, source: &[f32], p: &mut dyn Processor) -> Run { mic, speaker }`. `mic = source + room(speaker delayed)`, `speaker = limiter(gain * p(mic))`.
- `critical_gain_db(ir: &[f32], delay: usize) -> f32`: `-20 log10` of the largest `|H|` where the phase of the whole loop is zero.
- `rings(source: &[f32], mic: &[f32]) -> bool`: in the last 2 s some 200 ms window has `mic - source` more than 6 dB above the voice's own level.
- Room bank file `DFIR1`: magic, `u32` rate, count, taps, positions (2), then `f32` little-endian. `rooms.make_bank(path, count, seed)`; `read_bank(path) -> Vec<Room { a, b }>`.

- [ ] **Step 1:** Failing tests: `fir_equals_direct_convolution` (error below 1e-4); `limit_of_single_echo` (IR 0.5 gives 6.02 dB); `loop_rings_one_db_above_the_limit_and_not_one_db_below` over 40 generated rooms with noise bursts as source; `bank_round_trip`.
- [ ] **Step 2:** Rooms: a box of 10-30 x 8-20 x 4-10 m, reflections up to order 6 by the image method, a noise tail with RT60 0.6-2.0 s falling faster at high frequencies, loudspeaker band 60-120 Hz to 10-18 kHz with 3-6 random EQ peaks, the direct sound of the PA 6-20 dB lower above 1 kHz (the microphone stands behind or beside it), 0.5 s long, position B 0.3-1.5 m from A. Peak of `|H|` scaled to 1.
- [ ] **Step 3:** Implement, all tests pass. **This is the gate of stage 1.** Commit.

### Task 2: `dfb-core`: windows, gains, safety

**Files:** Create `crates/dfb-core/{Cargo.toml,src/lib.rs,src/stft.rs}`.

**Interfaces, produces:** `trait FrameGain { fn gains(&mut self, power: &[f32], out: &mut [f32]); fn reset(&mut self); }`; `Stft::new(n_fft, hop, gain: G)`; `fn process_hop(&mut self, block: &mut [f32]) -> Fault` with `Fault::{None, Input, Gain}`.

- [ ] **Step 1:** Failing tests: `unit_gain_returns_the_input_one_hop_later` (error below 1e-5, both sizes); `power_of_a_tone_is_equal_at_48_and_96_khz` (within 0.1 dB); `invalid_input_gives_silence_and_recovers` (NaN and infinity; exact output again after `n_fft` samples); `no_allocation_while_processing` (counting allocator); `silence_stays_fast` (after 60 s of zeros a step is not slower than twice a normal step).
- [ ] **Step 2:** Analysis window: rising square-root Hann over `n_fft - hop`, falling over the last `hop`. Output window: Hann of `2*hop` divided by the analysis window. Implement, tests pass, commit.

### Task 3: Today's chain, the notch filter and the score

**Files:** Create `crates/dfb-bench/src/{chain,notch,score,voices,main}.rs`.

**Interfaces, produces:** `Chain { gate, compressor }` (gate -10 dB below speech, 12 dB range, 5/150 ms; compressor 3:1, 10/120 ms); `NotchBank` (up to 12 notches, Q 30, set when one bin stands 15 dB above its neighbours and grows or holds for 150 ms, released after 10 s); `score(processor, rooms, voices) -> Report`.
`Report` per room: `gain_off_db`, `gain_on_db` (first gain that rings, scanned upward in 2 dB steps and refined to 0.5 dB, up to 24 dB above the limit), `voice_lost_db`, `useful_db = gain_on - gain_off - voice_lost`; plus medians, the 10th percentile and `voice_lost_normal_db` at 6 dB below the limit.
CLI: `dfb-bench score --rooms <f> --voices <dir> --processor none|notch|net:<f> [--moving] --json <f>`, `dfb-bench process`, `dfb-bench cpu`.

- [ ] **Step 1:** Failing tests: `turning_down_by_6_db_scores_zero` (within 0.5 dB); `nothing_scores_zero`; `notch_removes_a_growing_tone`; `voice_lost_of_a_half_gain_is_6_db`.
- [ ] **Step 2:** Voice level lost: project the output on the dry voice in 24 bands, compare energies, never below 0.
- [ ] **Step 3:** Implement, tests pass, commit.

### Task 4: Voices

**Files:** Create `training/dfbtrain/voices.py`, `training/tests/test_voices.py`.

**Produces:** `python -m dfbtrain.voices fetch|prepare` writes `~/data/dfb/voices/{train,valid,test}/<corpus>_<speaker>.flac` (48 kHz mono, high-pass 60 Hz, long pauses cut to 0.5 s) and `manifest.json` with licence and source of each file. Test people: 8 from VCTK, 4 from VocalSet; valid: 4 and 2. Nobody appears in two parts.

- [ ] **Step 1:** Failing tests: `no_person_in_two_parts`, `every_file_has_a_cc_by_licence`, `pauses_are_cut`.
- [ ] **Step 2:** Implement, fetch, prepare. Record hours per part on the ticket. Commit the code only.
- [ ] **Step 3:** Score "none" and "notch" on 100 test rooms. Numbers on the ticket. This is the baseline.

### Task 5: The network on both sides

**Files:** Create `training/dfbtrain/{features,model,export}.py`, `crates/dfb-core/src/network.rs`; tests `training/tests/test_model.py`, `crates/dfb-core/tests/parity.rs`.

**Interfaces, produces:**
- 192 bands: 128 single bins up to 6 kHz, 64 widening bands up to 24 kHz. Gains are interpolated back to bins.
- Input: band power in dB minus one running level (50 ms up, 5 s down, starts at the first loud step), then fixed mean and deviation.
- `VoiceNet(bands=192, hidden=256)`: linear, two GRU layers, linear, sigmoid. `forward(power) -> gains`; `step(power, state) -> gains, state`.
- Weights file `DFNN1`: magic, `u32` JSON length, JSON (name, commit, data, config, tensors), `f32` data. `Network::load(&[u8]) -> Result<Network, LoadError>`, implements `FrameGain`.

- [ ] **Step 1:** Failing tests: `thirty_db_quieter_gives_the_same_gains` (within 0.02 after 0.5 s); `first_word_after_long_silence_passes`; `step_equals_forward`; `rust_equals_python` (gains within 1e-3 on a stored random network and 2 s of noise); `damaged_file_is_refused`.
- [ ] **Step 2:** Implement, tests pass, commit.

### Task 6: Training material and the first round

**Files:** Create `training/dfbtrain/{loop,mix,train}.py`, `training/tests/test_loop.py`.

**Produces:** `BatchLoop(rooms, delays, gains, chain).run(source, net=None) -> mic` on the GPU; `python -m dfbtrain.train --steps N [--init f] [--loops dir]`.

- [ ] **Step 1:** Failing tests: `gpu_loop_equals_rust_loop` (same room, source and gain, error below 1e-3 for a stable loop); `long_note_without_vibrato_is_in_the_material`; `target_is_the_dry_voice`.
- [ ] **Step 2:** Material: loop delay 4 to 25 ms plus the room, loop gain -8 to +8 dB around the limit, the gain rising in half of the examples, the chain on in half, voice level -55 to -20 dBFS, voices speech and singing 60:40, coloured noise, hum and steady tones 5 to 40 dB below the voice, the voice's own room 6 to 22 dB below it, silence in 5 %.
- [ ] **Step 3:** Loss: difference of magnitudes to the power 0.3; lost voice counts double. AdamW, one-cycle rate, best weights by validation.
- [ ] **Step 4:** Train the first round, score it, write the numbers down, commit.

### Task 7: Rounds inside the loop and the gate of stage 2

**Files:** Create `training/dfbtrain/rounds.py`; modify `crates/dfb-bench/src/score.rs`.

- [ ] **Step 1:** Failing test in the benchmark: `reports_time_to_stop_a_running_howl` (`stop_howl_s` in `Report`: the network is switched on 2 s into a howl).
- [ ] **Step 2:** `rounds.py`: run the current network inside new loops at 0 to +14 dB, store what the microphone hears, train on 60 % of it and 40 % first-round material. Repeat two to four times, keep the best by the benchmark on **validation** rooms and people.
- [ ] **Step 3:** Final score once on the test rooms and people. **Gate of stage 2:** median `useful_db` at least 6 and above the notch filter; `voice_lost` at most 1 dB at normal gain and 3 dB at 6 dB more; `stop_howl_s` at most 1; 99.9th percentile time per step on dev1 reported.
- [ ] **Step 4:** Commit the weights, put a table and three sound samples for the owner on the ticket.

### Task 8: Project frame

**Files:** Create `AGENTS.md`, `CLAUDE.md`, `.github/workflows/ci.yml`.

- [ ] **Step 1:** `AGENTS.md`: what the project is, how to build, test, train and score. `CLAUDE.md`: `@AGENTS.md` and the marker `<!-- airuleset:stack-exception Python/PyTorch for training — https://github.com/zbynekdrlik/dfb/issues/1#issuecomment-7957159993 -->`.
- [ ] **Step 2:** CI on our own runner: format, clippy, tests of both sides (CPU only), coverage, version check. Needs the runner from airuleset.
- [ ] **Step 3:** PR dev to main, all checks green, merge.
