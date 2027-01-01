# dfb

A neural network on a microphone channel that lets only the voice through, so the voice can be louder before the PA rings. Built for our own FOH; the repository is public since 22.12.2026.

- Design (approved by the owner): `docs/superpowers/specs/2026-12-22-voice-network-design.md`
- Plan of stages 1 and 2: `docs/superpowers/plans/2026-12-22-benchmark-and-first-network.md`
- Status, decisions and numbers: ticket #1

## Parts

| Path | What |
|---|---|
| `crates/dfb-core` | what will ship: windows, network, canceller, fault handling. No allocation while processing. `slow.rs` finds the way through the hall in a thread of its own |
| `crates/dfb-bench` | the loop microphone, processing, loudspeaker, room; the score every version is judged by |
| `crates/dfb-plugin` | the VST3 plug-in around `dfb-core`. Only `lib.rs` knows the framework (`nice-plug`, pinned) |
| `models/` | the weights that ship, `voice.dfnn`, with how they were made, what they reach and whom to credit |
| `training/` | rooms, voices, training (Python, PyTorch, `uv`) |

The Rust and the Python side compute the same thing. Three tests hold them together: `crates/dfb-core/tests/parity.rs`, `training/tests/test_loop.py`, `training/tests/test_model.py`. On a busy computer run the Python ones with `OMP_NUM_THREADS=1`; with a thread for every core they take many times longer. After a change of the network's input or shape, make the parity files again: `uv run python -m dfbtrain.export ../crates/dfb-core/tests/data`.

## Commands

```bash
cargo test --workspace                  # Rust
crates/dfb-plugin/check.sh              # the plug-in in a test host (pluginval)
cargo build --release -p dfb-plugin --target x86_64-pc-windows-gnu   # dfb_plugin.dll, for Live as dfb.vst3
cd training && uv run pytest            # Python; builds the benchmark too
uv run python -m dfbtrain.voices fetch  # then prepare, then clips
uv run python -m dfbtrain.fetch halls   # and singers; then dfbtrain.measured
uv run python -m dfbtrain.stage fetch   # guitar and drums; then clips, public pieces for `harm`
uv run python -m dfbtrain.rooms ~/data/dfb/rooms/test.dfir --count 100 --seed 900001
uv run python -m dfbtrain.own <folder> --clips <dry takes> --hall <measured bank> --channel <response>  # for `--own <folder>`
uv run python -m dfbtrain.watch <name>  # training with a watch over the card; weights land in
                                        # ~/data/dfb/runs/<name>, a file <name>.stop there ends it
cargo run --release -p dfb-bench -- score --rooms ~/data/dfb/rooms/valid.dfir \
  --voices ~/data/dfb/bench/valid --processor net:<weights>
# all that ships, for a network with two inputs or four: `live:<weights>`; `quick:<weights>` without the slow search
#   for the way through the hall, `bare:<weights>` without the cuts as well, as the training sees it. Both know
#   nothing of how the hall fades, for only that search learns it: judge a network with four inputs by `live`;
#   `live=3:<weights>` with everything moved up by 3 Hz; `ride=-3:<weights>` turns everything down where the hall answers
#   louder than -3 dB, as the setting `Quieter near the PA` does
# `clean` in place of `score` makes only the number that counts, in a quarter of the time. With `--known 2`
#   the hall was heard for 16 s before, which is how a microphone lives; without it, it was just switched on.
#   `--before <folder>` takes those 16 s from there: a singer in a hall known from speech
#   `--moving` walks while it is measured. `listen --known 2` writes the sound of a case
#   `--hand 3` holds the microphone in a hand that moves by 3 cm, as a preacher's does (1 to 3). Only there the high
#   tones whistle as they do in the hall. Each case says how loud and how high the loudest tone beside the words is
#   for a quarter of a second, and how many short tones (0.06 s and more, above 1.2 kHz) there are in 10 s of speech
#   `--walk 30` moves it with the body as well, there and back in 5 s: a preacher who walks around his place
# `clean ... --known 2 --band ~/data/dfb/bench/band --before-music --feed`: the PA plays music as well, 10 dB below
#   the voice (`--music`), alone before the first word and then under it, and the canceller hears what the PA plays.
#   `--stage 1.5` lets the same music also come straight from the stage, 1.5 m away
# `clean ... --known 2 --hand 3 --walk 30 --feed --band ~/data/dfb/bench/band --music 28 --before-music` in our hall with
#   `--voices ~/data/dfb/own/judge/sung`: three singers of ours, recorded while the PA was silent, so what is taken of the
#   voice is known exactly. 28 is how far below their voices their microphones hold the hall; with 10 every network looks bad
#   In our hall the module always hears what the PA plays: judge speech with `--feed` and no `--band` too. Compare two
#   networks only by the same build: 45f42e5 alone raised what `harm --feed` takes of the stage from 0.4 to 3.9 dB
uv run python -m dfbtrain.judge <weights>  # rough, on the card of dev2, only to compare steps of one training
# the opponents without a network: `none`, `notch`, and `shift=3`, a frequency shift alone
# another program as the processing: `pipe:<program> <arguments>`, 64 samples (f32, 48 kHz) in, 64 out, as long as they come.
#   `pipe=<samples>:` when its answer comes so much later, or its voice is taken for quieter than it is
# `harm` must pass before any gain counts
cargo run --release -p dfb-bench -- harm --processor net:<weights> ~/data/dfb/own
#   and the same with ~/data/dfb/bench/stage-valid
# and with a PA that plays the stage too: the module then takes 4 dB of what comes straight from the stage under the
#   voice and 6 in the pause. It must not become more; the limits above stay what is wanted. Read `the most` as well:
#   a middle of 0.5 dB stood there beside pieces that lost 12
cargo run --release -p dfb-bench -- harm --processor live:<weights> ~/data/dfb/bench/band \
  --rooms ~/data/dfb/rooms/front-valid.dfir --voices ~/data/dfb/bench/valid-speakers   # and `--feed`, with limits of its own
```

## Rules

- **This repository and its tickets are public.** Keep out of both: our recordings and what is said in them, names of our people, and paths and names of machines in the venue.
- **A network that learned from our recordings may be published, the recordings themselves may not** (owner, 31.12.2026). So there is one network, the one for our hall, and it ships. No training of a second one from public recordings only.
- Voices never go into git and never leave our machines, dev2 is one of them. Data lives in `~/data/dfb`, at most 30 GB.
- Training data: only licences that allow any use. No EARS, GTSinger, OpenSinger or Vocal92, and no URSing (artificial reverb). No code from No-Feed, it has no licence.
- Tune on the **valid** rooms and voices. The **test** ones are for the final number of a stage.
- The network is no gate: stage sound and pauses stay as they are (owner, 22.12.2026). Limits of `harm`: voice 0.5 dB, pauses 1 dB. `~/data/dfb/own` holds recordings of our own microphones. They may be on this computer, on dev2 and on the FOH PC, the singers' as well as the preacher's (owner, 27.12.2026), and nowhere else.
- **`clean` is the number that counts** (owner, 25.12.2026): how much louder the voice is in the hall with no more whistling beside the words than today's channel has at its working gain. A tone that swells with every word is as unacceptable as a howl. A processing that only turns down scores zero. Below it stands how far one can go until 4 dB swell beside the words, where the owner still found a hall fine.
- **The voice itself must not change** (owner, 31.12.2026), and `clean` does not see it: it compares at the same loudness. Read `parts of the voice more than 3 dB quieter for a moment` beside it, in our hall. The gains given in the loop go over the voice alone there, so no return is mixed up with it. At +0 the network of that day took a part away in 13 % of the pieces and at +6 in half of them, where the best gain does it in 2 to 3 and in 8 to 15 %. A `push` of 1 instead of 2 leaves 8 and 40 %, for 1 to 2 dB of `clean`. Do not limit the gain by the return that is expected: that cost 2 to 5 dB and let it whistle in front of a loudspeaker.
- `hangs` is what stays behind the words at 200 to 800 Hz, the "bathroom" the owner heard on 25.12.2026. It has no limit yet.
- Speech and singing are reported apart, and speech also in the halls `front-*`: there the microphone stands in front of the loudspeaker, as in our hall.
- **A training is judged at its end.** The rate falls to zero only with the last step; halfway its weights are worse, and that once looked as if longer were worse. The mean of several steps is better than each of them.
- `useful` says when the loop runs away, no more. At that level it whistles long since, so it is never given as the gain.
- `left in the pauses` is what still rings on while nobody speaks, against the voice. A gain counts only as far as the pauses stay quiet; `useful` alone hides a quiet ringing.
- The canceller gives up what it knows of the way the quicker the higher the tone, from 2 kHz on (`TURNS`): a hand turns the phase of a short wave. More of it, or some lower down, follows the hand better, but then a howl that had begun lasts for seconds. The same numbers stand in `dfb-core`, in the benchmark's own canceller and in `training/dfbtrain/canceller.py`.
- The slow search (`slow.rs`) knows the hall better than the canceller as long as nobody moves, so the gain is largest on a stand and smaller the livelier the hand. Somebody who walks has none of it: above 1 kHz no wave can be foretold then, by nobody. The training's canceller has none of it either. It searches up to 11 kHz (1.1.2027: up to 21 cost twice as much and brought nothing, on a stand and walking) and takes about a sixth of a core for each microphone, beside the sound; a computer that is too slow for it loses only its gain, and the log says how many searches came too late.
- **Judge by `--hand 3 --walk 30` first** (28.12.2026). By a hand that stands the network of the trial had +9 dB, and in the hall the owner heard no improvement at +6. With the walk it has +3.9 dB and whistles at +6 as much as today's channel does. What helps there is only what knows the loudness of the return and not its wave.
- **In front of the loudspeakers read the row +10, not +6** (28.12.2026). The benchmark leaves every place 6 dB before it rings; in the hall the gain is one, and in front of a loudspeaker it rang without the module at +2, 5 dB sooner than at the usual place. +6 there is about +10 here. The short whistles of a recorded trial must be taken as well, before there is another one: read `short tones` too, the swell is a mean and does not show them.
- **Two processings are compared at the same loudness of the voice in the hall** (29.12.2026), not at the same gain: who turns the voice down whistles less. `clean` prints it (`voice in the hall against today`). A processing must not be mute in its first 8 s: from that pass the benchmark sets the compressor of the channel, and a trial version that began with silence once looked 8 dB better than it was.
- **The equaliser of the channel belongs to the loop** (29.12.2026). Sweeps begin behind it, so a measured hall does not hold it, and neither the benchmark nor the training has one of its own. In our channel it makes 9 dB between 3 and 10 kHz: with it the simulated hall whistles at 5 kHz as the real one did, without it at 2.5. Our hall is judged with it, `~/data/dfb/own/eq/c/hall.dfir`, and one gain for all places by `scale.txt` beside it. `eq.py` there makes the equaliser from a recording of the module's output and of what the PA plays, `asheard.py` the hall, as loud at each tone as the module learned it in the trial: 2 to 5 dB louder above 1.5 kHz than the sweeps. Again after the channel was changed.
- `fading` knows how loud the return must be, not how it swings: the power sent to the PA lately, times how the hall fades. A hand does not harm that, while the canceller expects 6 to 10 dB too little of the high tones there. It is the fourth input of a network trained with `--fit`; in the training the hall's table comes from the exact room, with mistakes as the learning makes them (`fading.learned`).
- The slow search learns that table beside the sound (`fading::Listener`), within about 2 dB after 5 s. Two things it cannot hear by itself, and both once cost the voice 1 to 2 dB: the straight sound of a loudspeaker is hardly ever alone, so the way that was found says when it comes; and a voice that stays as loud as it is looks like its own return, so only moments count in which it just became quieter. A network without the fourth input gets the table as a rule: no band goes out louder than what is left without that return (`leave_out_the_return`). A network with it has learned what to do.
- The table counts only once something says that there is a hall at all, for a held note foretells itself too: the network, by taking what the slow way expects, or a song of the PA that the microphone hears by that way (`Songs` in `slow.rs`). Without the second one songs alone taught nothing, and the first words after them whistled as without the module: `clean ... --before-music --feed`.
- `push` in the head of a weights file (`export.pack(net, about, push=2.0)`) turns a band down harder where the level that must come back is a part of what is heard, and nowhere else. Only for networks with four inputs; the benchmark takes it from the file, a training that starts from such a file leaves it out. Everywhere at once it takes a guitar away without any PA (`harm`).
- `Quieter near the PA` (`ride.rs`, off by default) turns the whole microphone down in front of a loudspeaker, by what the hall answers louder than -3 dB there, and back up slowly. It reads that from what the network takes away against what was sent, within a second; the table of `fading` comes 8 to 24 s too late for somebody who walks. It is no gain at the same loudness, only the hand on the fader: in front of a loudspeaker the voice becomes 3 to 6 dB quieter at +6 and whistles no more than the hall bears, elsewhere it stays within 1 dB. The log says `turned down up to 3.2 dB`. With the feed of the PA it learns from the voice how loud the desk makes it, and until it knows that (a second of speech at least) it does nothing. The feed may come up to 32 ms later than what goes out.
- The table is told to the network louder while somebody walks up to a loudspeaker (`nearer.rs`, always on, 31.12.2026): by what the network takes away against what is due by the table, over 0.4 s, up to 8 dB, and only when all regions above 1.5 kHz say so. Each region by itself cost the voice 0.5 to 1.2 dB everywhere, for a part of the voice is always taken with the return and lifts itself. It counts from +6 on; below that the hall is often not believed yet while no song was heard. Judge it by a walk, `clean --moving` in a hall whose last place is in front of a loudspeaker; on a stand it does nothing. The log says `hall up to 4.3 dB louder than learned`.
- `PA heard after` matters for the table as well: with 0 a part of the voice itself is taken for a loudspeaker.
- With no return at all such a search foretells a held note from its own beginning and would take a part of it away. `harm` on our own recordings showed it, a test with words did not. What the search expects therefore counts only where the network takes a good part of it for a return as well (`AGREES`).
- The shift of the output is in the core and in the benchmark only, the plug-in has no setting for it. While something is shifted, songs of the PA say nothing about the hall.
- **No training on dev1**, not even a short one (owner, 23.12.2026). Twice within a day its graphics card fell off the bus during our training and the whole machine had to be restarted, with everybody's work on it. Tests and the benchmark on the processor may run there.
- The card of dev2 is ours by default, day and night (owner, 27.12.2026). Another project of the owner takes it every day at 22:11, for two or three hours: every training ends by 22:05 (`--minutes`). The start script on dev2 looks whether it is free again; use it for every start, also of a short test, and never touch the other project's service from here. About 1 GB of the card stays free for others.
- What the network must leave alone belongs into the target of the training: stage sound, room, held notes. Only the expected return tells feedback from a held note.
- **The quality of the network comes first** (owner, 23.12.2026). The training is not made smaller or changed to fit a computer; the computer is freed for it, by agreement with the projects that use it.
- **Nor is the network kept small for the processor** (owner, 24.12.2026): the best quality at the least delay decides. If a larger network is clearly better, the hardware for it is asked for, a graphics card included. The limits of time per step in the design are for the computer as it is now.
- Work in Ableton on the FOH PC, master Live as well, is ordinary work: arrange it with fohmixer, who makes the changes in a Live set, and do it. No waiting for a night or an empty hall, no limits of our own making (owner, 28.12.2026).
- **A step has 1.33 ms, and the host needs half of it.** The Live that feeds the PA works in blocks of 128 samples at 96 kHz, one step in each `process()`. On 28.12.2026 steps of up to 1.28 ms made it too late 22 times in 40 s, each a click in the PA. `over the limit` in the log counts from 0.67 ms on. Two thirds of a step were the multiplication of the weights, so that is where time is won (`Matrix`). Gains that are a step old, from a thread beside it, cost the voice up to 1.7 dB: do not. No load test with several modules beside a Live that runs: on 1.1.2027 it dropped out both times, by us and by another project. In the Live itself (1.1.2027, a voice in each): a step takes 0.25 ms with one awake and 0.30 with four, and Live as a whole comes to 80 % with one or two, 84 with three, 106 with four: three just fit.
- The plug-in writes block sizes, time per step and faults every 10 s to `%LOCALAPPDATA%\dfb` (`DFB_LOG_DIR` elsewhere); a dropout is judged from there. The same line says what is expected to come back from the hall and what goes out, against the microphone, and which howls were cut, and how the slow search does (`78 searches up to 45 ms, 0 too late, followed 60 %, hall believed 90 %`; `followed` is near 0 while somebody walks, the last number only when nothing comes back). A line `RINGS AGAIN AND AGAIN` follows when a howl was cut in 3 of the last 30 looks and much came back from the hall. Beside songs that may be a held note too, so the line says how loud the PA was. A `voice.dfnn` in that folder goes before the weights built in, after the plug-in is loaded again; the first line of the log names the network. It does not report its delay to the host on purpose.
- **Every service begins with an open microphone and a muted PA** (31.12.2026). That once broke the slow search, and the module did nothing for a whole trial while the key stood on "on". The benchmark always begins with a PA that plays, so it shows no such thing: before a trial play a recording through the module from before the PA was opened. `THE HALL IS NOT KNOWN` in the log says that it does nothing. Until the PA is heard for the first time it learns from its own output; all of that is forgotten when the PA is heard. Only what is 10 dB louder than the quietest moment of the last seconds counts for a hall: a room's noise foretells itself, and once took itself away by 2 to 15 dB there.
- What the module does just now stands in `now.json`, written anew every second in `C:\ProgramData\dfb` (`DFB_LOG_DIR` elsewhere) for the mixer's key, and in `now-2.json` when the setting `Microphone` says that it is the second one (the owner wants the module on Hand 1 to 4, 31.12.2026): switched `off`, `waits` for the PA, `looks` for the hall, `knows` it, and how many dB it takes. A file older than 3 s means that it does not run. Every instance needs a number of its own, or two write over each other; the lines of the log begin with it too.
- A module that stands in a saved Live set does not show the settings that a newer version adds: it has to be put in anew (1.1.2027).
- Whether the PA played during a recording is read from the sound of its feed, not from its mute (1.1.2027): a rehearsal with the PA pulled down was once taken for one with the PA on, and so the best recordings of our singers nearly stayed unused.
- The second input of the plug-in, `PA`, takes all that the loudspeakers play, music included. Without it music teaches the canceller a wrong hall, and after songs it is worse than just switched on. Once it was louder than -80 dBFS for 0.1 s it stays the reference for good: a silent PA sends nothing back, and between services it is muted. `PA heard after` says how soon the microphone can hear a loudspeaker at all; what comes sooner is the stage and stays. The log says after how long the PA is really heard (`PA heard after 13.2 ms`), as far as it is known; read it after songs, and keep the setting a few ms below it. `PA silent` stands there when it was heard since the plug-in was loaded and plays nothing now; a line without `PA` means that nothing has ever come in there. The feed should be about as loud as what the microphone hears of the PA: from 35 dB louder on the hall is no longer learned. Amplifiers first, then the plug-in: while it hears a feed and an open microphone without any PA, it learns that nothing comes back, and forgets that slowly.
- **A microphone without anybody costs nothing** (owner, 31.12.2026: a module of its own on every singer's microphone and every handheld). After 2 s below -80 dBFS the core sleeps (`may_sleep`): it only remembers what the PA plays, 0.3 % of a core, and the first louder step is a whole one again. It must stay so: whatever is added to a step has to be left out of `sleep`, or remembered there. A channel that is muted behind the module is told by the setting `Muted`, which wins over everything else, `Bypass` too: a microphone that stays silent for no reason has `"muted": true` in its state file and `muted` in the log. A module that is switched off, by `Amount` 0 or `Bypass`, rests in the same way whoever speaks (1.1.2027: four in the set of the hall cost as much off as on); it keeps what it knew of the hall and learns nothing meanwhile. The log says `asleep 87 %`, and `off`. One step in 256 is a whole one in sleep as well, and every instance has its own turn for it, or a dozen of them would fill one block of the host.
- **All instances in one program read the same weights** (1.1.2027): a copy of a `Network` shares them, and `weights.rs` gives every further instance a copy. With weights of their own four awake microphones pushed each other's out of the processor's memory: 0.55 ms for a step instead of 0.26 (dev1, a thread for each). So never load a second network for the same file.
- `vendor/nice-plug` is the published crate with a few lines of ours; `vendor/README.md` says which and when it can go.
- The version is in `Cargo.toml` (`workspace.package`) and `training/pyproject.toml`; both are the same.
