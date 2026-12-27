# dfb

A neural network on a microphone channel that lets the voice through and takes away what the PA sends back, so the voice can be louder in the hall before it starts to ring. It runs live, as a VST3 plug-in between the microphone and the loudspeakers, and adds one step of 1.33 ms. With what the loudspeakers play on its second input it learns the hall from the music too, not only from the voice.

It is no gate: the pauses, the stage and the hall around the voice stay as they are.

**State:** in development for our own hall, not used live yet. Measured in a computed loop with halls that were measured by others: speech may be 5 to 9 dB louder than today before it whistles beside the words, singing about 2 dB at best. In a real hall nobody has heard it yet. The numbers, with how they were measured, are in [models/README.md](models/README.md); decisions and progress in [ticket #1](https://github.com/zbynekdrlik/dfb/issues/1).

| Path | What |
|---|---|
| `crates/dfb-core` | the signal path: network, canceller of the expected return, cuts for howls |
| `crates/dfb-plugin` | the VST3 plug-in |
| `crates/dfb-bench` | a loop of microphone, processing, loudspeaker and hall, and the score every version is judged by |
| `training` | the training material and the training, in Python with PyTorch |
| `models` | the trained weights, what they reach and whom to credit |

How to build, test and train: [AGENTS.md](AGENTS.md).

The weights were trained on public recordings under CC BY 4.0 only; the list is in [models/README.md](models/README.md).
