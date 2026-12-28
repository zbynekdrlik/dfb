# Foreign code that we carry ourselves

## nice-plug

The framework of `crates/dfb-plugin`, version 0.4.2 as published on crates.io (checksum
`3f47be74bed3e8aa17bb055d4ff89af1fb016aa0d2756cd9b6c029a3743676a5`). The published crate has no licence file:
`LICENSE` (ISC) is the one of its source, https://codeberg.org/RustAudio/nice-plug, commit `91ba75d`.

It is no member of the workspace, so our lints, formatting and tests leave it alone.

What differs, tried by `crates/dfb-plugin/tests/buses.rs`:

| File in `src/wrapper` | Published | Here |
|---|---|---|
| `vst3/wrapper.rs`, `process` | reads the second bus also when the host hands over only one, whatever stands in the memory there | reads the buses that were handed over (inputs, and outputs alike) |
| `util/buffer_management.rs` | reads from null pointers when a bus is inactive, which VST3 allows, and takes the host down | zeros for such a channel of an auxiliary input |
| `vst3/wrapper.rs`, `setupProcessing` | tells the plug-in the mode of the setup before (real time or a file), so the first one is always real time | tells the mode of this setup |
| `vst3/wrapper.rs`, `setBusArrangements` | compares the channels of the second bus with those of the first, so a mono microphone with a stereo PA is refused | compares each bus with itself (inputs, and outputs alike) |

The outputs have the first two faults as well. The plug-in has no second output, so no test of ours reaches them.

The copy can go away, with the `[patch.crates-io]` in `Cargo.toml`, as soon as a published version passes
`buses.rs` without it. Until then: `git log -p vendor/nice-plug` shows our lines after the untouched copy.
