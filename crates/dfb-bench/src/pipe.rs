//! Another program as the processing, to measure an opponent in the same loop: it gets each step as [`crate::HOP`]
//! little-endian `f32` on its standard input and answers with as many. Every pass starts it anew.

use crate::closed_loop::Processor;
use std::{
    io::{Read, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

pub struct Pipe {
    /// The program and what it is started with.
    command: Vec<String>,
    running: Option<(Child, ChildStdin, ChildStdout)>,
}

impl Pipe {
    /// `None` when there is no program to start.
    pub fn new(command: Vec<String>) -> Option<Self> {
        (!command.is_empty()).then_some(Self {
            command,
            running: None,
        })
    }

    /// The end of its input ends the program. Some opponents run only once on a computer, so it is waited for.
    fn stop(&mut self) {
        if let Some((mut child, input, _)) = self.running.take() {
            drop(input);
            child.wait().expect("the program was started here");
        }
    }

    fn start(&self) -> (Child, ChildStdin, ChildStdout) {
        let mut child = Command::new(&self.command[0])
            .args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("cannot start `{}`: {e}", self.command.join(" ")));
        let input = child.stdin.take().expect("asked for above");
        let output = child.stdout.take().expect("asked for above");
        (child, input, output)
    }
}

impl Processor for Pipe {
    fn process(&mut self, block: &mut [f32]) {
        let mut bytes: Vec<u8> = block.iter().flat_map(|s| s.to_le_bytes()).collect();
        if self.running.is_none() {
            self.running = Some(self.start());
        }
        let (_, input, output) = self.running.as_mut().expect("started above");
        (input.write_all(&bytes).and_then(|()| input.flush()))
            .and_then(|()| output.read_exact(&mut bytes))
            .unwrap_or_else(|e| panic!("`{}` gave no answer: {e}", self.command.join(" ")));
        for (s, b) in block.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *s = f32::from_le_bytes(*b);
        }
    }

    fn reset(&mut self) {
        self.stop();
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::HOP;

    fn pipe(line: &str) -> Pipe {
        Pipe::new(line.split(' ').map(str::to_owned).collect()).expect("a program")
    }

    #[test]
    fn what_the_program_answers_is_the_output() {
        let sound: Vec<f32> = (0..HOP * 50).map(|n| (n as f32 * 0.1).sin()).collect();
        let mut p = pipe("cat");
        let mut out = sound.clone();
        out.chunks_mut(HOP).for_each(|b| p.process(b));
        assert_eq!(out, sound);
    }

    /// This one ends after three steps; a new pass starts it again.
    #[test]
    fn every_pass_starts_the_program_anew() {
        let mut p = pipe("dd bs=256 count=3 iflag=fullblock status=none");
        for _ in 0..2 {
            for _ in 0..3 {
                let mut block = [0.5; HOP];
                p.process(&mut block);
                assert_eq!(block, [0.5; HOP]);
            }
            p.reset();
        }
    }

    #[test]
    #[should_panic(expected = "gave no answer")]
    fn a_program_that_ends_is_no_silent_channel() {
        pipe("true").process(&mut [0.5; HOP]);
    }

    #[test]
    fn nothing_is_no_program() {
        assert!(Pipe::new(Vec::new()).is_none());
    }
}
