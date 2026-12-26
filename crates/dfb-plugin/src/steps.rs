//! From the blocks a host hands over to the whole steps the network works in.

/// Hands whole steps to the work. A host may hand over blocks of any size, another with every call. As long as
/// they are whole steps, nothing is kept back. From the first other one on a step is collected before it is
/// worked on, and that stays so until the next reset: going back and forth would be a jump in the sound each time.
pub struct Steps {
    /// The step that is being filled, in the places where the one before has gone out.
    queue: Vec<f32>,
    /// What came in beside that step.
    beside: Vec<f32>,
    at: usize,
    whole: bool,
    /// The last half step that went out.
    last: Vec<f32>,
}

impl Steps {
    pub fn new(step: usize) -> Self {
        Self {
            queue: vec![0.0; step],
            beside: vec![0.0; step],
            at: 0,
            whole: true,
            last: vec![0.0; step / 2],
        }
    }

    pub fn step(&self) -> usize {
        self.queue.len()
    }

    /// Samples of delay this adds to the one of the work itself.
    pub fn delay(&self) -> usize {
        if self.whole { 0 } else { self.queue.len() }
    }

    /// To be called with the size of every block before it is run. When everything goes out one step later from
    /// this block on, it gives the step that goes out in between.
    pub fn next(&mut self, samples: usize) -> Option<&[f32]> {
        if !self.whole || samples.is_multiple_of(self.queue.len()) {
            return None;
        }
        self.whole = false;
        // One step has to come from somewhere. Back and forth over what went out last has no edge on either side.
        let (back, forth) = self.queue.split_at_mut(self.last.len());
        for (b, l) in back.iter_mut().zip(self.last.iter().rev()) {
            *b = *l;
        }
        forth.copy_from_slice(&self.last);
        Some(&self.queue)
    }

    /// Works on a block in place. The work also gets what came in at the same time by the other input, `beside`,
    /// which is as long as the block.
    pub fn run(
        &mut self,
        mut sound: &mut [f32],
        mut beside: &[f32],
        mut work: impl FnMut(&mut [f32], &[f32]),
    ) {
        assert_eq!(sound.len(), beside.len(), "both inputs are of one block");
        let step = self.queue.len();
        self.next(sound.len());
        if self.whole {
            for (block, beside) in sound.chunks_exact_mut(step).zip(beside.chunks_exact(step)) {
                work(block, beside);
                self.last.copy_from_slice(&block[step / 2..]);
            }
            return;
        }
        while !sound.is_empty() {
            let n = sound.len().min(step - self.at);
            let (now, later) = sound.split_at_mut(n);
            now.swap_with_slice(&mut self.queue[self.at..self.at + n]);
            self.beside[self.at..self.at + n].copy_from_slice(&beside[..n]);
            self.at += n;
            if self.at == step {
                work(&mut self.queue, &self.beside);
                self.at = 0;
            }
            (sound, beside) = (later, &beside[n..]);
        }
    }

    pub fn reset(&mut self) {
        self.queue.fill(0.0);
        self.last.fill(0.0);
        self.at = 0;
        self.whole = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP: usize = 128;

    /// A work that can be followed: every step comes out one step later, twice as loud. What came in beside it is
    /// of the same moment.
    fn work() -> impl FnMut(&mut [f32], &[f32]) {
        let mut last = vec![0.0; STEP];
        move |b: &mut [f32], beside: &[f32]| {
            assert_eq!(b.len(), STEP);
            assert!(
                b.iter().zip(beside).all(|(b, o)| *o == -b),
                "another moment"
            );
            for (b, l) in b.iter_mut().zip(&mut last) {
                (*b, *l) = (2.0 * *l, *b);
            }
        }
    }

    /// 1, 2, 3 ... in blocks of these sizes, over and over.
    fn through(steps: &mut Steps, sizes: &[usize], len: usize) -> Vec<f32> {
        let mut work = work();
        let mut sound: Vec<f32> = (1..=len).map(|n| n as f32).collect();
        let mut rest = &mut sound[..];
        for size in sizes.iter().cycle() {
            if rest.is_empty() {
                break;
            }
            let (now, later) = rest.split_at_mut((*size).min(rest.len()));
            run(steps, now, &mut work);
            rest = later;
        }
        sound
    }

    fn run(steps: &mut Steps, block: &mut [f32], work: impl FnMut(&mut [f32], &[f32])) {
        let beside: Vec<f32> = block.iter().map(|b| -b).collect();
        steps.run(block, &beside, work);
    }

    fn late_by(delay: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|n| 2.0 * (n + 1).saturating_sub(delay) as f32)
            .collect()
    }

    #[test]
    fn whole_steps_add_no_delay() {
        for sizes in [&[STEP][..], &[2 * STEP], &[4 * STEP, STEP]] {
            let mut steps = Steps::new(STEP);
            let out = through(&mut steps, sizes, 40 * STEP);
            assert_eq!(steps.delay(), 0);
            assert_eq!(out, late_by(STEP, out.len()), "{sizes:?}");
        }
    }

    #[test]
    fn blocks_of_any_size_come_out_one_step_later_and_nothing_is_lost() {
        for sizes in [&[64][..], &[1], &[100], &[37, 300, 5, 129], &[480]] {
            let mut steps = Steps::new(STEP);
            let out = through(&mut steps, sizes, 40 * STEP);
            assert_eq!(steps.delay(), STEP);
            assert_eq!(out, late_by(2 * STEP, out.len()), "{sizes:?}");
        }
    }

    /// Going back and forth would be a jump in the sound every time.
    #[test]
    fn the_delay_changes_once_at_most() {
        let mut steps = Steps::new(STEP);
        let mut work = work();
        let mut sound: Vec<f32> = (1..=64 * STEP).map(|n| n as f32).collect();
        let (whole, rest) = sound.split_at_mut(8 * STEP);
        run(&mut steps, whole, &mut work);
        assert_eq!(steps.delay(), 0);
        // One block is cut in two, as at the end of a loop in the arrangement; then all is as before.
        let (short, rest) = rest.split_at_mut(48);
        run(&mut steps, short, &mut work);
        let (other, rest) = rest.split_at_mut(80);
        run(&mut steps, other, &mut work);
        for block in rest.chunks_mut(STEP) {
            run(&mut steps, block, &mut work);
            assert_eq!(steps.delay(), STEP);
        }
        let from = 8 * STEP + 128;
        assert_eq!(sound[from..], late_by(2 * STEP, sound.len())[from..]);
        // A sound that rises by 2 with every sample never jumps by more, so nothing clicks.
        let jump = |w: &[f32]| (w[1] - w[0]).abs();
        assert!(sound.windows(2).all(|w| jump(w) <= 2.0));
    }

    /// Live calls a plug-in without sound when only a parameter has changed.
    #[test]
    fn a_call_without_sound_changes_nothing() {
        let mut steps = Steps::new(STEP);
        let out = through(&mut steps, &[STEP, 0], 10 * STEP);
        assert_eq!(steps.delay(), 0);
        assert_eq!(out, late_by(STEP, out.len()));
    }

    #[test]
    fn after_a_reset_it_is_as_new() {
        let mut steps = Steps::new(STEP);
        through(&mut steps, &[100], 10 * STEP);
        steps.reset();
        assert_eq!(steps.delay(), 0);
        let out = through(&mut steps, &[STEP], 10 * STEP);
        assert_eq!(out, late_by(STEP, out.len()));
        // Nothing of the sound before is left in the step that is collected.
        through(&mut steps, &[100], 10 * STEP + 30);
        steps.reset();
        let out = through(&mut steps, &[100], 10 * STEP);
        assert_eq!(out, late_by(2 * STEP, out.len()));
    }
}
