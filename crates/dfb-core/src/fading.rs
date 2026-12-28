//! How loud the return must be, by how the hall fades. `training/dfbtrain/fading.py` is the same thing for training.
//!
//! What was sent to the PA comes back later and quieter, and how much quieter for each delay and frequency is a table
//! of the hall. It says nothing about the phase. So a hand that moves does not harm it, while the canceller loses the
//! way of high tones there and expects too little: 6 to 10 dB in our hall, this within 3 dB.

/// The power that was sent is remembered as the mean of so many steps, 5.3 ms.
const BLOCK: usize = 4;
/// Groups of delays: how many, and of how many blocks each. Together 683 ms.
const GROUPS: [(usize, usize); 5] = [(8, 1), (4, 2), (4, 4), (4, 8), (4, 16)];
const BLOCKS: usize = 128;
/// Groups of the table, and its places on the frequency axis: every eighth frequency of a spectrum, 375 Hz apart.
pub const DELAYS: usize = 24;
const EVERY: usize = 8;
pub const PLACES: usize = 65;
/// What is expected where nothing is known, dB.
const NOTHING_DB: f32 = -200.0;

/// How many blocks each group of delays has, the soonest first.
fn groups() -> impl Iterator<Item = usize> {
    GROUPS
        .iter()
        .flat_map(|(count, blocks)| std::iter::repeat_n(*blocks, *count))
}

pub(crate) struct Fading {
    bands: usize,
    /// The place of each band in the table, and the share of the next place.
    at: Vec<(usize, f32)>,
    /// The table at each band, one group after the other.
    way: Vec<f32>,
    /// The mean power of each block, a ring, and the block that is not whole yet.
    past: Vec<f32>,
    newest: usize,
    sum: Vec<f32>,
    steps: usize,
    level: Vec<f32>,
}

impl Fading {
    /// `edges` are those of the bands, as the network has them.
    pub(crate) fn new(edges: &[usize]) -> Self {
        let bands = edges.len() - 1;
        Self {
            bands,
            at: edges
                .windows(2)
                .map(|w| {
                    let middle = (w[0] + w[1] - 1) as f32 / 2.0 / EVERY as f32;
                    let place = (middle as usize).min(PLACES - 2);
                    (place, middle - place as f32)
                })
                .collect(),
            way: vec![0.0; DELAYS * bands],
            past: vec![0.0; BLOCKS * bands],
            newest: 0,
            sum: vec![0.0; bands],
            steps: 0,
            level: vec![NOTHING_DB; bands],
        }
    }

    /// `table` has one row of `PLACES` for each group of delays.
    pub(crate) fn learn(&mut self, table: &[f32]) {
        assert_eq!(table.len(), DELAYS * PLACES);
        let rows = self.way.chunks_exact_mut(self.bands);
        for (way, row) in rows.zip(table.as_chunks::<PLACES>().0) {
            for (w, (place, share)) in way.iter_mut().zip(&self.at) {
                *w = row[*place] + share * (row[place + 1] - row[*place]);
            }
        }
    }

    /// Takes the power of each band in the newest step that was sent, and gives the level that must come back in this
    /// step, dB.
    pub(crate) fn hear(&mut self, sent: impl Iterator<Item = f32>) -> &[f32] {
        if self.steps == BLOCK {
            self.steps = 0;
            self.newest = (self.newest + BLOCKS - 1) % BLOCKS;
            let row = self.newest * self.bands..(self.newest + 1) * self.bands;
            for (p, s) in self.past[row].iter_mut().zip(&mut self.sum) {
                *p = std::mem::take(s) / BLOCK as f32;
            }
            self.expect();
        }
        for (s, p) in self.sum.iter_mut().zip(sent) {
            *s += p;
        }
        self.steps += 1;
        &self.level
    }

    fn expect(&mut self) {
        let (mut block, bands) = (self.newest, self.bands);
        self.level.fill(0.0);
        for (way, blocks) in self.way.chunks_exact(bands).zip(groups()) {
            let share = 1.0 / blocks as f32;
            for _ in 0..blocks {
                let past = &self.past[block * bands..(block + 1) * bands];
                for ((l, w), p) in self.level.iter_mut().zip(way).zip(past) {
                    *l += share * w * p;
                }
                block = (block + 1) % BLOCKS;
            }
        }
        for l in &mut self.level {
            *l = 10.0 * (*l + 1e-20).log10();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groups_are_as_long_as_the_memory() {
        assert_eq!(groups().count(), DELAYS);
        assert_eq!(groups().sum::<usize>(), BLOCKS);
    }
}
