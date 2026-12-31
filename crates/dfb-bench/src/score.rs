//! The one number: how many dB louder the voice comes out of the loudspeaker,
//! just before the loop rings, with the processing than without it.
//!
//! That is how far the loop is from running away, not how loud the hall may have
//! it: long before, a tone swells with every word. `clean_db` stops there.
//!
//! It is read at the loudspeaker because the compressor behind the processing
//! gives back part of what the processing took.

use crate::{
    HOP,
    chain::Chain,
    closed_loop::{ClosedLoop, Nothing, Processor, Run},
    dents::dented,
    from_db,
    hand::Moves,
    hang::hangs_db,
    left::voice_level_db,
    played::Played,
    quality::quality_db,
    rms,
    room::{Room, first_sound},
    short::{ShortTones, short_tones},
    swell::{Meant, StandsOut, Whistle, stands_out},
};
use rayon::prelude::*;
use serde::Serialize;

/// Highest gain tried above the calculated limit, dB.
const CEILING_DB: f32 = 24.0;
/// What the engineer leaves free below the point where it rings, dB.
pub(crate) const MARGIN_DB: f32 = 6.0;

/// One microphone on one stage.
pub struct Case<'a> {
    pub room: &'a Room,
    pub voice: &'a [f32],
    /// Everything outside processing and room, samples.
    pub delay: usize,
    /// Level of the voice at the microphone, dBFS.
    pub level_db: f32,
    pub moving: bool,
    /// How the hand and the body move the microphone all the time.
    pub moves: Moves,
    /// What else the loudspeaker plays, at its level; empty for nothing.
    pub band: Vec<f32>,
}

/// How much sooner than its first sound the PA is expected, samples: 10 ms, 3.4 m. Somebody sets that by hand.
const SOONER: usize = 480;

impl Case<'_> {
    /// Its loop, with everything but what is played.
    pub(crate) fn closed_loop(&self, gain_db: f32) -> ClosedLoop<'_> {
        ClosedLoop::new(self.room, self.delay, gain_db, self.moving)
            .in_hand(self.moves, self.delay as u64)
    }

    /// How soon a canceller has to expect the PA, at any place that the microphone comes to.
    pub fn pa_heard_after(&self) -> usize {
        let places = if self.moving {
            &self.room.places[..]
        } else {
            &self.room.places[..1]
        };
        let first = places.iter().map(|p| first_sound(p)).min().unwrap_or(0);
        (self.delay + first).saturating_sub(SOONER)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Score {
    pub limit_db: f32,
    /// Lowest gain that rings with today's channel alone.
    pub gain_off_db: f32,
    /// Lowest gain that rings with the processing in front of it.
    pub gain_on_db: f32,
    /// How much louder the voice is in the hall just below those two gains.
    pub useful_db: f32,
    /// How much louder the voice is in the hall with no more whistling beside
    /// the words than today's channel has at its working gain. This is the gain
    /// that counts: `useful_db` only says when the loop runs away.
    pub clean_db: f32,
    /// What swells beside the voice at today's working gain, today, and with the
    /// processing at each of [`LOUDER_DB`], see [`StandsOut::swell_db`].
    pub swell_today_db: f32,
    pub swell_db: Vec<f32>,
    /// Voice level the processing takes away just below `gain_on`.
    pub voice_lost_db: f32,
    /// Voice level lost at today's working gain, and 6 dB above it.
    pub voice_lost_normal_db: f32,
    pub voice_lost_louder_db: f32,
    /// Seconds until a howl that already runs is gone, when the processing is
    /// switched on 4 dB above today's ringing point. `None`: it stays.
    pub stop_howl_s: Option<f32>,
    /// Somebody steps in front of a loudspeaker: within 0.2 s the microphone
    /// comes to a place that returns [`JUMP_DB`] more, at today's working gain.
    /// Seconds until the last howl from there on. The processing has been
    /// listening all the time.
    pub stop_jump_s: Option<f32>,
    /// Quality of the sound at today's working gain, today.
    pub quality_today_db: f32,
    /// Quality with the processing at today's working gain and above, one
    /// value for each of [`LOUDER_DB`].
    pub quality_db: Vec<f32>,
    /// What comes back from the hall in the pauses, against the voice: today,
    /// and with the processing at each of [`LOUDER_DB`]. A loop that rings
    /// quietly shows here long before it counts as ringing.
    pub pauses_today_db: Option<f32>,
    pub pauses_db: Vec<Option<f32>>,
}

/// Gains above today's working gain at which the quality is measured, dB.
pub const LOUDER_DB: [f32; 8] = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0];

/// How far below today's working gain a clean sound is looked for, dB.
const LOWEST_DB: f32 = 12.0;

/// The most that may swell beside the words, dB: at 3.9 and 4.0 the owner found
/// a hall fine, at 5.3 unpleasant (25.12.2026). Unlike what today's channel has
/// in each case, it is the same for all.
pub const BEARABLE_DB: f32 = 4.0;

/// How much more the place returns to which the microphone jumps, dB. Today's
/// working gain is 4 dB above the ringing point there.
pub const JUMP_DB: f32 = 10.0;

/// What happens two seconds into the voice.
pub(crate) enum Event<'a> {
    Nothing,
    /// The processing is switched on. Until then it does not even listen.
    SwitchedOn,
    /// The microphone jumps to this place.
    Jump(&'a [f32]),
}

/// Steps before that.
const BEFORE: usize = 2 * crate::RATE as usize / HOP;

/// The processing, then today's channel.
struct Channel<'a> {
    first: &'a mut dyn Processor,
    /// Steps before the processing is switched on.
    asleep: usize,
    chain: Chain,
    /// What came out of the processing, for the look at the voice.
    clean: Vec<f32>,
    /// And out of the channel.
    sent: Vec<f32>,
}

impl Processor for Channel<'_> {
    fn process(&mut self, block: &mut [f32]) {
        if self.asleep > 0 {
            self.asleep -= 1;
        } else {
            self.first.process(block);
        }
        self.clean.extend_from_slice(block);
        self.chain.process(block);
        self.sent.extend_from_slice(block);
    }
    fn hear_pa(&mut self, pa: &[f32]) {
        self.first.hear_pa(pa);
    }
    fn reset(&mut self) {
        self.first.reset();
        self.chain.reset();
        self.clean.clear();
        self.sent.clear();
    }
}

/// Length of one look at the returning sound.
const LOOK: usize = (0.2 * crate::RATE) as usize;
/// Silence after the voice, in which a loop must fall silent, and the part of
/// it at the end that is looked at.
const SILENCE: usize = (1.5 * crate::RATE) as usize;
const END: usize = (0.5 * crate::RATE) as usize;
/// Louder than this against the voice, the loop rings on in that silence.
const RINGS_ON_DB: f32 = -20.0;

/// One processing on one stage.
pub(crate) struct Trial<'a> {
    case: &'a Case<'a>,
    p: &'a mut dyn Processor,
    /// The voice, and the same with the silence behind it.
    pub(crate) voice: Vec<f32>,
    longer: Vec<f32>,
    /// What the processing has heard in this hall before, see [`Trial::after`].
    before: Vec<f32>,
    /// What else is played, from the beginning of that on, see [`Trial::with_played`].
    played: Option<&'a Played>,
    /// Level of the voice behind the processing, dBFS. Gate and compressor are
    /// set up for it. Set up for the microphone, the compressor would have less
    /// to do behind a processing that turns down, and that would look like gain.
    channel_db: f32,
    /// What the channel makes of `longer` when nothing comes back from the
    /// hall. It does not depend on the gain, so one pass serves every gain.
    open: Vec<f32>,
}

impl<'a> Trial<'a> {
    pub(crate) fn new(case: &'a Case<'a>, p: &'a mut dyn Processor) -> Self {
        let scale = from_db(case.level_db) / rms(case.voice).max(1e-9);
        let steps = case.voice.len() / HOP * HOP;
        let voice: Vec<f32> = case.voice[..steps].iter().map(|v| v * scale).collect();
        let mut longer = voice.clone();
        longer.resize(steps + SILENCE, 0.0);
        let mut open = longer.clone();
        p.reset();
        for block in open.as_chunks_mut::<HOP>().0 {
            p.process(block);
        }
        // One that lets nothing through at all needs a level all the same.
        let channel_db = crate::db(rms(&open[..steps]).max(1e-6));
        let mut chain = Chain::new(channel_db);
        for block in open.as_chunks_mut::<HOP>().0 {
            chain.process(block);
        }
        Self {
            case,
            p,
            voice,
            longer,
            before: Vec::new(),
            played: None,
            channel_db,
            open,
        }
    }

    /// Somebody speaks as loud in the same loop first, at the first place of the microphone. Only the voice of
    /// the case is measured. A search for the ringing point leaves it out.
    pub(crate) fn after(mut self, before: &[f32]) -> Self {
        let scale = from_db(self.case.level_db) / rms(before).max(1e-9);
        let steps = before.len() / HOP * HOP;
        self.before = before[..steps].iter().map(|v| v * scale).collect();
        self
    }

    /// Other sound that is meant to be there, by the PA in place of the band of the case. A search for the ringing
    /// point leaves it out too: how loud today's channel is set does not hang on what is played beside it.
    pub(crate) fn with_played(mut self, played: Option<&'a Played>) -> Self {
        self.played = played;
        self
    }

    /// The loop, and what came out of the processing, while the voice is there.
    fn pass(&mut self, gain_db: f32, silence: bool, event: &Event) -> (Run, Vec<f32>) {
        let (mut run, mut clean, before) = self.whole_pass(gain_db, silence, event);
        for sound in [&mut run.mic, &mut run.speaker, &mut clean] {
            sound.drain(..before);
        }
        (run, clean)
    }

    /// The same with what was before the voice, and how long that was.
    pub(crate) fn whole_pass(
        &mut self,
        gain_db: f32,
        silence: bool,
        event: &Event,
    ) -> (Run, Vec<f32>, usize) {
        self.p.reset();
        let measured = !silence && matches!(event, Event::Nothing);
        let before: &[f32] = if measured { &self.before } else { &[] };
        let played = self.played.filter(|_| measured);
        if measured {
            self.p.follow(&[before, &self.voice].concat());
        }
        let mut source = [before, if silence { &self.longer } else { &self.voice }].concat();
        for (s, d) in source.iter_mut().zip(played.iter().flat_map(|p| &p.direct)) {
            *s += d;
        }
        let mut channel = Channel {
            first: self.p,
            asleep: match event {
                Event::SwitchedOn => BEFORE,
                _ => 0,
            },
            chain: Chain::new(self.channel_db),
            clean: Vec::with_capacity(source.len()),
            sent: Vec::with_capacity(source.len()),
        };
        let mut closed = self
            .case
            .closed_loop(gain_db)
            .with_band(played.map_or(&self.case.band, |p| &p.by_pa))
            .still_for(before.len() / HOP);
        if let Event::Jump(place) = event {
            closed = closed.with_jump(BEFORE, place);
        }
        let mut run = closed.run(&source, &mut channel);
        if played.is_some() {
            // The part of this microphone: how loud its voice is must not be read from the music beside it.
            let gain = from_db(gain_db);
            run.speaker = channel.sent.iter().map(|s| (s * gain).tanh()).collect();
        }
        (run, channel.clean, before.len())
    }

    /// The sound that comes back once to a place, without the loop.
    fn back_once(&self, gain_db: f32, place: &[f32]) -> Vec<f32> {
        let gain = from_db(gain_db);
        let mut fir = crate::fir::PartitionedFir::new(place, HOP);
        let (mut played, mut back) = ([0.0; HOP], vec![0.0; self.open.len()]);
        let steps = self.open.as_chunks::<HOP>().0.iter();
        for (k, (o, b)) in steps.zip(back.as_chunks_mut::<HOP>().0).enumerate() {
            let at = k * HOP..(k + 1) * HOP;
            let band = self.case.band.get(at).unwrap_or(&[0.0; HOP]);
            for ((s, o), b) in played.iter_mut().zip(o).zip(band) {
                *s = (o * gain + b).tanh();
            }
            fir.push(&played, b);
        }
        back
    }

    /// For each look of 200 ms while the voice is there: does more sound come
    /// back than 6 dB above both the voice and what comes back without the
    /// loop? And does the loop ring on after the voice?
    fn howling(&mut self, gain_db: f32, event: &Event) -> (Vec<bool>, bool) {
        let (run, _) = self.pass(gain_db, true, event);
        let returned: Vec<f32> = (run.mic.iter().zip(&self.longer))
            .map(|(m, s)| m - s)
            .collect();
        let place = match event {
            Event::Jump(place) => place,
            _ => self.case.room.start(),
        };
        let once = self.back_once(gain_db, place);
        let (voice, end) = (self.voice.len(), self.longer.len() - END);
        let level = rms(&self.voice);
        let limit = level.max(rms(&once[..voice])) * from_db(6.0);
        let looks = returned[..voice].chunks(LOOK);
        // A large hall alone may still be heard at a high gain.
        let quiet = (level * from_db(RINGS_ON_DB)).max(rms(&once[end..]) * from_db(6.0));
        (
            looks.map(|w| rms(w) > limit).collect(),
            rms(&returned[end..]) > quiet,
        )
    }

    /// True when the loop feeds itself in the last two seconds of the voice or
    /// after it.
    fn rings(&mut self, gain_db: f32) -> bool {
        let (looks, rings_on) = self.howling(gain_db, &Event::Nothing);
        rings_on || looks[looks.len().saturating_sub(10)..].contains(&true)
    }

    /// Lowest gain that rings: up in steps of 2 dB, then the half decibel.
    fn first_ring(&mut self) -> f32 {
        let limit = crate::limit::critical_gain_db(self.case.room.start(), self.case.delay);
        let mut gain = limit - 4.0;
        if self.rings(gain + 2.0) {
            // The limit is that of the first place. A microphone that walks may
            // come to one that returns much more.
            while gain > limit - CEILING_DB && self.rings(gain) {
                gain -= 2.0;
            }
        }
        while gain < limit + CEILING_DB {
            if self.rings(gain + 2.0) {
                return (1..4)
                    .map(|k| gain + 0.5 * k as f32)
                    .find(|g| self.rings(*g))
                    .unwrap_or(gain + 2.0);
            }
            gain += 2.0;
        }
        limit + CEILING_DB
    }

    /// Seconds from the event to the last look that still howls. `None` when it
    /// rings on after the voice.
    fn stop_howl_s(&mut self, gain_db: f32, event: &Event) -> Option<f32> {
        let (looks, rings_on) = self.howling(gain_db, event);
        let after = &looks[BEFORE * HOP / LOOK..];
        let steps = after.iter().rposition(|h| *h).map_or(0, |k| k + 1);
        (!rings_on).then_some(steps as f32 * LOOK as f32 / crate::RATE)
    }

    /// The same for a jump to the second place of the room, made as loud as
    /// [`JUMP_DB`] says.
    fn stop_jump_s(&mut self, gain_db: f32) -> Option<f32> {
        let limit = |place| crate::limit::critical_gain_db(place, self.case.delay);
        let (start, other) = (self.case.room.start(), &self.case.room.places[1]);
        let size = from_db(limit(other) - limit(start) + JUMP_DB);
        let place: Vec<f32> = other.iter().map(|h| h * size).collect();
        self.stop_howl_s(gain_db, &Event::Jump(&place))
    }

    /// Level of the voice in `out`, against the voice at the microphone. A
    /// shifted voice is looked for with the voice shifted in the same way.
    fn voice_in(&self, out: &[f32], delay: usize) -> f32 {
        let hz = self.p.shift_hz();
        if hz == 0.0 {
            return voice_level_db(&self.voice, out, delay);
        }
        let mut voice = self.voice.clone();
        dfb_core::Shift::new(hz, HOP).process(&mut voice);
        voice_level_db(&voice, out, delay)
    }

    /// How loud the hall hears the voice.
    fn hall(&mut self, gain_db: f32, delay: usize) -> f32 {
        let (run, _) = self.pass(gain_db, false, &Event::Nothing);
        self.voice_in(&run.speaker, delay)
    }

    /// What swells beside the voice in `clean`. A processing that turns down
    /// turns the whistling down as well, which makes nothing cleaner: the voice
    /// counts at the same level always.
    fn as_loud_as_the_voice(&self, clean: &[f32], delay: usize) -> Vec<f32> {
        let up = from_db(-self.voice_in(clean, delay));
        clean.iter().map(|s| s * up).collect()
    }

    fn stands_out(&self, clean: &[f32], delay: usize) -> StandsOut {
        let clean = self.as_loud_as_the_voice(clean, delay);
        let under_the_voice = |x: &'a [f32]| x.get(self.before.len()..).unwrap_or(&[]);
        let meant = self.played.map_or(Meant::default(), |p| Meant {
            music: under_the_voice(&p.returned),
            direct: under_the_voice(&p.direct),
        });
        stands_out(&self.voice, meant, &clean, delay)
    }

    fn swell_at(&mut self, gain_db: f32, delay: usize) -> f32 {
        let (_, clean) = self.pass(gain_db, false, &Event::Nothing);
        self.stands_out(&clean, delay).swell_db()
    }

    fn beside(&mut self, gain_db: f32, delay: usize) -> Beside {
        let (run, clean) = self.pass(gain_db, false, &Event::Nothing);
        let beside = self.stands_out(&clean, delay);
        let kept = (self.p.followed()).and_then(|f| f.get(self.before.len()..));
        Beside {
            // The gains need one step, whatever the processing waits for beside them.
            dented: kept.map(|kept| dented(&self.voice, kept, HOP)),
            hall_db: self.voice_in(&run.speaker, delay),
            swell_db: beside.swell_db(),
            whistle: beside.whistle(),
            // Other sound hangs behind the words too, and is meant to.
            hangs_db: (self.played.is_none())
                .then(|| hangs_db(&self.voice, &clean, delay))
                .flatten(),
            short: (self.played.is_none()).then(|| {
                short_tones(
                    &self.voice,
                    &self.as_loud_as_the_voice(&clean, delay),
                    delay,
                )
            }),
        }
    }

    /// Highest gain, from `normal` on, up to which no more than `limit` swells
    /// beside the voice; `swells` are the values at [`LOUDER_DB`]. Below
    /// `normal` when it is too much there already.
    fn clean_up_to(&mut self, normal: f32, swells: &[f32], limit: f32, delay: usize) -> f32 {
        let between = |a: (f32, f32), b: (f32, f32)| {
            a.0 + (b.0 - a.0) * ((limit - a.1) / (b.1 - a.1)).clamp(0.0, 1.0)
        };
        if swells[0] > limit {
            let mut above = (normal, swells[0]);
            while above.0 > normal - LOWEST_DB {
                let gain = above.0 - 2.0;
                let here = (gain, self.swell_at(gain, delay));
                if here.1 <= limit {
                    return between(here, above);
                }
                above = here;
            }
            return above.0;
        }
        let at = |k: usize| (normal + LOUDER_DB[k], swells[k]);
        match swells.iter().position(|s| *s > limit) {
            Some(k) => between(at(k - 1), at(k)),
            None => at(swells.len() - 1).0,
        }
    }

    fn voice_lost_db(&mut self, gain_db: f32, delay: usize) -> f32 {
        let (_, clean) = self.pass(gain_db, false, &Event::Nothing);
        (-self.voice_in(&clean, delay)).max(0.0)
    }
}

/// Level (dB) of what comes back in the pauses of the voice, against the voice.
/// `None` for a voice that makes no pauses.
pub fn left_in_pauses_db(source: &[f32], mic: &[f32]) -> Option<f32> {
    let (level, floor) = (rms(source), rms(source) * from_db(-30.0));
    let looks: Vec<&[f32]> = source.chunks(LOOK).collect();
    // The first quiet look still holds the hall's own reverberation.
    let left: Vec<f32> = (1..looks.len())
        .filter(|k| rms(looks[k - 1]) < floor && rms(looks[*k]) < floor)
        .flat_map(|k| (k * LOOK..((k + 1) * LOOK).min(mic.len())).map(|n| mic[n] - source[n]))
        .collect();
    (!left.is_empty()).then(|| crate::db(rms(&left) / level))
}

/// Music at a level against the voice in the hall: `db` above the voice when
/// today's channel works 6 dB below the calculated ringing point.
pub fn band_for(room: &Room, delay: usize, level_db: f32, music: &[f32], db: f32) -> Vec<f32> {
    let limit = crate::limit::critical_gain_db(room.start(), delay);
    let scale = from_db(level_db + limit - MARGIN_DB + db) / rms(music).max(1e-9);
    music.iter().map(|m| m * scale).collect()
}

/// Lowest gain at which today's channel rings.
pub fn today_rings_at(case: &Case) -> f32 {
    Trial::new(case, &mut Nothing).first_ring()
}

/// What the loudspeaker plays at a gain, for listening. `before` as in [`clean`].
pub fn hall_hears(case: &Case, before: &[f32], gain_db: f32, p: &mut dyn Processor) -> Vec<f32> {
    Trial::new(case, p)
        .after(before)
        .pass(gain_db, false, &Event::Nothing)
        .0
        .speaker
}

/// What is to be heard beside the voice at one gain: what swells with the
/// words, and what hangs behind them ([`hangs_db`]).
#[derive(Clone, Debug)]
pub struct Beside {
    /// How loud the hall hears the voice, against the voice at the microphone. A processing that takes much of the
    /// voice whistles less at the same gain, so two of them are compared at the same of this.
    pub hall_db: f32,
    pub swell_db: f32,
    /// The part of the voice that is missing for a moment, see [`dented`]. `None` for a processing that cannot say what it
    /// does to the voice alone.
    pub dented: Option<f32>,
    /// The loudest tone that stands beside the voice for a quarter of a second, see [`StandsOut::whistle`].
    pub whistle: Whistle,
    pub hangs_db: Option<f32>,
    /// The tones too short for either, see [`short_tones`]. Nobody can say it with music in the PA.
    pub short: Option<ShortTones>,
}

/// The result of [`clean`]: `with` is the processing at each of [`LOUDER_DB`].
#[derive(Clone, Debug)]
pub struct Clean {
    /// See [`Score::clean_db`].
    pub louder_db: f32,
    /// The same up to where [`BEARABLE_DB`] swells beside the words, however
    /// much it is today.
    pub bearable_db: f32,
    pub today: Beside,
    pub with: Vec<Beside>,
}

/// Only [`Score::clean_db`], [`Score::swell_today_db`] and [`Score::swell_db`],
/// in a quarter of the time, and what hangs behind the words. `before` is what
/// was heard in the same loop until then, by today's channel as well: the hall
/// still rings from it. With nothing the processing was switched on just now.
pub fn clean(case: &Case, before: &[f32], p: &mut dyn Processor, delay: usize) -> Clean {
    clean_beside(case, before, None, p, delay)
}

/// The same while other sound is `played`, before the voice and under it.
pub fn clean_beside(
    case: &Case,
    before: &[f32],
    played: Option<&Played>,
    p: &mut dyn Processor,
    delay: usize,
) -> Clean {
    let mut nothing = Nothing;
    let (mut today, mut with) = (
        Trial::new(case, &mut nothing)
            .after(before)
            .with_played(played),
        Trial::new(case, p).after(before).with_played(played),
    );
    let normal = today.first_ring() - MARGIN_DB;
    let now = today.beside(normal, 0);
    let louder: Vec<Beside> = LOUDER_DB
        .iter()
        .map(|louder| with.beside(normal + louder, delay))
        .collect();
    let swells: Vec<f32> = louder.iter().map(|b| b.swell_db).collect();
    let loud = today.hall(normal, 0);
    let mut louder_up_to = |limit| {
        let gain = with.clean_up_to(normal, &swells, limit, delay);
        with.hall(gain, delay) - loud
    };
    Clean {
        louder_db: louder_up_to(now.swell_db),
        bearable_db: louder_up_to(BEARABLE_DB),
        today: now,
        with: louder,
    }
}

pub fn score(case: &Case, p: &mut dyn Processor, delay: usize) -> Score {
    let mut nothing = Nothing;
    let (mut today, mut with) = (Trial::new(case, &mut nothing), Trial::new(case, p));
    let (gain_off, gain_on) = (today.first_ring(), with.first_ring());
    let normal = gain_off - MARGIN_DB;
    let mic_today = today.pass(normal, false, &Event::Nothing).0.mic;
    let swell_today = today.stands_out(&mic_today, 0).swell_db();
    let (mut quality, mut pauses, mut swells) = (Vec::new(), Vec::new(), Vec::new());
    for louder in LOUDER_DB {
        let (run, clean) = with.pass(normal + louder, false, &Event::Nothing);
        quality.push(quality_db(&with.voice, &clean, delay));
        pauses.push(left_in_pauses_db(&with.voice, &run.mic));
        swells.push(with.stands_out(&clean, delay).swell_db());
    }
    let clean_gain = with.clean_up_to(normal, &swells, swell_today, delay);
    Score {
        limit_db: crate::limit::critical_gain_db(case.room.start(), case.delay),
        gain_off_db: gain_off,
        gain_on_db: gain_on,
        useful_db: with.hall(gain_on - 0.5, delay) - today.hall(gain_off - 0.5, 0),
        clean_db: with.hall(clean_gain, delay) - today.hall(normal, 0),
        swell_today_db: swell_today,
        swell_db: swells,
        voice_lost_db: with.voice_lost_db(gain_on - 0.5, delay),
        voice_lost_normal_db: with.voice_lost_db(normal, delay),
        voice_lost_louder_db: with.voice_lost_db(normal + 6.0, delay),
        stop_howl_s: with.stop_howl_s(gain_off + 4.0, &Event::SwitchedOn),
        stop_jump_s: with.stop_jump_s(normal),
        quality_today_db: quality_db(&today.voice, &mic_today, 0),
        quality_db: quality,
        pauses_today_db: left_in_pauses_db(&today.voice, &mic_today),
        pauses_db: pauses,
    }
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub cases: usize,
    pub useful_db: f32,
    pub useful_db_worst_tenth: f32,
    pub clean_db: f32,
    pub clean_db_worst_tenth: f32,
    pub swell_today_db: f32,
    /// Medians at each of [`LOUDER_DB`].
    pub swell_db: Vec<f32>,
    pub gain_db: f32,
    pub voice_lost_db: f32,
    pub voice_lost_normal_db: f32,
    pub voice_lost_louder_db: f32,
    /// Median time to end a running howl; endless when more than half stay.
    pub stop_howl_s: f32,
    pub howls_that_stay: usize,
    /// The same after a jump to a louder place.
    pub stop_jump_s: f32,
    pub jump_howls_that_stay: usize,
    pub quality_today_db: f32,
    /// Medians at each of [`LOUDER_DB`].
    pub quality_db: Vec<f32>,
    pub pauses_today_db: f32,
    pub pauses_db: Vec<f32>,
    /// The loudest tenth.
    pub pauses_db_worst_tenth: Vec<f32>,
    pub scores: Vec<Score>,
}

/// The value below which `share` of all values lie.
pub fn quantile(values: impl Iterator<Item = f32>, share: f32) -> f32 {
    let mut v: Vec<f32> = values.collect();
    v.sort_by(f32::total_cmp);
    if v.is_empty() {
        return f32::NAN;
    }
    v[((v.len() - 1) as f32 * share).round() as usize]
}

/// Scores every case, each with its own processor, on all cores.
pub fn report<F>(cases: &[Case], make: F, delay: usize) -> Report
where
    F: Fn() -> Box<dyn Processor> + Sync,
{
    let scores: Vec<Score> = cases
        .par_iter()
        .map(|c| score(c, make().as_mut(), delay))
        .collect();
    let mid = |f: fn(&Score) -> f32| quantile(scores.iter().map(f), 0.5);
    let pauses = |share: f32| -> Vec<f32> {
        (0..LOUDER_DB.len())
            .map(|k| quantile(scores.iter().filter_map(|s| s.pauses_db[k]), share))
            .collect()
    };
    Report {
        cases: scores.len(),
        useful_db: mid(|s| s.useful_db),
        useful_db_worst_tenth: quantile(scores.iter().map(|s| s.useful_db), 0.1),
        clean_db: mid(|s| s.clean_db),
        clean_db_worst_tenth: quantile(scores.iter().map(|s| s.clean_db), 0.1),
        swell_today_db: mid(|s| s.swell_today_db),
        swell_db: (0..LOUDER_DB.len())
            .map(|k| quantile(scores.iter().map(|s| s.swell_db[k]), 0.5))
            .collect(),
        gain_db: mid(|s| s.gain_on_db - s.gain_off_db),
        voice_lost_db: mid(|s| s.voice_lost_db),
        voice_lost_normal_db: mid(|s| s.voice_lost_normal_db),
        voice_lost_louder_db: mid(|s| s.voice_lost_louder_db),
        stop_howl_s: mid(|s| s.stop_howl_s.unwrap_or(f32::INFINITY)),
        quality_today_db: mid(|s| s.quality_today_db),
        quality_db: (0..LOUDER_DB.len())
            .map(|k| quantile(scores.iter().map(|s| s.quality_db[k]), 0.5))
            .collect(),
        pauses_today_db: quantile(scores.iter().filter_map(|s| s.pauses_today_db), 0.5),
        pauses_db: pauses(0.5),
        pauses_db_worst_tenth: pauses(0.9),
        howls_that_stay: scores.iter().filter(|s| s.stop_howl_s.is_none()).count(),
        stop_jump_s: mid(|s| s.stop_jump_s.unwrap_or(f32::INFINITY)),
        jump_howls_that_stay: scores.iter().filter(|s| s.stop_jump_s.is_none()).count(),
        scores,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db;
    use crate::testing::{noise, test_room};
    use std::{
        collections::BTreeMap,
        sync::{Arc, Mutex, OnceLock},
    };

    /// Turns everything down.
    struct Quieter(f32);
    impl Processor for Quieter {
        fn process(&mut self, block: &mut [f32]) {
            block.iter_mut().for_each(|s| *s *= self.0);
        }
        fn reset(&mut self) {}
    }

    /// Syllables of noise: 150 ms on, 100 ms off.
    fn syllables(seed: u64) -> Vec<f32> {
        noise(6 * 48_000, seed)
            .iter()
            .enumerate()
            .map(|(n, x)| if n % 12_000 < 7_200 { *x } else { 0.0 })
            .collect()
    }

    /// One of six cases, for whatever is to be known of it.
    fn in_case<T>(k: u64, what: impl FnOnce(&Case) -> T) -> T {
        what(&Case {
            room: &test_room(k),
            voice: &syllables(k),
            delay: 300 + 100 * k as usize,
            level_db: -44.0,
            moving: false,
            moves: Moves::default(),
            band: Vec::new(),
        })
    }

    fn scores<P: Processor>(make: impl Fn() -> P + Sync) -> Vec<Score> {
        (0..6u64)
            .into_par_iter()
            .map(|k| in_case(k, |case| score(case, &mut make(), 0)))
            .collect()
    }

    /// The scores of today's channel, `None`, and of one that is only `size` times as loud. Several tests look
    /// at the same ones, and making them is what takes the time, so each is made once.
    fn made(size: Option<f32>) -> Vec<Score> {
        type Made = Arc<OnceLock<Vec<Score>>>;
        static ALL: Mutex<BTreeMap<Option<u32>, Made>> = Mutex::new(BTreeMap::new());
        let mine = (ALL.lock().unwrap().entry(size.map(f32::to_bits)))
            .or_default()
            .clone();
        let new = || match size {
            None => scores(|| Nothing),
            Some(size) => scores(|| Quieter(size)),
        };
        mine.get_or_init(new).clone()
    }

    #[test]
    fn nothing_scores_zero() {
        for s in made(None) {
            assert_eq!(s.gain_on_db, s.gain_off_db);
            assert!(s.useful_db.abs() < 0.1, "{s:?}");
            assert!(s.clean_db.abs() < 0.1, "{s:?}");
        }
    }

    /// Turned down, the loop is as clean as before at the same loudness.
    #[test]
    fn turning_down_makes_nothing_cleaner() {
        for down in [-6.0, 6.0] {
            for s in made(Some(from_db(down))) {
                assert!(s.clean_db.abs() <= 0.5, "{down} dB: {s:?}");
            }
        }
    }

    /// The gain says nothing about how loud a voice is that the processing turned down.
    #[test]
    fn how_loud_the_hall_hears_the_voice_is_known_at_every_gain() {
        in_case(1, |case| {
            let clean = |size| clean(case, &[], &mut Quieter(size), 0);
            let (same, down) = (clean(1.0), clean(0.5));
            let today = same.today.hall_db;
            for ((same, down), louder) in same.with.iter().zip(&down.with).zip(LOUDER_DB).take(3) {
                let (up, less) = (same.hall_db - today, down.hall_db - today);
                assert!((up - louder).abs() < 0.7, "{up} at {louder}");
                assert!((less - louder + 6.0).abs() < 0.7, "{less} at {louder}");
            }
        });
    }

    /// Half of what comes back taken away is 6 dB more loudness, no more.
    #[test]
    fn half_the_return_is_6_db_louder_at_the_same_cleanness() {
        for k in 0..4 {
            let (room, voice) = (test_room(k), syllables(k));
            let case = |room| Case {
                room,
                voice: &voice,
                delay: 400,
                level_db: -44.0,
                moving: false,
                moves: Moves::default(),
                band: Vec::new(),
            };
            let quieter = crate::room::Room {
                places: (room.places.iter())
                    .map(|p| p.iter().map(|h| h * 0.5).collect())
                    .collect(),
            };
            let normal = today_rings_at(&case(&room)) - MARGIN_DB;
            let (loud, soft) = (case(&room), case(&quieter));
            let limit = Trial::new(&loud, &mut Nothing).swell_at(normal, 0);
            let mut nothing = Nothing;
            let mut with = Trial::new(&soft, &mut nothing);
            let swells: Vec<f32> = (LOUDER_DB.iter())
                .map(|l| with.swell_at(normal + l, 0))
                .collect();
            let gain = with.clean_up_to(normal, &swells, limit, 0) - normal;
            assert!((5.5..=6.5).contains(&gain), "room {k}: {gain} dB");
        }
    }

    /// What the ear bears does not depend on the channel: as it is, today's may
    /// be louder only where less swells, and turning down changes nothing.
    #[test]
    fn what_the_ear_bears_is_the_same_for_all() {
        for k in 0..2 {
            let (room, voice) = (test_room(k), syllables(k));
            let case = Case {
                room: &room,
                voice: &voice,
                delay: 400,
                level_db: -44.0,
                moving: false,
                moves: Moves::default(),
                band: Vec::new(),
            };
            let as_it_is = clean(&case, &[], &mut Nothing, 0);
            assert_eq!(
                as_it_is.bearable_db > 0.0,
                as_it_is.today.swell_db < BEARABLE_DB,
                "{as_it_is:?}"
            );
            let turned = clean(&case, &[], &mut Quieter(from_db(-6.0)), 0);
            let moved = turned.bearable_db - as_it_is.bearable_db;
            assert!(moved.abs() <= 0.5, "{moved} dB, {as_it_is:?}");
        }
    }

    /// Lets everything through for its first four seconds and takes a tenth afterwards.
    struct Learner(usize);
    impl Processor for Learner {
        fn process(&mut self, block: &mut [f32]) {
            self.0 += block.len();
            if self.0 > 4 * 48_000 {
                block.iter_mut().for_each(|s| *s *= 0.1);
            }
        }
        fn reset(&mut self) {
            self.0 = 0;
        }
    }

    /// What was heard before counts for the processing, and nothing of it is measured.
    #[test]
    fn a_hall_can_be_known_from_before() {
        let (room, voice, other) = (test_room(1), syllables(1), syllables(2));
        for moving in [false, true] {
            let case = Case {
                room: &room,
                voice: &voice,
                delay: 400,
                level_db: -44.0,
                moving,
                moves: Moves::default(),
                band: Vec::new(),
            };
            let normal = today_rings_at(&case) - MARGIN_DB;
            let heard = |before: &[f32]| {
                let mut learner = Learner(0);
                let mut trial = Trial::new(&case, &mut learner).after(before);
                let (run, clean) = trial.pass(normal, false, &Event::Nothing);
                assert_eq!((run.mic.len(), clean.len()), (voice.len(), voice.len()));
                db(rms(&clean[..48_000]) / rms(&run.mic[..48_000]))
            };
            assert!(heard(&[]).abs() < 0.01, "just switched on");
            assert!((heard(&other) + 20.0).abs() < 0.01, "after 6 s of somebody");
            let hall = |before: &[f32]| hall_hears(&case, before, normal, &mut Learner(0));
            assert_eq!(hall(&other).len(), voice.len());
            assert!(
                rms(&hall(&other)) < 0.5 * rms(&hall(&[])),
                "and so it sounds"
            );
        }
    }

    /// The hall still rings from the clip before, in today's channel as well.
    #[test]
    fn nothing_scores_zero_in_a_known_hall_too() {
        (0..4u64).into_par_iter().for_each(|k| {
            let c = in_case(k, |case| clean(case, &syllables(k + 1), &mut Nothing, 0));
            assert!(c.louder_db.abs() < 0.1, "case {k}: {c:?}");
            assert_eq!(c.today.swell_db, c.with[0].swell_db, "case {k}");
        });
    }

    /// Music by the PA for as long as the clip before, and under the voice.
    fn beside_music(case: &Case, before: usize) -> Played {
        let music = noise(before + case.voice.len(), 40).into_iter();
        let mut last = 0.0;
        // Not white, as no music is.
        let music = music.map(move |x| {
            last = 0.8 * last + x;
            last
        });
        Played::new(case, before, music, -10.0, None)
    }

    /// Today's channel rings with the music as well as with the voice, and so does the same channel again.
    #[test]
    fn nothing_scores_zero_beside_music_too() {
        (0..4u64).into_par_iter().for_each(|k| {
            let c = in_case(k, |case| {
                let before = vec![0.0; 6 * 48_000];
                let played = beside_music(case, before.len());
                clean_beside(case, &before, Some(&played), &mut Nothing, 0)
            });
            assert!(c.louder_db.abs() < 0.1, "case {k}: {c:?}");
            assert_eq!(c.today.swell_db, c.with[0].swell_db, "case {k}");
        });
    }

    /// So far down the PA plays hardly anything but the music.
    #[test]
    fn music_does_not_pose_as_the_voice_in_the_hall() {
        in_case(1, |case| {
            let played = beside_music(case, 0);
            let hall = |played| {
                let mut nothing = Nothing;
                let mut trial = Trial::new(case, &mut nothing).with_played(played);
                trial.hall(-55.0, 0)
            };
            let (alone, beside) = (hall(None), hall(Some(&played)));
            // The compressor hears what comes back of the music as well, and turns down a little more.
            assert!(
                (alone - beside).abs() < 2.0,
                "{alone}, beside it {beside} dB"
            );
        });
    }

    /// Knows what is right and gives it, one step late.
    struct Knows {
        right: Vec<f32>,
        at: usize,
    }
    impl Processor for Knows {
        fn process(&mut self, block: &mut [f32]) {
            match self.at.checked_sub(HOP) {
                Some(at) => block.copy_from_slice(&self.right[at..at + HOP]),
                None => block.fill(0.0),
            }
            self.at += HOP;
        }
        fn reset(&mut self) {
            self.at = 0;
        }
    }

    /// The voice alone, or with all that comes back of the music: both are perfect, however loud it is.
    #[test]
    fn nothing_swells_when_only_right_sound_is_left() {
        in_case(1, |case| {
            let before = vec![0.0; 2 * 48_000];
            let played = beside_music(case, before.len());
            let mut nothing = Nothing;
            let voice = Trial::new(case, &mut nothing).after(&before).voice;
            for with_music in [0.0, 1.0] {
                let mut right = [&before[..], &voice].concat();
                for (r, m) in right.iter_mut().zip(&played.returned) {
                    *r += with_music * m;
                }
                let mut knows = Knows { right, at: 0 };
                let c = clean_beside(case, &before, Some(&played), &mut knows, HOP);
                for beside in &c.with {
                    assert!(beside.swell_db < 1e-3, "{with_music}: {c:?}");
                }
                assert!((c.louder_db - LOUDER_DB[7]).abs() < 1.0, "{c:?}");
            }
        });
    }

    /// The hall brings back half of everything, and the music is played twice as loud: only the loop is quieter.
    #[test]
    fn half_the_return_is_6_db_louder_beside_music_too() {
        for k in 0..2 {
            let (room, voice) = (test_room(k), syllables(k));
            let quieter = crate::room::Room {
                places: (room.places.iter())
                    .map(|p| p.iter().map(|h| h * 0.5).collect())
                    .collect(),
            };
            let case = |room| Case {
                room,
                voice: &voice,
                delay: 400,
                level_db: -44.0,
                moving: false,
                moves: Moves::default(),
                band: Vec::new(),
            };
            let (loud, soft) = (case(&room), case(&quieter));
            let normal = today_rings_at(&loud) - MARGIN_DB;
            let music = [&loud, &soft].map(|case| beside_music(case, 0));
            let limit = Trial::new(&loud, &mut Nothing)
                .with_played(Some(&music[0]))
                .swell_at(normal, 0);
            let mut nothing = Nothing;
            let mut with = Trial::new(&soft, &mut nothing).with_played(Some(&music[1]));
            let swells: Vec<f32> = (LOUDER_DB.iter())
                .map(|l| with.swell_at(normal + l, 0))
                .collect();
            let gain = with.clean_up_to(normal, &swells, limit, 0) - normal;
            assert!((5.5..=6.5).contains(&gain), "room {k}: {gain} dB");
        }
    }

    #[test]
    fn the_pa_is_expected_10_ms_before_the_nearest_place_is_reached() {
        let place = |first: usize| [vec![0.0; first], vec![1.0, 0.5]].concat();
        let room = Room {
            places: vec![place(900), place(700)],
        };
        let after = |moving| {
            let case = Case {
                room: &room,
                voice: &[],
                delay: 500,
                level_db: -44.0,
                moving,
                moves: Moves::default(),
                band: Vec::new(),
            };
            case.pa_heard_after()
        };
        assert_eq!((after(false), after(true)), (920, 720));
    }

    #[test]
    fn turning_down_by_6_db_scores_zero() {
        let useful = quantile(made(Some(from_db(-6.0))).iter().map(|s| s.useful_db), 0.5);
        assert!(useful.abs() <= 1.0, "{useful} dB");
    }

    /// The compressor behind it would have less to do, which is no merit.
    #[test]
    fn turning_down_by_any_amount_scores_zero() {
        for down in [-6.0, -12.0, -20.0] {
            for s in made(Some(from_db(down))) {
                assert!(s.useful_db.abs() <= 0.5, "{down} dB: {s:?}");
            }
        }
    }

    /// Level of what the loudspeaker still plays one and a half seconds after
    /// the voice, against the voice, `over` today's ringing point.
    fn left_after_the_voice_db(room: u64, over: f32) -> f32 {
        let (room, voice) = (test_room(room), syllables(room));
        let and_silence = [voice.clone(), vec![0.0; 2 * 48_000]].concat();
        let case = |voice| Case {
            room: &room,
            voice,
            delay: 500,
            level_db: -44.0,
            moving: false,
            moves: Moves::default(),
            band: Vec::new(),
        };
        let today = today_rings_at(&case(&voice[..]));
        let heard = hall_hears(&case(&and_silence[..]), &[], today + over, &mut Nothing);
        db(rms(&heard[voice.len() + 72_000..]) / rms(&heard[..voice.len()]))
    }

    /// The compressor holds a howl at a few decibels above the voice, where it
    /// is as unbearable as a louder one.
    #[test]
    fn a_loop_below_its_ringing_point_falls_silent_after_the_voice() {
        for room in 0..6 {
            let left = left_after_the_voice_db(room, -1.0);
            assert!(left < -20.0, "room {room} rings on at {left} dB");
            let left = left_after_the_voice_db(room, 1.0);
            assert!(left > -20.0, "room {room} is silent at {left} dB");
        }
    }

    /// Its gate and its compressor hold a loop back a little beyond that.
    #[test]
    fn todays_channel_rings_where_the_calculation_says() {
        for s in made(None) {
            assert!(
                (-1.0..=3.0).contains(&(s.gain_off_db - s.limit_db)),
                "{s:?}"
            );
        }
    }

    #[test]
    fn a_walk_to_a_place_that_returns_more_rings_far_below_the_first_one() {
        let mut room = test_room(2);
        room.places[1] = room.start().iter().map(|h| h * from_db(12.0)).collect();
        let voice = syllables(2);
        let case = Case {
            room: &room,
            voice: &voice,
            delay: 500,
            level_db: -44.0,
            moving: true,
            moves: Moves::default(),
            band: Vec::new(),
        };
        let first = crate::limit::critical_gain_db(room.start(), 500);
        let over = today_rings_at(&case) - first;
        assert!((-13.0..=-7.0).contains(&over), "{over} dB");
    }

    #[test]
    fn voice_lost_of_a_half_gain_is_6_db() {
        let voice = syllables(1);
        let half: Vec<f32> = voice.iter().map(|v| v * 0.5).collect();
        assert!((voice_level_db(&voice, &half, 0) + 6.02).abs() < 0.05);
        // Foreign noise on top does not hide the loss.
        let hum = noise(voice.len(), 77);
        let covered: Vec<f32> = half.iter().zip(&hum).map(|(v, n)| v + 0.5 * n).collect();
        assert!((voice_level_db(&voice, &covered, 0) + 6.0).abs() < 0.5);
        assert!(voice_level_db(&voice, &voice, 0).abs() < 0.01);
    }

    #[test]
    fn the_hall_hears_a_voice_below_the_ringing_point_and_a_howl_above_it() {
        let (room, voice) = (test_room(2), syllables(2));
        let case = Case {
            room: &room,
            voice: &voice,
            delay: 500,
            level_db: -44.0,
            moving: false,
            moves: Moves::default(),
            band: Vec::new(),
        };
        let today = today_rings_at(&case);
        // In a pause near the end: silence below the point, sound above it.
        let pause = 5 * 48_000 + 48_000 - 3_000..6 * 48_000 - 500;
        let level = |over: f32| {
            let heard = hall_hears(&case, &[], today + over, &mut Nothing);
            db(rms(&heard[pause.clone()]) / rms(&heard[..48_000]))
        };
        assert!(level(-6.0) < -8.0, "{} dB", level(-6.0));
        assert!(level(5.0) > 0.0, "{} dB", level(5.0));
    }

    #[test]
    fn reports_time_to_stop_a_running_howl() {
        // Silence ends every howl at once; doing nothing ends none.
        for s in made(Some(0.0)) {
            assert!(s.stop_howl_s.unwrap() <= 0.8, "{s:?}");
        }
        for s in made(None) {
            assert_eq!(s.stop_howl_s, None);
        }
    }

    #[test]
    fn reports_a_howl_after_a_jump_in_front_of_a_loudspeaker() {
        for s in made(None) {
            assert_eq!(s.stop_jump_s, None, "{s:?}");
        }
        // Silence brings none about, and 10 dB less keeps the loop below its ringing point.
        for s in made(Some(0.0)) {
            assert!(s.stop_jump_s.unwrap() <= 0.4, "{s:?}");
        }
        (0..6).into_par_iter().for_each(|k| {
            let stopped = in_case(k, |case| {
                let normal = today_rings_at(case) - MARGIN_DB;
                Trial::new(case, &mut Quieter(from_db(-10.0))).stop_jump_s(normal)
            });
            assert!(stopped.unwrap() <= 0.4, "case {k}: {stopped:?}");
        });
    }

    #[test]
    fn a_known_shift_of_a_few_hertz_is_no_lost_voice() {
        /// Half as loud and shifted.
        struct Shifted(dfb_core::Shift);
        impl Processor for Shifted {
            fn process(&mut self, block: &mut [f32]) {
                block.iter_mut().for_each(|s| *s *= 0.5);
                self.0.process(block);
            }
            fn shift_hz(&self) -> f32 {
                3.0
            }
            fn reset(&mut self) {
                self.0.reset();
            }
        }
        let mut shifted = Shifted(dfb_core::Shift::new(3.0, HOP));
        let s = in_case(1, |case| score(case, &mut shifted, 0));
        assert!((s.voice_lost_normal_db - 6.0).abs() < 0.2, "{s:?}");
    }

    #[test]
    fn hears_a_quiet_ringing_in_the_pauses_of_a_voice() {
        // Half a second on, a second off.
        let voice: Vec<f32> = noise(6 * 48_000, 3)
            .iter()
            .enumerate()
            .map(|(n, x)| if n % 72_000 < 24_000 { *x } else { 0.0 })
            .collect();
        let with = |back: &dyn Fn(usize) -> f32| {
            let mic: Vec<f32> = voice.iter().enumerate().map(|(n, v)| v + back(n)).collect();
            left_in_pauses_db(&voice, &mic).unwrap()
        };
        let level = rms(&voice);
        // A tone 20 dB below the voice, far too quiet to count as ringing.
        let tone = |n: usize| level * 0.1 * 2f32.sqrt() * (n as f32 * 0.2).sin();
        assert!((with(&tone) + 20.0).abs() < 0.2, "{}", with(&tone));
        // What the hall itself holds for a moment is no ringing.
        let hall = |n: usize| {
            if n % 72_000 < 24_000 + 9_600 {
                level
            } else {
                0.0
            }
        };
        assert!(with(&hall) < -60.0, "{}", with(&hall));
        // A voice without pauses says nothing about them.
        assert_eq!(
            left_in_pauses_db(&noise(48_000, 1), &noise(48_000, 2)),
            None
        );
    }

    #[test]
    fn quantiles() {
        assert_eq!(quantile([3.0, 1.0, 2.0].into_iter(), 0.5), 2.0);
        assert!(quantile(std::iter::empty(), 0.5).is_nan());
    }

    #[test]
    fn db_and_back() {
        assert!((db(from_db(-13.0)) + 13.0).abs() < 1e-4);
    }
}
