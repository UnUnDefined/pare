//! Another sample rate, and MP3.
use crate::{Rng, Sum, drive, rounded};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Async, FixedAsync, PolynomialDegree, Resampler, SincInterpolationParameters, SincInterpolationType, WindowFunction};
use symphonia::core::audio::sample::Sample;
use symphonia::core::codecs::audio::{AudioCodecParameters, AudioDecoder, AudioDecoderOptions};
use symphonia::core::formats::TrackType;
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::packet::Packet;

const CHANNELS: usize = 2;
const CHUNK: usize = 1024;
const FRAMES: usize = 44_100 / CHUNK * CHUNK;

pub struct Tape {
    wave: Vec<f32>,
    out: Vec<f32>,
    fine: Async<f32>,
    fast: Async<f32>,
}

/// About one second of stereo music: notes with overtones that fade away, a hiss, and drums
fn tape() -> Tape {
    let mut r = Rng::new(0x0a11_ce11);
    let mut wave = vec![0.0f64; FRAMES * CHANNELS];
    for _ in 0..14 {
        let (start, pitch, loud, side) = (r.below(FRAMES * 3 / 4), 110.0 * [1.0, 1.125, 1.25, 1.5, 1.667, 2.0, 2.5, 3.0][r.below(8)], 0.1 + 0.12 * r.unit(), r.unit());
        for i in start..FRAMES {
            let t = (i - start) as f64 / 44_100.0;
            let fade = loud / (1.0 + 9.0 * t) / (1.0 + 2000.0 * t).recip().mul_add(4.0, 1.0);
            let x: f64 = (1..5).map(|k| (std::f64::consts::TAU * pitch * k as f64 * t).sin() / (k * k) as f64).sum();
            wave[2 * i] += fade * x * side;
            wave[2 * i + 1] += fade * x * (1.0 - side);
        }
    }
    let wave: Vec<f32> = wave.iter().map(|x| rounded(x + 0.002 * r.normal()) as f32).collect();
    let how = SincInterpolationParameters::new(128, WindowFunction::BlackmanHarris2).interpolation(SincInterpolationType::Cubic).oversampling_factor(256);
    let ratio = 48_000.0 / 44_100.0;
    Tape {
        wave,
        out: vec![0.0; 2 * CHANNELS * 50_000],
        fine: Async::new_sinc(ratio, 1.1, &how, CHUNK, CHANNELS, FixedAsync::Input).unwrap(),
        fast: Async::new_poly(ratio, 1.1, PolynomialDegree::Septic, CHUNK, CHANNELS, FixedAsync::Input).unwrap(),
    }
}

/// The whole tape with the sinc filter, and once more with polynomials
#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_rubato_resample(t: &mut Tape) -> usize {
    let mut done = 0;
    for how in [&mut t.fine, &mut t.fast] {
        for chunk in t.wave.chunks_exact(CHUNK * CHANNELS) {
            let from = InterleavedSlice::new(chunk, CHANNELS, CHUNK).unwrap();
            let rest = &mut t.out[done * CHANNELS..];
            let room = rest.len() / CHANNELS;
            let mut to = InterleavedSlice::new_mut(rest, CHANNELS, room).unwrap();
            done += how.process_into_buffer(&from, &mut to, None).unwrap().1;
        }
    }
    done
}

pub fn rubato_resample(name: &str) {
    let prepare = |t: &mut Tape| {
        t.fine.reset();
        t.fast.reset();
        t.out.fill(0.0);
    };
    drive(name, tape(), prepare, work_rubato_resample, |t, done| {
        let mut sum = Sum::new();
        sum.add(*done as u64);
        t.out.iter().for_each(|x| sum.add(x.to_bits() as u64));
        sum.end()
    });
}

pub struct Song {
    how: AudioCodecParameters,
    packets: Vec<Packet>,
    decoder: Box<dyn AudioDecoder>,
}

fn decoder(how: &AudioCodecParameters) -> Box<dyn AudioDecoder> {
    symphonia::default::get_codecs().make_audio_decoder(how, &AudioDecoderOptions::default()).unwrap()
}

/// The first frames of a test stream with many bit rates, see `data` in val_fresh_manifest.json
fn song(data: &str) -> Song {
    let file = std::fs::File::open(format!("{data}/l3-he_44khz.bit")).unwrap();
    let from = MediaSourceStream::new(Box::new(file), Default::default());
    let mut format = symphonia::default::get_probe().probe(Hint::new().with_extension("mp3"), from, Default::default(), Default::default()).unwrap();
    let track = format.default_track(TrackType::Audio).unwrap();
    let (id, how) = (track.id, track.codec_params.as_ref().unwrap().audio().unwrap().clone());
    let mut packets = Vec::new();
    while packets.len() < 160 {
        match format.next_packet().unwrap() {
            Some(p) if p.track_id == id => packets.push(p),
            Some(_) => (),
            None => break,
        }
    }
    Song { decoder: decoder(&how), how, packets }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_symphonia_mp3(s: &mut Song) -> Vec<f32> {
    let mut all = Vec::with_capacity(s.packets.len() * 2304);
    for p in &s.packets {
        if let Ok(sound) = s.decoder.decode(p) {
            let at = all.len();
            all.resize(at + sound.samples_interleaved(), f32::MID);
            sound.copy_to_slice_interleaved(&mut all[at..]);
        }
    }
    all
}

pub fn symphonia_mp3(name: &str, data: &str) {
    drive(name, song(data), |s| s.decoder = decoder(&s.how), work_symphonia_mp3, |s, all| {
        let mut sum = Sum::new();
        sum.add(s.packets.len() as u64);
        sum.add(all.len() as u64);
        all.iter().for_each(|x| sum.add(x.to_bits() as u64));
        sum.end()
    });
}
