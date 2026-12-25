use super::*;

pub fn chfft_audio(rng: &mut Rng) {
    use chfft::RFft1D;
    let signal: Vec<_> = (0..65536).map(|_| rng.unit() - 0.5).collect();
    // CHFFT populates its permutation table on first use. Initialize it
    // before the Callgrind boundary as well as before native repetitions.
    let mut fft = RFft1D::new(signal.len());
    drop(fft.forward(&signal));
    workload!(
        chfft_audio,
        (fft, signal),
        |_| {},
        |s: (RFft1D<f64>, Vec<f64>)| -> Vec<f64> {
            let spectrum = s.0.forward(&s.1);
            s.0.backward(&spectrum)
        },
        |_, out| digest(out.iter().map(|x| x.to_bits()))
    );
}

pub fn adpcm_encode(rng: &mut Rng) {
    let mut level = 0i32;
    let pcm: Vec<_> = (0..96_000)
        .map(|_| {
            level = (level * 15 / 16) + (rng.next() as i16 as i32) / 8;
            level.clamp(-32768, 32767) as i16
        })
        .collect();
    workload!(
        adpcm_encode,
        (pcm, vec![0; 48_000]),
        |_| {},
        |s: (Vec<i16>, Vec<u8>)| -> usize { adpcm::Encoder::new().encode(&s.0, &mut s.1) },
        |s, size| {
            assert_eq!(*size, s.1.len());
            digest(s.1.iter().map(|&v| v as u64))
        }
    );
}

pub fn prost_telemetry(rng: &mut Rng) {
    use prost::Message;
    #[derive(Clone, PartialEq, Message)]
    struct Packet {
        #[prost(sint64, repeated, packed = "true", tag = "1")]
        deltas: Vec<i64>,
    }
    let packet = Packet {
        deltas: (0..320_000).map(|_| (rng.next() as i64) >> 36).collect(),
    };
    let wire = packet.encode_to_vec();
    workload!(
        prost_telemetry,
        wire,
        |_| {},
        |s: Vec<u8>| -> Packet { Packet::decode(s.as_slice()).unwrap() },
        |_, out| {
            assert_eq!(packet, *out);
            digest(out.deltas.iter().map(|&x| x as u64))
        }
    );
}

pub fn exr_tiles(rng: &mut Rng) {
    use exr::meta::header::Header;
    use exr::prelude::*;
    let channels = [ChannelDescription::named("Y", SampleType::F32)]
        .into_iter()
        .collect();
    let header = Header::new("light".into(), (64, 64), channels);
    let raw: Vec<Vec<u8>> = (0..100)
        .map(|_| {
            let base = (rng.next() % 128) as f32;
            (0..4096)
                .flat_map(|i| (base + (i / 16) as f32 / 256.).to_ne_bytes())
                .collect()
        })
        .collect();
    workload!(
        exr_tiles,
        (header, raw.clone()),
        |s| s.1.clone_from(&raw),
        |s: (Header, Vec<Vec<u8>>)| -> Vec<Vec<u8>> {
            s.1.iter_mut()
                .map(|buf| {
                    Compression::RLE
                        .compress_image_section_to_le(
                            &s.0,
                            std::mem::take(buf),
                            IntegerBounds::new((0, 0), (64, 64)),
                        )
                        .unwrap()
                })
                .collect()
        },
        |_, out| digest(out.iter().flatten().map(|&x| x as u64))
    );
}
