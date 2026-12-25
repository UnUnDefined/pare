use super::*;

pub fn mlkem_roundtrip(r: &mut Rng) {
    use ml_kem::{B32, EncapsulateDeterministic, KemCore, MlKem512, kem::Decapsulate};
    let mut block = || B32::from(std::array::from_fn::<_, 32, _>(|_| r.next() as u8));
    type Key = <MlKem512 as KemCore>::DecapsulationKey;
    type Request = (Key, ml_kem::Ciphertext<MlKem512>, B32);
    let inputs = (0..60)
        .map(|_| {
            let (dk, ek) = MlKem512::generate_deterministic(&block(), &block());
            let (ct, k) = ek.encapsulate_deterministic(&block()).unwrap();
            (dk, ct, k)
        })
        .collect::<Vec<_>>();
    workload!(
        mlkem_roundtrip,
        inputs,
        |_| {},
        |s: Vec<Request>| -> Vec<B32> {
            s.iter()
                .map(|(dk, ct, _)| dk.decapsulate(ct).unwrap())
                .collect()
        },
        |inputs, out| {
            assert!(inputs.iter().map(|x| &x.2).eq(out.iter()));
            digest(out.iter().flat_map(|k| k.iter().copied().map(u64::from)))
        }
    );
}

pub fn bls_curve(r: &mut Rng) {
    use bls12_381::{G1Affine, G1Projective, Scalar};
    let scalars = (0..10)
        .map(|_| Scalar::from_bytes_wide(&std::array::from_fn(|_| r.next() as u8)))
        .collect::<Vec<_>>();
    workload!(
        bls_curve,
        scalars,
        |_| {},
        |s: Vec<Scalar>| -> [u8; 48] {
            let total = s
                .iter()
                .map(|k| G1Projective::generator() * k)
                .sum::<G1Projective>();
            G1Affine::from(total).to_compressed()
        },
        |_, out| digest(out.iter().copied().map(u64::from))
    );
}

pub fn fundsp_filter(r: &mut Rng) {
    use fundsp::hacker32::*;
    let input = (0..16000)
        .map(|_| (r.unit() as f32 - 0.5, r.unit() as f32 - 0.5))
        .collect::<Vec<_>>();
    workload!(
        fundsp_filter,
        input,
        |_| {},
        |s: Vec<(f32, f32)>| -> Vec<(f32, f32)> {
            let mut graph =
                (lowpass_hz(1800., 0.8) | lowpass_hz(2000., 0.7)) >> reverb_stereo(12., 1.6, 0.4);
            s.iter().map(|&(x, y)| graph.filter_stereo(x, y)).collect()
        },
        |_, out| digest(
            out.iter()
                .map(|(x, y)| ((x.to_bits() as u64) << 32) | y.to_bits() as u64)
        )
    );
}

pub fn lewton_decode(_: &mut Rng) {
    use lewton::inside_ogg::OggStreamReader;
    use std::io::Cursor;
    workload!(
        lewton_decode,
        &include_bytes!("sweep.ogg")[..],
        |_| {},
        |s: &'static [u8]| -> Vec<i16> {
            let mut ogg = OggStreamReader::new(Cursor::new(*s)).unwrap();
            let mut pcm = Vec::with_capacity(100000);
            while let Some(packet) = ogg.read_dec_packet_itl().unwrap() {
                pcm.extend(packet);
            }
            pcm
        },
        |_, out| {
            assert!(out.len() >= 94000);
            digest(out.iter().map(|&x| x as u64))
        }
    );
}

pub fn etherparse_frames(r: &mut Rng) {
    use etherparse::{PacketBuilder, PacketHeaders, TransportHeader};
    let input = (0..10000)
        .map(|_| {
            (0..900 + (r.next() % 540))
                .map(|_| r.next() as u8)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    workload!(
        etherparse_frames,
        input,
        |_| {},
        |s: Vec<Vec<u8>>| -> Vec<(u16, u16)> {
            let mut frame = Vec::with_capacity(1600);
            s.iter()
                .enumerate()
                .map(|(i, data)| {
                    frame.clear();
                    PacketBuilder::ethernet2([2, 0, 0, 0, 0, 1], [2, 0, 0, 0, 0, 2])
                        .ipv4([10, 0, 0, i as u8], [10, 0, 1, 2], 64)
                        .udp(32000 + i as u16, 443)
                        .write(&mut frame, data)
                        .unwrap();
                    let headers = PacketHeaders::from_ethernet_slice(&frame).unwrap();
                    let Some(TransportHeader::Udp(udp)) = headers.transport else {
                        unreachable!()
                    };
                    (udp.checksum, udp.source_port)
                })
                .collect()
        },
        |_, out| digest(out.iter().map(|&(a, b)| ((a as u64) << 16) | b as u64))
    );
}
