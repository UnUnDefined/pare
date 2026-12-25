use super::*;

pub fn alac_residuals(rng: &mut Rng) {
    use alac::{Decoder, StreamInfo};
    const N: usize = 4096;
    let info =
        StreamInfo::from_sdp_format_parameters("4096 0 16 40 150 14 1 255 0 0 44100").unwrap();
    let packets = (0..32)
        .map(|_| {
            // Single channel, full frame, no mixing. A zero history multiplier
            // fixes the Rice parameter at 1. Use a one-tap linear predictor.
            let mut bits = vec![false; 23 + 16];
            for field in [0x0801u16, 128] {
                bits.extend((0..16).rev().map(|i| field >> i & 1 != 0));
            }
            for _ in 0..N {
                bits.extend(std::iter::repeat_n(true, (rng.next() % 5) as usize));
                bits.push(false);
            }
            bits.extend([true; 3]); // end element
            bits.resize(bits.len().next_multiple_of(8), false);
            bits.chunks_exact(8)
                .map(|b| b.iter().fold(0u8, |x, &bit| (x << 1) | bit as u8))
                .collect()
        })
        .collect();
    type State = (Decoder, Vec<Vec<u8>>, Vec<i16>);
    workload!(
        alac_residuals,
        (Decoder::new(info), packets, vec![0; 32 * N]),
        |_| {},
        |s: State| -> () {
            for (packet, out) in s.1.iter().zip(s.2.chunks_exact_mut(N)) {
                assert_eq!(s.0.decode_packet(packet, out).unwrap().len(), N);
            }
        },
        |s, _| digest(s.2.iter().map(|&v| v as u64))
    );
}

pub fn biquad_cascade(rng: &mut Rng) {
    use biquad::*;
    let coeff = [500, 1000, 2000, 4000].map(|f| {
        Coefficients::<f32>::from_params(Type::LowPass, 48.khz(), f.hz(), Q_BUTTERWORTH_F32)
            .unwrap()
    });
    let samples: Vec<f32> = (0..125000)
        .map(|_| (rng.unit() * 2.0 - 1.0) as f32)
        .collect();
    workload!(
        biquad_cascade,
        (coeff, samples.clone()),
        |s| s.1.copy_from_slice(&samples),
        |s: ([Coefficients<f32>; 4], Vec<f32>)| -> () {
            let mut filters = s.0.map(DirectForm2Transposed::new);
            for v in &mut s.1 {
                for f in &mut filters {
                    *v = f.run(*v);
                }
            }
        },
        |s, _| digest(s.1.iter().map(|x| x.to_bits() as u64))
    );
}

pub fn hickory_answers(rng: &mut Rng) {
    use hickory_proto::op::Message;
    let packets = (0..1400u16)
        .map(|id| {
            let mut bytes = id.to_be_bytes().to_vec();
            bytes.extend_from_slice(
                b"\x81\x80\0\x01\0\x08\0\0\0\0\x03api\x07example\x03org\0\0\x01\0\x01",
            );
            for _ in 0..8 {
                bytes.extend_from_slice(b"\xc0\x0c\0\x01\0\x01\0\0\0\x3c\0\x04");
                bytes.extend_from_slice(&(rng.next() as u32).to_be_bytes());
            }
            bytes
        })
        .collect();
    workload!(
        hickory_answers,
        packets,
        |_| {},
        |packets: Vec<Vec<u8>>| -> Vec<Message> {
            packets
                .iter()
                .map(|p| Message::from_vec(p).unwrap())
                .collect()
        },
        |_, messages| digest(
            messages
                .iter()
                .flat_map(|m| m.to_vec().unwrap())
                .map(u64::from)
        )
    );
}

pub fn tiff_strips(rng: &mut Rng) {
    use std::io::Cursor;
    use tiff::encoder::{Compression, TiffEncoder, colortype::Gray8};
    let raster = (0..1024 * 1024)
        .map(|i| {
            if i % 47 < 17 {
                rng.next() as u8
            } else {
                (i / 47) as u8
            }
        })
        .collect();
    workload!(
        tiff_strips,
        raster,
        |_| {},
        |raster: Vec<u8>| -> Vec<u8> {
            let mut file = Cursor::new(Vec::new());
            TiffEncoder::new(&mut file)
                .unwrap()
                .with_compression(Compression::Packbits)
                .write_image::<Gray8>(1024, 1024, raster)
                .unwrap();
            file.into_inner()
        },
        |_, file| digest(file.iter().copied().map(u64::from))
    );
}
