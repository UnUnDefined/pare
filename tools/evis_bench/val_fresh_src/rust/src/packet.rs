//! Frames as they come from a network card.
use crate::{Rng, Sum, drive};
use smoltcp::phy::ChecksumCapabilities;
use smoltcp::wire::{
    EthernetAddress, EthernetFrame, EthernetProtocol, IpAddress, IpProtocol, Ipv4Address, Ipv4Packet, Ipv4Repr, Ipv6Address, Ipv6Packet, Ipv6Repr, TcpControl, TcpPacket, TcpRepr, TcpSeqNumber, TcpTimestampRepr, UdpPacket, UdpRepr,
};

pub struct Capture {
    bytes: Vec<u8>,
    frames: Vec<(usize, usize)>,
}

/// Traffic of an office: many acknowledgements without data, many full segments, some small questions and answers over UDP, a quarter of it IPv6,
/// and now and then a frame that is damaged or cut off
fn capture() -> Capture {
    let (mut r, sums) = (Rng::new(0x0a11_ce12), ChecksumCapabilities::default());
    let (mut bytes, mut frames) = (Vec::new(), Vec::new());
    for _ in 0..30_000 {
        let tcp = r.below(100) < 78;
        let size = match r.below(100) {
            0..46 if tcp => 0,
            0..75 if tcp => 1400 - r.skewed(100),
            _ => 20 + r.skewed(700),
        };
        let data: Vec<u8> = (0..size).map(|_| r.next() as u8).collect();
        let (six, host, port) = (r.below(4) == 0, r.skewed(60) as u8, *r.pick(&[443, 443, 443, 80, 53, 5353, 22, 8443]));
        let (from, to) = if six {
            (IpAddress::Ipv6(Ipv6Address::new(0x2001, 0xdb8, 0, 1, 0, 0, 0, host as u16 + 2)), IpAddress::Ipv6(Ipv6Address::new(0x2001, 0xdb8, 9, r.below(9) as u16, 0, 0, 0, r.below(900) as u16)))
        } else {
            (IpAddress::Ipv4(Ipv4Address::new(10, 0, 3, host + 2)), IpAddress::Ipv4(Ipv4Address::new(93, r.below(200) as u8, r.next() as u8, r.next() as u8)))
        };
        let (word, tick) = (r.next(), r.below(1 << 30) as u32);
        let segment = TcpRepr {
            src_port: 49_152 + r.below(9000) as u16,
            dst_port: port,
            control: if size > 0 { TcpControl::Psh } else if r.below(20) == 0 { TcpControl::Syn } else { TcpControl::None },
            seq_number: TcpSeqNumber(word as i32),
            ack_number: Some(TcpSeqNumber((word >> 32) as i32)),
            window_len: r.next() as u16,
            window_scale: None,
            max_seg_size: None,
            sack_permitted: false,
            sack_ranges: [None; 3],
            timestamp: (r.below(3) > 0).then(|| TcpTimestampRepr::new(tick, tick / 3)),
            payload: &data,
        };
        let datagram = UdpRepr { src_port: 1024 + r.below(60_000) as u16, dst_port: port };
        let inner = if tcp { segment.buffer_len() } else { 8 + size };
        let mut frame = vec![0u8; 14 + if six { 40 } else { 20 } + inner];
        let mut eth = EthernetFrame::new_unchecked(&mut frame[..]);
        eth.set_src_addr(EthernetAddress([2, 0, 0, 0, 0, host]));
        eth.set_dst_addr(EthernetAddress([2, 0, 0, 0, 1, 1]));
        eth.set_ethertype(if six { EthernetProtocol::Ipv6 } else { EthernetProtocol::Ipv4 });
        let next_header = if tcp { IpProtocol::Tcp } else { IpProtocol::Udp };
        let body = match (from, to) {
            (IpAddress::Ipv4(src_addr), IpAddress::Ipv4(dst_addr)) => {
                Ipv4Repr { src_addr, dst_addr, next_header, payload_len: inner, hop_limit: 64 }.emit(&mut Ipv4Packet::new_unchecked(eth.payload_mut()), &sums);
                &mut frame[34..]
            }
            (IpAddress::Ipv6(src_addr), IpAddress::Ipv6(dst_addr)) => {
                Ipv6Repr { src_addr, dst_addr, next_header, payload_len: inner, hop_limit: 57 }.emit(&mut Ipv6Packet::new_unchecked(eth.payload_mut()));
                &mut frame[54..]
            }
            _ => unreachable!(),
        };
        if tcp {
            segment.emit(&mut TcpPacket::new_unchecked(body), &from, &to, &sums);
        } else {
            datagram.emit(&mut UdpPacket::new_unchecked(body), &from, &to, size, |b| b.copy_from_slice(&data), &sums);
        }
        match r.below(200) {
            0 => {
                let at = r.below(frame.len());
                frame[at] ^= 1 << r.below(8);
            }
            1 => frame.truncate(20 + r.below(frame.len() - 20)),
            _ => (),
        }
        frames.push((bytes.len(), frame.len()));
        bytes.extend(frame);
    }
    Capture { bytes, frames }
}

#[derive(Default, Clone, Copy)]
pub struct Flow {
    packets: u32,
    bytes: u32,
    last: u32,
    flags: u32,
}

/// Is the frame whole, whose is it, and how much is in it? None if any length or checksum is wrong.
fn one(frame: &[u8], flows: &mut [Flow; 256], sums: &ChecksumCapabilities) -> Option<()> {
    let eth = EthernetFrame::new_checked(frame).ok()?;
    let (from, to, next, body) = match eth.ethertype() {
        EthernetProtocol::Ipv4 => {
            let ip = Ipv4Packet::new_checked(eth.payload()).ok()?;
            let head = Ipv4Repr::parse(&ip, sums).ok()?;
            (IpAddress::Ipv4(head.src_addr), IpAddress::Ipv4(head.dst_addr), head.next_header, ip.payload())
        }
        EthernetProtocol::Ipv6 => {
            let ip = Ipv6Packet::new_checked(eth.payload()).ok()?;
            let head = Ipv6Repr::parse(&ip).ok()?;
            (IpAddress::Ipv6(head.src_addr), IpAddress::Ipv6(head.dst_addr), head.next_header, ip.payload())
        }
        _ => return None,
    };
    let (port, size, last, flags) = match next {
        IpProtocol::Tcp => {
            let tcp = TcpPacket::new_checked(body).ok()?;
            let x = TcpRepr::parse(&tcp, &from, &to, sums).ok()?;
            (x.src_port, x.payload.len(), x.seq_number.0 as u32 ^ x.timestamp.map_or(0, |t| t.tsval), x.control.len() as u32 + tcp.window_len() as u32)
        }
        IpProtocol::Udp => {
            let udp = UdpPacket::new_checked(body).ok()?;
            let x = UdpRepr::parse(&udp, &from, &to, sums).ok()?;
            (x.src_port, udp.payload().len(), x.dst_port as u32, 1)
        }
        _ => return None,
    };
    let f = &mut flows[port as usize % 256];
    *f = Flow { packets: f.packets + 1, bytes: f.bytes + size as u32, last: f.last.rotate_left(5) ^ last, flags: f.flags.wrapping_add(flags) };
    Some(())
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_smoltcp_frames(c: &mut Capture) -> ([Flow; 256], usize) {
    let (mut flows, mut bad, sums) = ([Flow::default(); 256], 0, ChecksumCapabilities::default());
    for &(at, len) in &c.frames {
        bad += one(&c.bytes[at..at + len], &mut flows, &sums).is_none() as usize;
    }
    (flows, bad)
}

pub fn smoltcp_frames(name: &str) {
    drive(name, capture(), |_| (), work_smoltcp_frames, |_, (flows, bad)| {
        assert!((100..800).contains(bad), "{bad} bad frames");
        let mut sum = Sum::new();
        sum.add(*bad as u64);
        for f in flows {
            [f.packets, f.bytes, f.last, f.flags].iter().for_each(|&x| sum.add(x as u64));
        }
        sum.end()
    });
}
