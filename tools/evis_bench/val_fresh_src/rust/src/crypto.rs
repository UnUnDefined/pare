//! Elliptic curves over prime fields.
use crate::{Rng, Sum, drive};
use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::{AffineRepr, CurveGroup, VariableBaseMSM};
use ark_ff::{BigInteger, PrimeField};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
use p256::ecdsa::signature::hazmat::{PrehashSigner, PrehashVerifier};
use p256::ecdsa::{Signature, SigningKey, VerifyingKey};
use p256::elliptic_curve::point::AffineCoordinates;
use p256::{ProjectivePoint, Scalar};

pub struct Wallet {
    keys: Vec<(SigningKey, VerifyingKey, [u8; 32])>,
    secrets: Vec<(ProjectivePoint, Scalar)>,
}

fn wallet() -> Wallet {
    let mut r = Rng::new(0x0a11_ce09);
    let mut bytes = |high: u8| {
        let mut b: [u8; 32] = std::array::from_fn(|_| r.next() as u8);
        b[0] &= high;
        b
    };
    let keys = (0..6)
        .map(|_| {
            let key = SigningKey::from_slice(&bytes(0x7f)).unwrap();
            let public = *key.verifying_key();
            (key, public, bytes(0xff))
        })
        .collect();
    let mut scalar = || (0..4).fold(Scalar::ONE, |s, _| s * Scalar::from(u64::MAX) + Scalar::from(r.next()));
    let secrets = (0..8).map(|_| (ProjectivePoint::GENERATOR * scalar(), scalar())).collect();
    Wallet { keys, secrets }
}

/// Signatures, their checks, and secrets shared with somebody else's public key
#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_p256_ecdsa(w: &mut Wallet) -> (Vec<Signature>, Vec<bool>, Vec<p256::AffinePoint>) {
    let signed: Vec<Signature> = w.keys.iter().map(|(k, _, digest)| k.sign_prehash(digest).unwrap()).collect();
    let good = w.keys.iter().zip(&signed).map(|((_, k, digest), s)| k.verify_prehash(digest, s).is_ok()).collect();
    (signed, good, w.secrets.iter().map(|(p, s)| (*p * *s).to_affine()).collect())
}

pub fn p256_ecdsa(name: &str) {
    drive(name, wallet(), |_| (), work_p256_ecdsa, |_, (signed, good, shared)| {
        assert!(good.iter().all(|x| *x));
        let mut sum = Sum::new();
        signed.iter().for_each(|s| sum.bytes(&s.to_bytes()));
        shared.iter().for_each(|p| sum.bytes(&p.x()));
        sum.end()
    });
}

pub struct Prover {
    bases: Vec<G1Affine>,
    witness: Vec<Fr>,
    left: Vec<Fr>,
    right: Vec<Fr>,
}

fn number(r: &mut Rng) -> Fr {
    (0..4).fold(Fr::from(1u64), |s, _| s * Fr::from(u64::MAX) + Fr::from(r.next()))
}

/// As in a proof system: a third of the witness are bits and small numbers, the rest is anything
fn prover() -> Prover {
    let mut r = Rng::new(0x0a11_ce10);
    let bases: Vec<G1Projective> = (0..512).map(|_| G1Affine::generator() * number(&mut r)).collect();
    let witness = (0..512).map(|_| if r.below(3) == 0 { Fr::from(r.skewed(300) as u64) } else { number(&mut r) }).collect();
    let mut poly = || (0..1000).map(|_| number(&mut r)).collect();
    Prover { left: poly(), right: poly(), bases: G1Projective::normalize_batch(&bases), witness }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_ark_msm_ntt(p: &mut Prover) -> (G1Affine, Vec<Fr>) {
    let commitment = G1Projective::msm(&p.bases, &p.witness).unwrap();
    let domain = Radix2EvaluationDomain::<Fr>::new(2048).unwrap();
    let (mut a, b) = (domain.fft(&p.left), domain.fft(&p.right));
    a.iter_mut().zip(&b).for_each(|(x, y)| *x *= y);
    domain.ifft_in_place(&mut a);
    (commitment.into_affine(), a)
}

pub fn ark_msm_ntt(name: &str) {
    drive(name, prover(), |_| (), work_ark_msm_ntt, |_, (point, product)| {
        let mut sum = Sum::new();
        sum.bytes(&point.x.into_bigint().to_bytes_le());
        sum.bytes(&point.y.into_bigint().to_bytes_le());
        product.iter().for_each(|x| sum.bytes(&x.into_bigint().to_bytes_le()));
        sum.end()
    });
}
