//! Byte-pair encoding for the 32K llama2.c tokenizer.bin.
use std::{collections::HashMap, fs, io::Read, path::Path};

const BOS: usize = 1;

pub struct Tokenizer {
    pieces: Vec<String>,
    scores: Vec<f32>,
}

impl Tokenizer {
    pub fn load(path: &Path, vocab: usize) -> Self {
        let data = fs::read(path).expect("read tokenizer.bin");
        let mut input = data.as_slice();
        let mut word = [0; 4];
        input.read_exact(&mut word).unwrap();
        let max_len = u32::from_le_bytes(word) as usize;
        let mut pieces = Vec::with_capacity(vocab);
        let mut scores = Vec::with_capacity(vocab);
        for _ in 0..vocab {
            input.read_exact(&mut word).unwrap();
            scores.push(f32::from_le_bytes(word));
            input.read_exact(&mut word).unwrap();
            let len = u32::from_le_bytes(word) as usize;
            assert!(len <= max_len);
            let (token, rest) = input.split_at(len);
            pieces.push(std::str::from_utf8(token).unwrap().to_owned());
            input = rest;
        }
        assert!(input.is_empty(), "tokenizer vocabulary size mismatch");
        Self { pieces, scores }
    }

    pub fn encode(&self, prompt: &str) -> Vec<usize> {
        let lookup: HashMap<_, _> = self
            .pieces
            .iter()
            .enumerate()
            .map(|(id, s)| (s.as_str(), id))
            .collect();
        let mut ids = vec![BOS];
        if !prompt.is_empty() {
            ids.push(lookup[" "]);
        }
        for ch in prompt.chars() {
            let mut buf = [0; 4];
            let s: &str = ch.encode_utf8(&mut buf);
            if let Some(&id) = lookup.get(s) {
                ids.push(id);
            } else {
                ids.extend(s.bytes().map(|b| b as usize + 3));
            }
        }

        // As in run.c, merge one highest-scoring pair, keeping the first tie.
        loop {
            let mut best = None;
            let mut score = f32::NEG_INFINITY;
            for (i, pair) in ids.windows(2).enumerate() {
                let joined = format!("{}{}", self.pieces[pair[0]], self.pieces[pair[1]]);
                if let Some(&id) = lookup.get(joined.as_str()) {
                    if self.scores[id] > score {
                        score = self.scores[id];
                        best = Some((i, id));
                    }
                }
            }
            let Some((i, id)) = best else { return ids };
            ids[i] = id;
            ids.remove(i + 1);
        }
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        let mut after_bos = false;
        for &id in ids {
            match id {
                BOS => (),
                2 => bytes.extend_from_slice(b"</s>"),
                3..=258 => bytes.push((id - 3) as u8),
                _ => {
                    let mut piece = self.pieces[id].as_str();
                    if after_bos {
                        piece = piece.strip_prefix(' ').unwrap_or(piece);
                    }
                    bytes.extend_from_slice(piece.as_bytes());
                }
            }
            after_bos = id == BOS;
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
