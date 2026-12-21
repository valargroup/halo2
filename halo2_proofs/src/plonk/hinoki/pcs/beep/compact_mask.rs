//! Lane-aware witness masking for the compact BEEP profile.
//!
//! The public mixer adds a scaled pad to each data word. Its anchor holds
//! the same pad, so assigning a matching coefficient at the anchor preserves
//! the opening. The lane rule covers the tested Boolean fold schedules.
//! Joint hiding for the full Fiat–Shamir transcript remains an open argument.
//!
//! The mixer covers whole final-fold blocks. The final message sends one
//! combination of each block, and the row at the zero point opens the first
//! pad of every lane. A data word alone in its block would rest on a single
//! pad, so the words below the first data word in its block are mixed too.

#[cfg(not(hinoki_paged))]
use super::random_fields;
#[cfg(hinoki_paged)]
use super::{random_field, random_stream};
use super::{Hash, F};
use crate::plonk::hinoki::zeros;
use alloc::vec::Vec;

pub(super) const PAD_WORDS: usize = 2048;

pub(super) struct Layout {
    pub(super) active: usize,
    pub(super) words: usize,
    pub(super) final_lanes: usize,
}

impl Layout {
    /// Select distinct pads within each lane and exclude pads in that lane.
    /// Mixing starts at the block boundary at or below the first data word.
    #[cfg(not(hinoki_paged))]
    fn visit(&self, seed: &Hash, mut mix: impl FnMut(usize, usize, F)) -> Option<()> {
        let start = self.words.checked_sub(self.active)?;
        let first_block = start - start % self.final_lanes;
        if first_block < PAD_WORDS {
            return None;
        }
        let mut hash = blake3::Hasher::new_derive_key("Halo2 BEEP compact mixer v1");
        hash.update(seed);
        let mut stream = hash.finalize_xof();
        let mut available = Vec::with_capacity(PAD_WORDS);
        for lane in 0..self.final_lanes {
            available.clear();
            available.extend((0..PAD_WORDS).filter(|i| i % self.final_lanes != lane));
            let first = first_block + lane;
            for (i, pos) in (first..self.words).step_by(self.final_lanes).enumerate() {
                let remaining = available.len().checked_sub(i).filter(|&n| n > 0)?;
                let mut bytes = [0; 8];
                stream.fill(&mut bytes);
                let j = i + (u64::from_le_bytes(bytes) % remaining as u64) as usize;
                available.swap(i, j);
                let scale = loop {
                    let mut bytes = [0; size_of::<F>()];
                    stream.fill(&mut bytes);
                    let scale = F::from_bytes(bytes);
                    if scale != F::ZERO {
                        break scale;
                    }
                };
                mix(pos, available[i], scale);
            }
        }
        Some(())
    }

    /// The same walk on a paged device, with the same draws. Writing out every lane's pads as
    /// a list is 8 KB that the device's page cache has to hold beside the message while the
    /// draws swap entries of it at random.
    #[cfg(hinoki_paged)]
    fn visit(&self, seed: &Hash, mut mix: impl FnMut(usize, usize, F)) -> Option<()> {
        let start = self.words.checked_sub(self.active)?;
        let first_block = start - start % self.final_lanes;
        if first_block < PAD_WORDS {
            return None;
        }
        let mut hash = blake3::Hasher::new_derive_key("Halo2 BEEP compact mixer v1");
        hash.update(seed);
        let mut stream = hash.finalize_xof();
        // The pads a lane may still use are the ones outside it, in order, with the few
        // that a draw has moved listed in `moved`.
        let lanes = self.final_lanes;
        let mut moved: Vec<(usize, usize)> = Vec::new();
        for lane in 0..lanes {
            moved.clear();
            let own = if lane < PAD_WORDS {
                (PAD_WORDS - 1 - lane) / lanes + 1
            } else {
                0
            };
            let available = PAD_WORDS - own;
            // Entry `index` of the pads outside the lane, after the draws so far.
            let entry = |moved: &[(usize, usize)], index: usize| {
                moved.iter().find(|entry| entry.0 == index).map_or_else(
                    || {
                        let offset = index % (lanes - 1);
                        index / (lanes - 1) * lanes + offset + usize::from(offset >= lane)
                    },
                    |entry| entry.1,
                )
            };
            let first = first_block + lane;
            for (i, pos) in (first..self.words).step_by(lanes).enumerate() {
                let remaining = available.checked_sub(i).filter(|&n| n > 0)?;
                let mut bytes = [0; 8];
                stream.fill(&mut bytes);
                let j = i + (u64::from_le_bytes(bytes) % remaining as u64) as usize;
                // Swap entries `i` and `j`. No later draw reads entry `i`.
                let pad = entry(&moved, j);
                if j != i {
                    let displaced = entry(&moved, i);
                    match moved.iter_mut().find(|entry| entry.0 == j) {
                        Some(entry) => entry.1 = displaced,
                        None => moved.push((j, displaced)),
                    }
                }
                let scale = loop {
                    let mut bytes = [0; size_of::<F>()];
                    stream.fill(&mut bytes);
                    let scale = F::from_bytes(bytes);
                    if scale != F::ZERO {
                        break scale;
                    }
                };
                mix(pos, pad, scale);
            }
        }
        Some(())
    }

    #[cfg(not(hinoki_paged))]
    pub(super) fn mask(&self, words: &[F], seed: &Hash) -> Option<Vec<F>> {
        let (data, unused) = words.split_at_checked(self.active)?;
        if unused.iter().any(|&word| word != F::ZERO) {
            return None;
        }
        let mut message = random_fields(PAD_WORDS)?;
        message.resize(self.words, F::ZERO);
        let start = self.words - self.active;
        self.visit(seed, |pos, pad, scale| {
            // Words below `start` complete a block and hold no data.
            let word = pos.checked_sub(start).map_or(F::ZERO, |i| data[i]);
            message[pos] = word + scale * message[pad];
        })?;
        Some(message)
    }

    /// The same message on a paged device. The mixer picks pads at random from 32 KB of
    /// them, more than the device's page cache holds, so reading one back from the message
    /// is a page from the host nearly every time.
    #[cfg(hinoki_paged)]
    pub(super) fn mask(&self, words: &[F], seed: &Hash) -> Option<Vec<F>> {
        let (data, unused) = words.split_at_checked(self.active)?;
        if unused.iter().any(|&word| word != F::ZERO) {
            return None;
        }
        let mut pads = random_stream()?;
        let mut message = Vec::with_capacity(self.words);
        message.extend((0..PAD_WORDS).map(|_| random_field(&mut pads)));
        message.resize(self.words, F::ZERO);
        let start = self.words - self.active;
        self.visit(seed, |pos, pad, scale| {
            // Words below `start` complete a block and hold no data.
            let word = pos.checked_sub(start).map_or(F::ZERO, |i| data[i]);
            // The pad is drawn from its place in the stream again.
            pads.set_position((pad * size_of::<F>()) as u64);
            message[pos] = word + scale * random_field(&mut pads);
        })?;
        Some(message)
    }

    pub(super) fn extend_weights(&self, weights: &[F], seed: &Hash) -> Option<Vec<F>> {
        let (weights, unused) = weights.split_at_checked(self.active)?;
        if unused.iter().any(|&weight| weight != F::ZERO) {
            return None;
        }
        let start = self.words - self.active;
        let mut result = zeros(self.words);
        result[start..].copy_from_slice(weights);
        self.visit(seed, |pos, pad, scale| {
            if let Some(i) = pos.checked_sub(start) {
                result[pad] += scale * weights[i];
            }
        })?;
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plonk::hinoki::binary_field::dot;

    #[test]
    fn reweights_the_opening_and_assigns_distinct_unrevealed_pads() {
        let layout = Layout {
            active: 5500,
            words: 8192,
            final_lanes: 256,
        };
        let seed = [42; 32];
        let mut seen = vec![vec![false; PAD_WORDS]; layout.final_lanes];
        layout
            .visit(&seed, |pos, pad, scale| {
                let lane = pos % layout.final_lanes;
                assert_ne!(pad % layout.final_lanes, lane);
                assert_ne!(scale, F::ZERO);
                assert!(!core::mem::replace(&mut seen[lane][pad], true));
            })
            .unwrap();
        let values: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(72 + 891 * i as u128))
            .collect();
        let weights: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(33 + 19 * i as u128))
            .collect();
        let message = layout.mask(&values, &seed).unwrap();
        let physical = layout.extend_weights(&weights, &seed).unwrap();
        assert_eq!(dot(&physical, &message), dot(&weights, &values));
    }

    #[test]
    fn mixes_every_word_of_the_first_occupied_block() {
        // The first data word is the last word of its block.
        let layout = Layout {
            active: 5761,
            words: 8192,
            final_lanes: 128,
        };
        let start = layout.words - layout.active;
        let first_block = start - start % layout.final_lanes;
        assert_eq!(start, first_block + layout.final_lanes - 1);
        assert!(first_block > PAD_WORDS);

        let seed = [7; 32];
        let mut mixed = vec![false; layout.words];
        layout
            .visit(&seed, |pos, _, _| {
                assert!(!core::mem::replace(&mut mixed[pos], true));
            })
            .unwrap();
        for (pos, &mixed) in mixed.iter().enumerate() {
            assert_eq!(mixed, pos >= first_block);
        }

        let values: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(5 + 77 * i as u128))
            .collect();
        let weights: Vec<_> = (0..layout.active)
            .map(|i| F::from_bits(9 + 31 * i as u128))
            .collect();
        let message = layout.mask(&values, &seed).unwrap();
        let physical = layout.extend_weights(&weights, &seed).unwrap();
        // The added words hold a scaled pad and carry no opening weight.
        layout
            .visit(&seed, |pos, pad, scale| {
                if pos < start {
                    assert_eq!(message[pos], scale * message[pad]);
                    assert_eq!(physical[pos], F::ZERO);
                }
            })
            .unwrap();
        assert!(message[PAD_WORDS..first_block]
            .iter()
            .all(|&word| word == F::ZERO));
        assert_eq!(dot(&physical, &message), dot(&weights, &values));
    }
}
