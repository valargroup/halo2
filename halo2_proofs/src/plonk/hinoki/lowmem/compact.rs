//! The binary circuit kept as compressed chunks of its evaluation schedule.
//!
//! Each chunk is an independent zstd frame of steps in evaluation order. A
//! wire is predicted from the same position of the chunk's last step with the
//! same tag (gate, product gate or derivation), shifted by the change in the
//! step's slot and derived-wire counters. Bit slices of one word operation
//! then encode as repeated small residuals, which the frame compresses well.

use crate::plonk::hinoki::circuit::binary_circuit::word_additions::Bit;
#[cfg(feature = "device-key")]
use crate::plonk::hinoki::circuit::binary_circuit::{Affine, BinaryCircuit, Scheduled, Wire};
use alloc::{vec, vec::Vec};

/// Steps and wires per chunk. They bound the decoded chunk held during a
/// walk, except that a single larger step forms its own chunk.
#[cfg(feature = "device-key")]
const CHUNK_STEPS: usize = 1024;
#[cfg(feature = "device-key")]
const CHUNK_WIRES: usize = 16 * 1024;
/// Steps with more wires are coded by differences within the step, so the
/// predictor holds at most this many wires per tag.
const PREDICTED_WIRES: usize = 64;
/// Tag bit of a derived wire in a decoded wire list.
pub(in crate::plonk::hinoki) const DERIVED: u32 = 1 << 31;

const GATE: u8 = 1;
const PRODUCT_GATE: u8 = 2;
const DERIVATION: u8 = 3;
const ADDITION: u8 = 4;
/// The tags from [`GATE`] to [`DERIVATION`] predict their wires. Additions
/// code their bits against their output instead.
const PREDICTED_TAGS: usize = (DERIVATION - GATE + 1) as usize;

/// A form's constant bit and its range in [`Steps::wires`].
#[derive(Clone, Copy, Debug)]
pub(in crate::plonk::hinoki) struct Form {
    pub(in crate::plonk::hinoki) constant: bool,
    start: u32,
    len: u32,
}

/// One scheduled step of a decoded chunk.
#[derive(Clone, Copy, Debug)]
pub(in crate::plonk::hinoki) enum Step {
    Addition {
        output: u32,
        width: u32,
        carry_width: u32,
        operands: u32,
        start: u32,
    },
    Derived {
        index: u32,
        form: Form,
    },
    Gate {
        index: u32,
        output: u32,
        linear: Form,
        factors: Option<(u32, Form, Form)>,
    },
}

#[cfg(any(not(hinoki_paged), feature = "device-key"))]
/// The buffers one walk of the schedule reuses for each chunk it decodes.
#[derive(Default)]
struct Scratch {
    steps: Steps,
    raw: Vec<u8>,
    decoder: ruzstd::decoding::FrameDecoder,
}

/// A decoded chunk.
#[derive(Default)]
pub(in crate::plonk::hinoki) struct Steps {
    pub(in crate::plonk::hinoki) steps: Vec<Step>,
    wires: Vec<u32>,
    bits: Vec<Bit>,
}

impl Steps {
    /// Wires of `form`, with [`DERIVED`] marking derived wires.
    pub(in crate::plonk::hinoki) fn wires(&self, form: Form) -> &[u32] {
        &self.wires[form.start as usize..][..form.len as usize]
    }

    fn clear(&mut self) {
        self.steps.clear();
        self.wires.clear();
        self.bits.clear();
    }
}

#[derive(Clone)]
#[cfg_attr(
    any(feature = "device-key", feature = "device-prover"),
    derive(serde::Serialize, serde::Deserialize)
)]
struct Chunk {
    frame: Vec<u8>,
    raw: u32,
    gate: u32,
    product: u32,
    derived: u32,
    last_output: u32,
}

/// The binary circuit of a device key. See the module documentation.
#[derive(Clone)]
#[cfg_attr(
    any(feature = "device-key", feature = "device-prover"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(in crate::plonk::hinoki) struct CompactBinary {
    chunks: Vec<Chunk>,
    pub(in crate::plonk::hinoki) bits: usize,
    pub(in crate::plonk::hinoki) gates: usize,
    pub(in crate::plonk::hinoki) products: usize,
    pub(in crate::plonk::hinoki) derived: usize,
    inputs: Vec<u32>,
    // Gate index deltas of the product gates, as varints.
    product_gates: Vec<u8>,
    /// The most keys a reverse walk's [`super::LiveMap`] holds at once, which
    /// sizes its table.
    pub(in crate::plonk::hinoki) live_peak: usize,
}

impl core::fmt::Debug for CompactBinary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompactBinary")
            .field("chunks", &self.chunks.len())
            .field("bytes", &self.heap_bytes())
            .finish_non_exhaustive()
    }
}

// A paged device's walks read the schedule as a stream of whole steps that the host expanded
// beforehand (see `CompactBinary::expand`), and hold one step at a time. Decoding a chunk needs
// 40 to 100 KB for its steps and wires, which a device that pages its memory out would write
// to its host and read back for each of the three walks.
//
// The stream is a sequence of records, each led by a varint whose low bits say what it is:
//
// - A gate, a product gate or a derivation: the low two bits are the step's tag less one, and
//   the rest is its first form's constant bit and then its length. The form's wires follow. A
//   product gate has two more forms, each a varint of its length and constant bit, then wires.
// - An addition (low three bits 3): its output, width, carry width and operand count, then its
//   bits as runs. A run's varint holds whether it is of slots, a constant's value or whether
//   the slots are inverted, and from the third bit its length. A run of slots then gives the
//   distance of its first slot below the output, and each next bit is the next slot.
// - A repeat (low three bits 7): the fourth bit is the period less one, and the rest a count.
//   Each of the next `count` steps has the wires of the step `period` back among those that
//   were not additions, at the same distances from its own counters.
//
// A slot wire is its distance below the step's reference: a gate's output, or for a derivation
// the last slot written. A derived wire is its distance below the count of derived wires so
// far. No step carries its counters: gates, products and derived wires are numbered in order,
// and a gate writes the slot after the last one written. Where a gate writes another slot, an
// addition of no bits comes before it with that slot as its output.

/// Bytes of a step stream held at a time, one read from the host.
#[cfg(hinoki_paged)]
const STREAM_BUFFER: usize = 240;
/// The low bits of a repeat record.
#[cfg(any(hinoki_paged, feature = "device-key"))]
const REPEAT: u64 = 7;

/// A step a repeat can copy: its tag, forms and wires, and the reference and derived count its
/// wires were read against.
#[cfg(hinoki_paged)]
#[derive(Default)]
struct Recent {
    tag: u8,
    forms: [(bool, u32); 3],
    wires: Vec<u32>,
    reference: u32,
    base: u32,
}

/// A step stream from the host, read in order.
#[cfg(hinoki_paged)]
struct StepStream {
    offset: usize,
    len: usize,
    /// The device's `read_steps`.
    read: fn(usize, &mut [u8]),
    buffer: Vec<u8>,
    at: usize,
    gate: u32,
    product: u32,
    derived: u32,
    last_output: u32,
    /// The last two steps that were not additions, the later one first.
    recent: [Recent; 2],
    /// Steps left in a repeat, and whether its period is two.
    repeat: u64,
    alternate: bool,
}

#[cfg(hinoki_paged)]
impl StepStream {
    /// The stream of the schedule the device's host holds, from its first step.
    fn new() -> Self {
        let device = super::paged();
        Self {
            offset: 0,
            len: (device.steps_len)(),
            read: device.read_steps,
            buffer: Vec::with_capacity(STREAM_BUFFER),
            at: 0,
            gate: 0,
            product: 0,
            derived: 0,
            last_output: 0,
            recent: Default::default(),
            repeat: 0,
            alternate: false,
        }
    }

    /// The stream's next byte, from the host when the buffer is used up.
    fn byte(&mut self) -> u8 {
        if self.at == self.buffer.len() {
            let len = STREAM_BUFFER.min(self.len - self.offset);
            self.buffer.resize(len, 0);
            (self.read)(self.offset, &mut self.buffer);
            self.offset += len;
            self.at = 0;
        }
        self.at += 1;
        self.buffer[self.at - 1]
    }

    /// The stream's next varint: seven bits a byte, the low ones first.
    fn varint(&mut self) -> u64 {
        let mut value = 0;
        let mut shift = 0;
        loop {
            let byte = self.byte();
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return value;
            }
            shift += 7;
        }
    }

    /// An addition, after its record's first varint, with its bits in `steps`.
    fn addition(&mut self, steps: &mut Steps) -> Step {
        let [output, width, carry_width, operands] = [(); 4].map(|()| self.varint() as u32);
        let mut left = width * operands;
        while left != 0 {
            let run = self.varint();
            let len = (run >> 2) as u32;
            if run & 1 == 0 {
                steps
                    .bits
                    .extend((0..len).map(|_| Bit::Constant(run & 2 != 0)));
            } else {
                let first = (i64::from(output) - unzigzag(self.varint())) as u32;
                steps.bits.extend((0..len).map(|i| Bit::Witness {
                    slot: first + i,
                    inverted: run & 2 != 0,
                }));
            }
            left -= len;
        }
        self.last_output = output + width + carry_width - 1;
        Step::Addition {
            output,
            width,
            carry_width,
            operands,
            start: 0,
        }
    }

    /// The next step, decoded into `steps` alone, or `None` at the end of the stream.
    fn next(&mut self, steps: &mut Steps) -> Option<Step> {
        steps.clear();
        let mut head = 0;
        if self.repeat == 0 {
            if self.at == self.buffer.len() && self.offset == self.len {
                return None;
            }
            head = self.varint();
            if head & 7 == u64::from(ADDITION - 1) {
                return match self.addition(steps) {
                    // The writer's note of where the next gate's slot is.
                    Step::Addition { width: 0, .. } => self.next(steps),
                    addition => Some(addition),
                };
            }
            if head & 7 == REPEAT {
                self.alternate = head & 8 != 0;
                self.repeat = head >> 4;
            } else {
                self.recent.swap(0, 1);
                self.recent[0].tag = (head & 3) as u8 + 1;
            }
        }
        let repeated = self.repeat != 0;
        if repeated {
            self.repeat -= 1;
            if self.alternate {
                self.recent.swap(0, 1);
            }
        }
        let tag = self.recent[0].tag;
        let reference = self.last_output + u32::from(tag != DERIVATION);
        let base = self.derived;
        let mut step = core::mem::take(&mut self.recent[0]);
        if repeated {
            let moved = [
                reference.wrapping_sub(step.reference),
                base.wrapping_sub(step.base),
            ];
            for wire in &mut step.wires {
                *wire = wire.wrapping_add(moved[(*wire >> 31) as usize]);
            }
        } else {
            step.wires.clear();
            let mut header = head >> 2;
            for form in 0..if tag == PRODUCT_GATE { 3 } else { 1 } {
                if form != 0 {
                    header = self.varint();
                }
                step.forms[form] = (header & 1 != 0, (header >> 1) as u32);
                for _ in 0..header >> 1 {
                    let value = self.varint();
                    step.wires.push(if value & 1 != 0 {
                        (base - 1 - (value >> 1) as u32) | DERIVED
                    } else {
                        (i64::from(reference) - unzigzag(value >> 1)) as u32
                    });
                }
            }
        }
        step.reference = reference;
        step.base = base;
        steps.wires.extend_from_slice(&step.wires);
        let mut start = 0;
        let forms = step.forms.map(|(constant, len)| {
            start += len;
            Form {
                constant,
                start: start - len,
                len,
            }
        });
        self.recent[0] = step;
        Some(if tag == DERIVATION {
            self.derived += 1;
            Step::Derived {
                index: base,
                form: forms[0],
            }
        } else {
            self.gate += 1;
            self.last_output = reference;
            let factors = (tag == PRODUCT_GATE).then(|| {
                self.product += 1;
                (self.product - 1, forms[1], forms[2])
            });
            Step::Gate {
                index: self.gate - 1,
                output: reference,
                linear: forms[0],
                factors,
            }
        })
    }
}

/// Writes the stream a paged build's `StepStream` reads, a step at a time.
#[cfg(feature = "device-key")]
#[derive(Default)]
struct StepWriter {
    out: Vec<u8>,
    gate: u32,
    product: u32,
    derived: u32,
    last_output: u32,
    /// The records of the last two steps that were not additions, the later one first.
    recent: [Vec<u8>; 2],
    /// A repeat not written yet: its count, and whether its period is two.
    repeat: u64,
    alternate: bool,
}

#[cfg(feature = "device-key")]
impl StepWriter {
    /// Writes the repeat that is waiting, if there is one.
    fn flush(&mut self) {
        if self.repeat != 0 {
            varint(
                &mut self.out,
                REPEAT | u64::from(self.alternate) << 3 | self.repeat << 4,
            );
            self.repeat = 0;
        }
    }

    /// Appends a form to `record`: its length and constant, shifted over `tag` if it is the
    /// step's first, then its wires.
    fn form(
        &self,
        record: &mut Vec<u8>,
        steps: &Steps,
        reference: u32,
        form: Form,
        tag: Option<u8>,
    ) {
        let header = u64::from(form.len) << 1 | u64::from(form.constant);
        varint(
            record,
            tag.map_or(header, |tag| header << 2 | u64::from(tag - 1)),
        );
        for &wire in steps.wires(form) {
            if wire & DERIVED != 0 {
                varint(
                    record,
                    u64::from(self.derived - 1 - (wire & !DERIVED)) << 1 | 1,
                );
            } else {
                varint(record, zigzag(i64::from(reference) - i64::from(wire)) << 1);
            }
        }
    }

    /// Writes a step. The counters a step no longer carries have to run as the reader assumes.
    fn step(&mut self, steps: &Steps, step: Step) {
        let mut record = Vec::new();
        match step {
            Step::Addition {
                output,
                width,
                carry_width,
                operands,
                start,
            } => {
                self.flush();
                for value in [
                    u32::from(ADDITION - 1),
                    output,
                    width,
                    carry_width,
                    operands,
                ] {
                    varint(&mut self.out, value.into());
                }
                let bits = &steps.bits[start as usize..][..(width * operands) as usize];
                let continues = |pair: &[Bit]| match (pair[0], pair[1]) {
                    (Bit::Constant(a), Bit::Constant(b)) => a == b,
                    (
                        Bit::Witness {
                            slot: a,
                            inverted: x,
                        },
                        Bit::Witness {
                            slot: b,
                            inverted: y,
                        },
                    ) => a + 1 == b && x == y,
                    _ => false,
                };
                for run in bits.chunk_by(|&a, &b| continues(&[a, b])) {
                    let len = (run.len() as u64) << 2;
                    match run[0] {
                        Bit::Constant(value) => varint(&mut self.out, len | u64::from(value) << 1),
                        Bit::Witness { slot, inverted } => {
                            varint(&mut self.out, len | u64::from(inverted) << 1 | 1);
                            varint(&mut self.out, zigzag(i64::from(output) - i64::from(slot)));
                        }
                    }
                }
                self.last_output = output + width + carry_width - 1;
                return;
            }
            Step::Derived { index, form } => {
                assert_eq!(index, self.derived, "derived wires are numbered in order");
                self.form(&mut record, steps, self.last_output, form, Some(DERIVATION));
                self.derived += 1;
            }
            Step::Gate {
                index,
                output,
                linear,
                factors,
            } => {
                assert_eq!(index, self.gate, "gates are numbered in order");
                if output != self.last_output + 1 {
                    // An addition of no bits, which only says where the next slot is.
                    self.flush();
                    for value in [u32::from(ADDITION - 1), output, 0, 0, 0] {
                        varint(&mut self.out, value.into());
                    }
                    self.last_output = output - 1;
                }
                let tag = if factors.is_some() {
                    PRODUCT_GATE
                } else {
                    GATE
                };
                self.form(&mut record, steps, output, linear, Some(tag));
                if let Some((product, left, right)) = factors {
                    assert_eq!(product, self.product, "products are numbered in order");
                    self.form(&mut record, steps, output, left, None);
                    self.form(&mut record, steps, output, right, None);
                    self.product += 1;
                }
                self.gate += 1;
                self.last_output = output;
            }
        }
        if self.repeat != 0 && self.recent[usize::from(self.alternate)] != record {
            self.flush();
        }
        if self.repeat == 0 {
            match self.recent.iter().position(|recent| *recent == record) {
                Some(which) => self.alternate = which == 1,
                None => {
                    self.out.extend(&record);
                    self.recent.swap(0, 1);
                    self.recent[0] = record;
                    return;
                }
            }
        }
        self.repeat += 1;
        if self.alternate {
            self.recent.swap(0, 1);
        }
    }
}

#[cfg(feature = "device-key")]
fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

#[cfg(feature = "device-key")]
fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn unzigzag(value: u64) -> i64 {
    (value >> 1) as i64 ^ -((value & 1) as i64)
}

/// Reads bytes four at a time, since on the device a load from PSRAM costs the same whatever
/// its width.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    word: u32,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            at: 0,
            word: 0,
        }
    }

    fn byte(&mut self) -> u8 {
        if self.at % 4 == 0 {
            let mut word = [0; 4];
            match self.bytes.get(self.at..self.at + 4) {
                Some(bytes) => word.copy_from_slice(bytes),
                None => {
                    let tail = &self.bytes[self.at..];
                    word[..tail.len()].copy_from_slice(tail);
                }
            }
            self.word = u32::from_le_bytes(word);
        }
        let byte = (self.word >> (8 * (self.at % 4))) as u8;
        self.at += 1;
        byte
    }

    fn varint(&mut self) -> u64 {
        let mut value = 0;
        let mut shift = 0;
        loop {
            let byte = self.byte();
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return value;
            }
            shift += 7;
        }
    }
}

/// The last step of a tag: its slot and derived references, and where its wires start in the
/// chunk's wire list and how many there are.
#[derive(Clone, Copy)]
struct Previous {
    slot: u32,
    derived: u32,
    start: u32,
    len: u32,
}

/// The predictor state shared by the encoder and decoder of one chunk.
#[derive(Default)]
struct Predictor {
    // The last step of each tag, at `tag - GATE`.
    previous: [Option<Previous>; PREDICTED_TAGS],
}

impl Predictor {
    /// Predict wire `i` of a step from `previous`, the last step of its tag, whose wires are in
    /// `chunk`, when that step's wire `i` has the same kind.
    fn predict(
        previous: Option<Previous>,
        chunk: &[u32],
        references: [u32; 2],
        i: usize,
        kind: u32,
    ) -> Option<i64> {
        let previous = previous.filter(|previous| i < previous.len as usize)?;
        let wire = chunk[previous.start as usize + i];
        (wire & DERIVED == kind).then(|| {
            let shift = if kind == 0 {
                i64::from(references[0]) - i64::from(previous.slot)
            } else {
                i64::from(references[1]) - i64::from(previous.derived)
            };
            i64::from(wire & !DERIVED) + shift
        })
    }

    /// Record the `len` wires at `start` of the chunk's wire list as the last step of `tag`.
    fn remember(&mut self, tag: u8, references: [u32; 2], start: usize, len: usize) {
        let previous = Previous {
            slot: references[0],
            derived: references[1],
            start: start as u32,
            len: len as u32,
        };
        self.previous[usize::from(tag - GATE)] = Some(previous);
    }

    /// Encode the wires of `chunk` from `start`, the step just added to the chunk's wire list.
    #[cfg(feature = "device-key")]
    fn encode(
        &mut self,
        out: &mut Vec<u8>,
        tag: u8,
        references: [u32; 2],
        chunk: &[u32],
        start: usize,
    ) {
        let wires = &chunk[start..];
        if wires.len() > PREDICTED_WIRES {
            let mut previous = references.map(i64::from);
            for &wire in wires {
                let kind = usize::from(wire & DERIVED != 0);
                let value = i64::from(wire & !DERIVED);
                varint(out, zigzag(value - previous[kind]) << 1 | kind as u64);
                previous[kind] = value;
            }
            return;
        }
        let previous = self.previous[usize::from(tag - GATE)];
        for (i, &wire) in wires.iter().enumerate() {
            let kind = wire & DERIVED;
            let kind_bit = u64::from(kind != 0) << 1;
            let value = i64::from(wire & !DERIVED);
            let code = match Self::predict(previous, chunk, references, i, kind) {
                Some(predicted) => zigzag(value - predicted) << 2 | kind_bit,
                None => {
                    let base = references[usize::from(kind != 0)];
                    zigzag(i64::from(base) - value) << 2 | kind_bit | 1
                }
            };
            varint(out, code);
        }
        self.remember(tag, references, start, wires.len());
    }

    /// Decode a step of `len` wires onto the chunk's wire list `wires`.
    fn decode(
        &mut self,
        reader: &mut Reader<'_>,
        tag: u8,
        references: [u32; 2],
        len: usize,
        wires: &mut Vec<u32>,
    ) {
        if len > PREDICTED_WIRES {
            let mut previous = references.map(i64::from);
            for _ in 0..len {
                let code = reader.varint();
                let kind = (code & 1) as usize;
                previous[kind] += unzigzag(code >> 1);
                wires.push(previous[kind] as u32 | if kind == 1 { DERIVED } else { 0 });
            }
            return;
        }
        let start = wires.len();
        let previous = self.previous[usize::from(tag - GATE)];
        for i in 0..len {
            let code = reader.varint();
            let kind = if code & 2 != 0 { DERIVED } else { 0 };
            let residual = unzigzag(code >> 2);
            let value = if code & 1 == 0 {
                Self::predict(previous, wires, references, i, kind)
                    .expect("encoded against a previous step")
                    + residual
            } else {
                i64::from(references[usize::from(kind != 0)]) - residual
            };
            wires.push(value as u32 | kind);
        }
        self.remember(tag, references, start, len);
    }
}

#[cfg(feature = "device-key")]
#[derive(Default)]
struct Encoder {
    chunks: Vec<Chunk>,
    out: Vec<u8>,
    predictor: Predictor,
    steps: usize,
    // The chunk's wire list, which the predictor refers to.
    wires: Vec<u32>,
    gate: u32,
    product: u32,
    derived: u32,
    last_output: u32,
    start: (u32, u32, u32, u32),
}

#[cfg(feature = "device-key")]
impl Encoder {
    fn flush(&mut self) {
        let mut frame = zstd::bulk::compress(&self.out, 19).expect("zstd compression");
        frame.shrink_to_fit();
        let (gate, product, derived, last_output) = self.start;
        self.chunks.push(Chunk {
            frame,
            raw: self.out.len() as u32,
            gate,
            product,
            derived,
            last_output,
        });
        self.out.clear();
        self.predictor = Predictor::default();
        self.steps = 0;
        self.wires.clear();
        self.start = (self.gate, self.product, self.derived, self.last_output);
    }

    fn forms(circuit: &BinaryCircuit, forms: &[&Affine], wires: &mut Vec<u32>, out: &mut Vec<u8>) {
        for form in forms {
            let start = wires.len();
            circuit.fold_wires(form, (), |(), wire| {
                wires.push(match wire {
                    Wire::Witness(slot) => slot,
                    Wire::Derived(index) => index | DERIVED,
                })
            });
            let header = ((wires.len() - start) as u32) << 1 | u32::from(form.constant());
            varint(out, u64::from(header));
        }
    }

    fn step(&mut self, circuit: &BinaryCircuit, step: Scheduled<'_>) {
        let count = match &step {
            Scheduled::Addition(_) => 0,
            Scheduled::Derived { affine, .. } => circuit.wires(affine).len(),
            Scheduled::Gate { gate, factors, .. } => {
                circuit.wires(&gate.linear).len()
                    + factors.map_or(0, |(_, [l, r])| {
                        circuit.wires(l).len() + circuit.wires(r).len()
                    })
            }
        };
        if self.steps == CHUNK_STEPS || (self.steps > 0 && self.wires.len() + count > CHUNK_WIRES) {
            self.flush();
        }
        self.steps += 1;
        let start = self.wires.len();
        match step {
            Scheduled::Addition(addition) => {
                self.out.push(ADDITION);
                varint(
                    &mut self.out,
                    zigzag(i64::from(addition.output) - i64::from(self.last_output)),
                );
                varint(&mut self.out, addition.width as u64);
                varint(&mut self.out, addition.carry_width as u64);
                varint(&mut self.out, addition.inputs().count() as u64);
                for input in addition.inputs() {
                    for bit in input {
                        match *bit {
                            Bit::Constant(value) => varint(&mut self.out, u64::from(value)),
                            Bit::Witness { slot, inverted } => {
                                let delta = zigzag(i64::from(addition.output) - i64::from(slot));
                                varint(&mut self.out, 2 + (delta << 1 | u64::from(inverted)))
                            }
                        }
                    }
                }
                self.last_output =
                    addition.output + (addition.width + addition.carry_width) as u32 - 1;
            }
            Scheduled::Derived { index, affine } => {
                assert_eq!(index as u32, self.derived);
                self.out.push(DERIVATION);
                Self::forms(circuit, &[affine], &mut self.wires, &mut self.out);
                let references = [self.last_output, self.derived];
                self.predictor
                    .encode(&mut self.out, DERIVATION, references, &self.wires, start);
                self.derived += 1;
            }
            Scheduled::Gate {
                index,
                gate,
                factors,
            } => {
                assert_eq!(index as u32, self.gate);
                let tag = if factors.is_some() {
                    PRODUCT_GATE
                } else {
                    GATE
                };
                self.out.push(tag);
                varint(
                    &mut self.out,
                    zigzag(i64::from(gate.output) - i64::from(self.last_output)),
                );
                let mut forms = vec![&gate.linear];
                if let Some((_, [left, right])) = factors {
                    forms.extend([left, right]);
                }
                Self::forms(circuit, &forms, &mut self.wires, &mut self.out);
                let references = [gate.output, self.derived];
                self.predictor
                    .encode(&mut self.out, tag, references, &self.wires, start);
                self.last_output = gate.output;
                self.gate += 1;
                self.product += u32::from(factors.is_some());
            }
        }
    }
}

impl CompactBinary {
    /// Compress the schedule of `circuit`.
    #[cfg(feature = "device-key")]
    pub(in crate::plonk::hinoki) fn new(circuit: &BinaryCircuit) -> Self {
        let mut encoder = Encoder::default();
        let mut product_gates = Vec::new();
        let mut last_product_gate = 0;
        circuit.walk_forward(|step| {
            if let Scheduled::Gate {
                index,
                factors: Some(_),
                ..
            } = step
            {
                varint(&mut product_gates, (index - last_product_gate) as u64);
                last_product_gate = index;
            }
            encoder.step(circuit, step);
        });
        encoder.flush();
        product_gates.shrink_to_fit();
        let mut compact = Self {
            chunks: encoder.chunks,
            bits: circuit.bits,
            gates: encoder.gate as usize,
            products: encoder.product as usize,
            derived: encoder.derived as usize,
            inputs: circuit.inputs.clone(),
            product_gates,
            live_peak: 0,
        };
        // Replay the takes and adds of the projection's reverse walk on the
        // keys alone. The walk adds a derived wire's form only when the wire
        // has a weight, so adding it whenever the wire is live bounds the peak.
        let mut live = std::collections::HashSet::<u32>::new();
        let mut peak = 0;
        compact.for_each_backward(|steps, step| {
            match step {
                Step::Gate {
                    output,
                    linear,
                    factors,
                    ..
                } => {
                    live.remove(&output);
                    live.extend(steps.wires(linear));
                    if let Some((_, left, right)) = factors {
                        live.extend(steps.wires(left).iter().chain(steps.wires(right)));
                    }
                }
                Step::Derived { index, form } => {
                    if live.remove(&(index | DERIVED)) {
                        live.extend(steps.wires(form));
                    }
                }
                Step::Addition {
                    output,
                    width,
                    carry_width,
                    ..
                } => {
                    for slot in output..output + width + carry_width {
                        live.remove(&slot);
                    }
                }
            }
            peak = peak.max(live.len());
        });
        compact.live_peak = peak;
        compact
    }

    /// Bytes held on the heap.
    pub(in crate::plonk::hinoki) fn heap_bytes(&self) -> usize {
        self.chunks
            .iter()
            .map(|c| c.frame.capacity())
            .sum::<usize>()
            + self.chunks.capacity() * size_of::<Chunk>()
            + self.inputs.capacity() * 4
            + self.product_gates.capacity()
    }

    /// Moves the schedule's zstd frames out, as the frame count, each frame's
    /// length and the frames, all lengths little-endian `u32`, leaving the
    /// chunks without frames. See [`super::DeviceKey::into_bytes_and_frames`].
    #[cfg(feature = "device-key")]
    pub(in crate::plonk::hinoki) fn take_frames(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(
            &u32::try_from(self.chunks.len())
                .expect("chunk count fits u32")
                .to_le_bytes(),
        );
        for chunk in &self.chunks {
            out.extend_from_slice(
                &u32::try_from(chunk.frame.len())
                    .expect("frame fits u32")
                    .to_le_bytes(),
            );
        }
        for chunk in &mut self.chunks {
            out.extend_from_slice(&core::mem::take(&mut chunk.frame));
        }
        out
    }

    /// Puts back the frames [`CompactBinary::take_frames`] moved out. Returns
    /// `None` when they are not laid out as this schedule's.
    #[cfg(feature = "device-key")]
    pub(in crate::plonk::hinoki) fn restore_frames(&mut self, frames: &[u8]) -> Option<()> {
        let word = |at: usize| {
            let bytes = frames.get(4 * at..4 * at + 4)?;
            Some(u32::from_le_bytes(bytes.try_into().ok()?) as usize)
        };
        if word(0)? != self.chunks.len() {
            return None;
        }
        let mut rest = frames.get(4 + 4 * self.chunks.len()..)?;
        for (index, chunk) in self.chunks.iter_mut().enumerate() {
            let len = word(1 + index)?;
            chunk.frame = rest.get(..len)?.to_vec();
            rest = &rest[len..];
        }
        rest.is_empty().then_some(())
    }

    /// Gate indices of the product gates, in order.
    pub(in crate::plonk::hinoki) fn product_gates(&self) -> impl Iterator<Item = usize> + '_ {
        let mut reader = Reader::new(&self.product_gates);
        let mut gate = 0;
        (0..self.products).map(move |_| {
            gate += reader.varint() as usize;
            gate
        })
    }

    #[cfg(any(not(hinoki_paged), feature = "device-key"))]
    fn decode(&self, index: usize, scratch: &mut Scratch) {
        let chunk = &self.chunks[index];
        let len = chunk.raw as usize;
        // Decoding overwrites the buffer, so it is zeroed only when it grows.
        if scratch.raw.len() < len {
            scratch.raw.resize(len, 0);
        }
        let mut decode = |frame: &[u8]| {
            scratch
                .decoder
                .decode_all(frame, &mut scratch.raw[..len])
                .expect("the key's own zstd frame decodes")
        };
        // A device may keep the frames apart from the key, so they can
        // leave memory while the prover isn't walking the schedule.
        #[cfg(feature = "device-prover")]
        let written = match super::device() {
            Some(device) if chunk.frame.is_empty() => {
                let mut written = None;
                (device.schedule_frame)(index, &mut |frame| written = Some(decode(frame)));
                written.expect("the device lends the frame")
            }
            _ => decode(&chunk.frame),
        };
        #[cfg(not(feature = "device-prover"))]
        let written = decode(&chunk.frame);
        assert_eq!(written, len);
        let raw = &scratch.raw[..len];
        let steps = &mut scratch.steps;
        steps.clear();
        let mut reader = Reader::new(raw);
        let mut predictor = Predictor::default();
        let (mut gate, mut product, mut derived, mut last_output) =
            (chunk.gate, chunk.product, chunk.derived, chunk.last_output);
        let forms = |reader: &mut Reader<'_>, count: usize| {
            let mut headers = [(false, 0u32); 3];
            for header in &mut headers[..count] {
                let value = reader.varint() as u32;
                *header = (value & 1 != 0, value >> 1);
            }
            headers
        };
        while reader.at < raw.len() {
            match reader.byte() {
                ADDITION => {
                    let output = (i64::from(last_output) + unzigzag(reader.varint())) as u32;
                    let width = reader.varint() as u32;
                    let carry_width = reader.varint() as u32;
                    let operands = reader.varint() as u32;
                    let start = steps.bits.len() as u32;
                    for _ in 0..width * operands {
                        let value = reader.varint();
                        steps.bits.push(if value < 2 {
                            Bit::Constant(value == 1)
                        } else {
                            Bit::Witness {
                                slot: (i64::from(output) - unzigzag((value - 2) >> 1)) as u32,
                                inverted: (value - 2) & 1 != 0,
                            }
                        });
                    }
                    steps.steps.push(Step::Addition {
                        output,
                        width,
                        carry_width,
                        operands,
                        start,
                    });
                    last_output = output + width + carry_width - 1;
                }
                DERIVATION => {
                    let [(constant, len), ..] = forms(&mut reader, 1);
                    let start = steps.wires.len() as u32;
                    predictor.decode(
                        &mut reader,
                        DERIVATION,
                        [last_output, derived],
                        len as usize,
                        &mut steps.wires,
                    );
                    steps.steps.push(Step::Derived {
                        index: derived,
                        form: Form {
                            constant,
                            start,
                            len,
                        },
                    });
                    derived += 1;
                }
                tag @ (GATE | PRODUCT_GATE) => {
                    let output = (i64::from(last_output) + unzigzag(reader.varint())) as u32;
                    let count = if tag == PRODUCT_GATE { 3 } else { 1 };
                    let headers = forms(&mut reader, count);
                    let total: u32 = headers[..count].iter().map(|&(_, len)| len).sum();
                    let mut start = steps.wires.len() as u32;
                    predictor.decode(
                        &mut reader,
                        tag,
                        [output, derived],
                        total as usize,
                        &mut steps.wires,
                    );
                    let mut form = |(constant, len): (bool, u32)| {
                        let form = Form {
                            constant,
                            start,
                            len,
                        };
                        start += len;
                        form
                    };
                    let linear = form(headers[0]);
                    let factors = (tag == PRODUCT_GATE).then(|| {
                        let left = form(headers[1]);
                        let right = form(headers[2]);
                        product += 1;
                        (product - 1, left, right)
                    });
                    steps.steps.push(Step::Gate {
                        index: gate,
                        output,
                        linear,
                        factors,
                    });
                    last_output = output;
                    gate += 1;
                }
                tag => unreachable!("unknown step tag {tag}"),
            }
        }
    }

    /// The schedule as the stream a paged device's walks read: every step in
    /// evaluation order.
    #[cfg(feature = "device-key")]
    pub(in crate::plonk::hinoki) fn expand(&self) -> Vec<u8> {
        let mut scratch = Scratch::default();
        let mut writer = StepWriter::default();
        for chunk in 0..self.chunks.len() {
            self.decode(chunk, &mut scratch);
            for &step in &scratch.steps.steps {
                writer.step(&scratch.steps, step);
            }
        }
        writer.flush();
        writer.out
    }

    /// Visit every step in evaluation order.
    #[cfg(not(hinoki_paged))]
    pub(in crate::plonk::hinoki) fn for_each_forward(&self, mut visit: impl FnMut(&Steps, Step)) {
        let mut scratch = Scratch::default();
        for chunk in 0..self.chunks.len() {
            self.decode(chunk, &mut scratch);
            for &step in &scratch.steps.steps {
                visit(&scratch.steps, step);
            }
        }
    }

    /// Visit every step in reverse evaluation order.
    #[cfg(any(not(hinoki_paged), feature = "device-key"))]
    pub(in crate::plonk::hinoki) fn for_each_backward(&self, mut visit: impl FnMut(&Steps, Step)) {
        let mut scratch = Scratch::default();
        for chunk in (0..self.chunks.len()).rev() {
            self.decode(chunk, &mut scratch);
            for &step in scratch.steps.steps.iter().rev() {
                visit(&scratch.steps, step);
            }
        }
    }

    /// Visit every step in evaluation order, from the host's step stream: see
    /// [`StepStream`].
    #[cfg(hinoki_paged)]
    pub(in crate::plonk::hinoki) fn for_each_forward(&self, mut visit: impl FnMut(&Steps, Step)) {
        let mut stream = StepStream::new();
        let mut steps = Steps::default();
        while let Some(step) = stream.next(&mut steps) {
            visit(&steps, step);
        }
    }

    /// `BinaryCircuit::evaluate_recording_products` from the compressed schedule.
    pub(in crate::plonk::hinoki) fn evaluate_recording_products(
        &self,
        values: &[bool],
        mut record: impl FnMut([bool; 2]),
    ) -> Result<Vec<bool>, &'static str> {
        if values.len() != self.inputs.len() {
            return Err("binary input length mismatch");
        }
        let mut bits = vec![false; self.bits];
        let mut derived = vec![false; self.derived];
        for (&slot, &value) in self.inputs.iter().zip(values) {
            bits[slot as usize] = value;
        }
        let read = |bits: &[bool], derived: &[bool], wire: u32| {
            if wire & DERIVED != 0 {
                derived[(wire & !DERIVED) as usize]
            } else {
                bits[wire as usize]
            }
        };
        let evaluate = |steps: &Steps, form: Form, bits: &[bool], derived: &[bool]| {
            steps
                .wires(form)
                .iter()
                .fold(form.constant, |sum, &wire| sum ^ read(bits, derived, wire))
        };
        self.for_each_forward(|steps, step| match step {
            Step::Addition {
                output,
                width,
                carry_width,
                operands,
                start,
            } => {
                let width = width as usize;
                let inputs = &steps.bits[start as usize..][..width * operands as usize];
                let total = inputs.chunks_exact(width).fold(0u128, |total, input| {
                    let word = input.iter().enumerate().fold(0u64, |word, (i, bit)| {
                        let value = match *bit {
                            Bit::Constant(value) => value,
                            Bit::Witness { slot, inverted } => bits[slot as usize] ^ inverted,
                        };
                        word | (u64::from(value) << i)
                    });
                    total + u128::from(word)
                });
                for i in 0..width + carry_width as usize {
                    bits[output as usize + i] = (total >> i) & 1 != 0;
                }
            }
            Step::Derived { index, form } => {
                derived[index as usize] = evaluate(steps, form, &bits, &derived);
            }
            Step::Gate {
                output,
                linear,
                factors,
                ..
            } => {
                let product = factors.is_some_and(|(_, left, right)| {
                    let a = evaluate(steps, left, &bits, &derived);
                    let b = evaluate(steps, right, &bits, &derived);
                    record([a, b]);
                    a & b
                });
                bits[output as usize] = evaluate(steps, linear, &bits, &derived) ^ product;
            }
        });
        Ok(bits)
    }
}
