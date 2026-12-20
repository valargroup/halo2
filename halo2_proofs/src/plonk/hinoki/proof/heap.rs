//! Attribute heap use by releasing the compiled key one component at a time.

use super::HinokiKey;

/// Heap bytes reclaimed when a key is dropped, grouped by owner.
///
/// Shared allocations count only when this key holds the last reference.
/// Stack space, allocator overhead and temporary proof buffers are excluded
/// when the caller counts live allocation payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyHeap {
    /// Gate descriptions, product factors, derived wires and binary inputs.
    pub binary: usize,
    /// Prepared projection instructions, schedules and shared pages.
    pub projection: usize,
    /// Placement of binary bits in the packed witness and binding equations.
    pub placement: usize,
    /// Remaining arithmetic relation and witness generation data.
    pub arithmetic: usize,
    /// Advice selection, opening policy and other key data.
    pub other: usize,
}

impl HinokiKey {
    /// Consume a key and measure the bytes freed by each component.
    ///
    /// Supply a non-allocating counter of live heap bytes, for example from
    /// a tracking global allocator. Run in an otherwise idle process after
    /// warming any lazy caches. Returns `None` if the counter increases.
    /// Concurrent allocations or frees can invalidate the measurements.
    pub fn measure_heap(mut self, mut live_bytes: impl FnMut() -> usize) -> Option<KeyHeap> {
        let mut last = live_bytes();
        let mut released = || {
            let now = live_bytes();
            let delta = last.checked_sub(now);
            last = now;
            delta
        };
        drop(self.relation.binary.projection.take());
        let projection = released()?;
        drop(std::mem::take(&mut self.relation.binary));
        let binary = released()?;
        drop(self.relation.separated_binary.take());
        let placement = released()?;
        drop(self.relation);
        let arithmetic = released()?;
        drop((
            self.advice_selection,
            self.beep,
            self.bits,
            self.pallas,
            self.opening,
            self.binary_masks,
        ));
        let other = released()?;
        Some(KeyHeap {
            binary,
            projection,
            placement,
            arithmetic,
            other,
        })
    }
}
