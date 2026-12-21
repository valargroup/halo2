//! Group blocks whose reverse substitutions are independent.

use super::{Contribution, Incoming, Plan};
use std::collections::BinaryHeap;

impl Plan {
    // Each receiving block gathers its own contributions, so independent
    // blocks never write to one another's registers.
    pub(super) fn incoming(&self) -> &[Incoming] {
        self.incoming.get_or_init(|| {
            let mut inputs: Vec<_> = self.blocks.iter().map(|_| Incoming::default()).collect();
            for (source, block) in self.blocks.iter().enumerate() {
                // `Plan::new` checked that every owner precedes its source.
                for (index, &(owner, register)) in block.imports.iter().enumerate() {
                    let input = &mut inputs[owner];
                    let updates = if register <= self.blocks[owner].slots.len() {
                        &mut input.slots
                    } else {
                        &mut input.derived
                    };
                    updates.push(Contribution {
                        source,
                        index,
                        register,
                    });
                }
            }
            for input in &mut inputs {
                input.slots.shrink_to_fit();
                input.derived.shrink_to_fit();
            }
            inputs
        })
    }

    pub(super) fn batches(&self, width: usize) -> &[Vec<usize>] {
        self.schedules[width - 1].get_or_init(|| self.schedule(width))
    }

    fn schedule(&self, width: usize) -> Vec<Vec<usize>> {
        let n = self.blocks.len();
        let mut owners = vec![Vec::new(); n];
        let mut users = vec![0usize; n];
        let mut cost = vec![0usize; n];

        // An imported derived register must receive every contribution before
        // its owner propagates it. A witness slot is already a final output,
        // so writing its coefficient later does not hold up the owner.
        for (owner, input) in self.incoming().iter().enumerate() {
            // Sources always follow their owners. Propagate the longest
            // chain forward, using register counts as a proxy for work.
            cost[owner] = cost[owner].saturating_add(self.blocks[owner].work_len());
            let mut last_user = None;
            for update in &input.derived {
                // Incoming contributions are grouped by source block.
                let i = update.source;
                if last_user == Some(i) {
                    continue;
                }
                last_user = Some(i);
                users[owner] += 1;
                owners[i].push(owner);
                cost[i] = cost[i].max(cost[owner]);
            }
        }

        let mut ready = BinaryHeap::new();
        for (i, &count) in users.iter().enumerate() {
            if count == 0 {
                ready.push((cost[i], i));
            }
        }
        let mut batches = Vec::new();
        while !ready.is_empty() {
            // Release owners only after selecting the entire batch. Otherwise
            // a block could run alongside a contributor it must wait for.
            let batch: Vec<_> = (0..width.min(ready.len()))
                .map(|_| ready.pop().unwrap().1)
                .collect();
            for &i in &batch {
                for &owner in &owners[i] {
                    users[owner] -= 1;
                    if users[owner] == 0 {
                        ready.push((cost[owner], owner));
                    }
                }
            }
            batches.push(batch);
        }
        // A block left out would keep zero coefficients. Backward imports
        // make the dependencies acyclic, so this holds; check it once per
        // width, when the schedule is cached, rather than on each proof.
        assert_eq!(
            batches.iter().map(Vec::len).sum::<usize>(),
            n,
            "projection schedule left blocks out"
        );
        batches
    }
}
