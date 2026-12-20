//! Group blocks whose reverse substitutions are independent.

use super::Plan;
use std::collections::BinaryHeap;

impl Plan {
    pub(super) fn batches(&self, width: usize) -> Vec<Vec<usize>> {
        let n = self.0.len();
        let mut owners = vec![Vec::new(); n];
        let mut users = vec![0usize; n];
        let mut last_user = vec![None; n];
        let mut cost = vec![0usize; n];

        // An imported derived register must receive every contribution before
        // its owner propagates it. A witness slot is already a final output,
        // so writing its coefficient later does not hold up the owner.
        for (i, block) in self.0.iter().enumerate() {
            for &(owner, register) in &block.imports {
                debug_assert!(owner < i);
                if register <= self.0[owner].slots.len() || last_user[owner] == Some(i) {
                    continue;
                }
                last_user[owner] = Some(i);
                users[owner] += 1;
                owners[i].push(owner);
                cost[i] = cost[i].max(cost[owner]);
            }
            // Prefer the longest remaining dependency chain, using register
            // counts as a proxy for work. Earlier owners already have a cost.
            cost[i] = cost[i].saturating_add(block.work_len());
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
        debug_assert_eq!(batches.iter().map(Vec::len).sum::<usize>(), n);
        batches
    }
}
