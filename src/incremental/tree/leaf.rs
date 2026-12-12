use faer::MatRef;

use crate::{BlockId, EvaluationError, KeyError, Real, SolverError, optimization::Block};

use super::Tree;

impl<R: Real> Tree<R> {
    /// Borrow the separator rows and local irreducible cost from a current leaf.
    /// An empty message spanning multiple separator blocks needs bulk marginalization.
    pub(in crate::incremental) fn leaf_message(
        &self,
        id: BlockId,
    ) -> Result<(&[Block], MatRef<'_, R>, R), SolverError> {
        let node = self.nodes.get(&id).ok_or(KeyError::Unknown)?;
        if !node.children.is_empty() {
            return Err(EvaluationError::UnsupportedStructure.into());
        }
        let (message, constant) = node.front.message();
        // Omitting an empty prior can erase edges between its separator blocks.
        if message.nrows() == 0 && node.separator.len() > 1 {
            return Err(EvaluationError::UnsupportedStructure.into());
        }
        Ok((&node.separator, message, constant))
    }

    /// Detach a preflighted leaf after transferring its message and local cost.
    /// The remaining fronts stay current when the replacement supplies the same
    /// rows at the old parent. Repair is needed only if the parent's inputs change.
    pub(in crate::incremental) fn detach_leaf(&mut self, id: BlockId) {
        let node = &self.nodes[&id];
        assert!(node.children.is_empty(), "retirement requires a leaf");
        if let Some(parent) = node.parent {
            let position = node.child_position;
            let siblings = &mut self.nodes.get_mut(&parent).expect("live parent").children;
            debug_assert_eq!(siblings.get(position), Some(&id));
            siblings.swap_remove(position);
            if let Some(moved) = siblings.get(position).copied() {
                self.nodes
                    .get_mut(&moved)
                    .expect("live child")
                    .child_position = position;
            }
        }

        let mut node = self.nodes.remove(&id).expect("preflighted leaf");
        // The replacement prior contains only the outgoing rows.
        if self.tolerance != Some(R::zero()) {
            node.remove_projections(&mut self.nodes);
            node.projections.clear();
        }
        node.parent = None;
        node.child_position = 0;
        node.delta.clear();
        // Keep one spare so detaching successive leaves never grows this buffer.
        self.spare_nodes.clear();
        self.spare_nodes.push(node);
    }
}

#[cfg(test)]
mod tests {
    use super::{super::Node, *};
    use crate::{
        key::{LocalKey, PoolId, RawKey},
        marginalization::FrontalQr,
    };

    #[test]
    fn empty_message_requires_at_most_one_separator_block() -> Result<(), SolverError> {
        let pool = PoolId::new();
        let id = |slot| {
            let local = LocalKey {
                slot,
                generation: 0,
            };
            BlockId(RawKey { pool, local })
        };
        let mut tree = Tree::<f64>::default();
        let mut qr = FrontalQr::default();
        for separator_count in 0..=2 {
            let mut node = Node {
                separator: (0..separator_count)
                    .map(|index| Block {
                        id: id(index as u32 + 1),
                        offset: 2 * index,
                        width: 2,
                    })
                    .collect(),
                ..Node::default()
            };
            qr.matrix.resize(1, 2 * separator_count + 2);
            qr.matrix.as_mut().fill(1.0);
            node.front.eliminate(&mut qr, 1, None)?;
            tree.nodes.insert(id(0), node);

            let result = tree.leaf_message(id(0));
            if separator_count < 2 {
                let (blocks, message, _) = result?;
                assert_eq!(blocks.len(), separator_count);
                assert_eq!(message.shape(), (0, 2 * separator_count + 1));
            } else {
                assert!(matches!(
                    result,
                    Err(SolverError::Evaluation(
                        EvaluationError::UnsupportedStructure
                    ))
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn hands_off_local_message_and_repairs_swapped_child() -> Result<(), SolverError> {
        let pool = PoolId::new();
        let [leaf, sibling, parent] = [0, 1, 2].map(|slot| {
            BlockId(RawKey {
                pool,
                local: LocalKey {
                    slot,
                    generation: 0,
                },
            })
        });
        let mut tree = Tree::<f64>::default();
        tree.nodes.insert(
            parent,
            Node {
                children: vec![leaf, sibling],
                ..Node::default()
            },
        );
        tree.nodes.insert(
            sibling,
            Node {
                parent: Some(parent),
                child_position: 1,
                ..Node::default()
            },
        );
        let mut node = Node {
            parent: Some(parent),
            separator: vec![Block {
                id: parent,
                offset: 0,
                width: 1,
            }],
            ..Node::default()
        };
        let mut qr = FrontalQr::default();
        qr.matrix.resize(3, 3);
        qr.matrix[(0, 0)] = 1.0;
        qr.matrix[(1, 1)] = 2.0;
        qr.matrix[(1, 2)] = 3.0;
        qr.matrix[(2, 2)] = 4.0;
        node.front.eliminate(&mut qr, 1, None)?;
        tree.nodes.insert(leaf, node);

        assert!(matches!(
            tree.leaf_message(parent),
            Err(SolverError::Evaluation(
                EvaluationError::UnsupportedStructure
            ))
        ));
        let (blocks, message, constant) = tree.leaf_message(leaf)?;
        let block = &blocks[0];
        assert_eq!((block.id, block.offset, block.width), (parent, 0, 1));
        assert_eq!(message.shape(), (1, 2));
        assert_eq!(message[(0, 1)] / message[(0, 0)], 1.5);
        assert_eq!(constant, 8.0);

        tree.detach_leaf(leaf);
        assert!(tree.leaf_message(leaf).is_err());
        assert_eq!(tree.nodes[&parent].children, [sibling]);
        assert_eq!(tree.nodes[&sibling].child_position, 0);
        assert_eq!(tree.spare_nodes.len(), 1);
        assert_eq!(tree.spare_nodes[0].front.message().0.shape(), (1, 2));
        tree.detach_leaf(sibling);
        assert!(tree.nodes[&parent].children.is_empty());
        assert_eq!(tree.spare_nodes.len(), 1);
        Ok(())
    }
}
