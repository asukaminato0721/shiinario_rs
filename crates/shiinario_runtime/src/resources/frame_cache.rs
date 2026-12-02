use super::Frame;
use std::{collections::VecDeque, sync::Arc};

const LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Key {
    pub image: u32,
    pub frame: usize,
    pub revision: Option<u64>,
}

#[derive(Default)]
pub(super) struct FrameCache {
    entries: VecDeque<(Key, Arc<Frame>)>,
    bytes: usize,
}

impl FrameCache {
    pub fn get(&mut self, key: Key) -> Option<Arc<Frame>> {
        let index = self.entries.iter().position(|(stored, _)| *stored == key)?;
        let entry = self.entries.remove(index)?;
        let frame = entry.1.clone();
        self.entries.push_back(entry);
        Some(frame)
    }

    pub fn insert(&mut self, key: Key, frame: Arc<Frame>) {
        let size = frame.surface.rgba.len() + frame.methods.len();
        if size <= LIMIT {
            self.entries.retain(|(stored, frame)| {
                let keep = stored.image != key.image || stored.revision == key.revision;
                if !keep {
                    self.bytes -= frame.surface.rgba.len() + frame.methods.len();
                }
                keep
            });
            while self.bytes + size > LIMIT || self.entries.len() >= 128 {
                if let Some((_, frame)) = self.entries.pop_front() {
                    self.bytes -= frame.surface.rgba.len() + frame.methods.len();
                }
            }
            self.bytes += size;
            self.entries.push_back((key, frame));
        }
    }

    pub fn remove(&mut self, image: u32) {
        self.entries.retain(|(key, frame)| {
            if key.image == image {
                self.bytes -= frame.surface.rgba.len() + frame.methods.len();
                false
            } else {
                true
            }
        });
    }
}
