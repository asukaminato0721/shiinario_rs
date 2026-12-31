//! Shared image memory exposed through the platform interface.
use super::*;

impl BinaryVm {
    /// Map a raw image frame once. All later writes use the same shared region.
    pub fn respond_image_pixels(&mut self, memory: SharedMemory, offset: usize) -> Result<u32> {
        let Some((
            Event::Platform {
                request: PlatformRequest::ImagePixels { image, frame, .. },
                ..
            },
            destination,
        )) = &self.pending
        else {
            bail!("no pending image pixel request");
        };
        let key = (*image, *frame);
        let destination = destination.context("image pointer requires a destination")?;
        ensure!(offset < memory.len(), "image pixel offset exceeds memory");
        let old = self.raw_image_regions.get(&key).copied();
        let existing = self
            .shared_regions
            .iter()
            .find(|(_, region)| region.same_region(&memory))
            .map(|(&base, _)| base);
        let base = match existing {
            Some(base) => base,
            None => self.map_shared_region(memory, old)?,
        };
        let address = base
            .checked_add(offset as u32)
            .context("image pixel pointer overflow")?;
        self.write(destination, address)?;
        if let Some(old) = self
            .raw_image_regions
            .insert(key, base)
            .filter(|old| *old != base)
        {
            self.shared_regions.remove(&old);
        }
        self.pending = None;
        Ok(address)
    }
}
