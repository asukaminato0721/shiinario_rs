//! Native mutable-image rows: eight header bytes followed by BGR or ABGR.
use super::*;
use std::cell::Cell;

pub(super) struct RawFrame {
    pub memory: SharedMemory,
    size: [u32; 2],
    bpp: usize,
    pub stride: usize,
    pixel_bytes: usize,
    synced: Cell<u64>,
}
impl RawFrame {
    #[inline(always)]
    pub(super) fn is_synced(&self) -> bool {
        self.synced.get() == self.memory.revision()
    }
    pub(super) fn sync_into(&self, target: &mut Surface) {
        let width = self.size[0] as usize;
        let height = self.size[1] as usize;
        let needed = width * height * 4;
        target.width = self.size[0];
        target.height = self.size[1];
        if target.rgba.len() != needed {
            target.rgba.resize(needed, 0);
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "ssse3")]
        unsafe fn abgr_to_rgba_ssse3(src: &[u8], dst: &mut [u8]) {
            use std::arch::x86_64::*;
            let shuf = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
            let simd_bytes = src.len() & !15;
            let mut i = 0usize;
            while i < simd_bytes {
                // SAFETY: `i + 16 <= src.len() == dst.len()`.
                let v = unsafe { _mm_loadu_si128(src.as_ptr().add(i).cast()) };
                let out = _mm_shuffle_epi8(v, shuf);
                unsafe { _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), out) };
                i += 16;
            }
            for (pixel, out) in src[i..]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst[i..].as_chunks_mut::<4>().0.iter_mut())
            {
                *out = [pixel[3], pixel[2], pixel[1], pixel[0]];
            }
        }

        let stride = self.stride;
        let pixel_bytes = self.pixel_bytes;
        let bpp = self.bpp;
        #[cfg(target_arch = "x86_64")]
        let use_ssse3 = std::is_x86_feature_detected!("ssse3");
        self.memory.with_bytes(|bytes| {
            let src_rows = bytes[..pixel_bytes].chunks_exact(stride);
            let dst_rows = target.rgba.chunks_exact_mut(width * 4);
            if bpp == 4 {
                for (src_row, dst_row) in src_rows.zip(dst_rows) {
                    let src = &src_row[8..8 + width * 4];
                    #[cfg(target_arch = "x86_64")]
                    if use_ssse3 {
                        // SAFETY: SSSE3 support checked once above; `src.len() == dst_row.len()`.
                        unsafe { abgr_to_rgba_ssse3(src, dst_row) };
                    } else {
                        for (pixel, out) in src
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                        {
                            *out = [pixel[3], pixel[2], pixel[1], pixel[0]];
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for (pixel, out) in src
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                    {
                        *out = [pixel[3], pixel[2], pixel[1], pixel[0]];
                    }
                }
            } else {
                for (src_row, dst_row) in src_rows.zip(dst_rows) {
                    for (pixel, out) in src_row[8..8 + width * 3]
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                    {
                        *out = [pixel[2], pixel[1], pixel[0], 255];
                    }
                }
            }
        });
    }
    pub fn surface(&self) -> Result<Surface> {
        let mut surface = Surface {
            width: self.size[0],
            height: self.size[1],
            rgba: vec![0u8; self.size[0] as usize * self.size[1] as usize * 4],
        };
        self.sync_into(&mut surface);
        Ok(surface)
    }
    fn store(&self, surface: &Surface) -> Result<()> {
        let width = self.size[0] as usize;
        let stride = self.stride;
        let pixel_bytes = self.pixel_bytes;
        let bpp = self.bpp;
        self.memory.with_bytes_mut(|bytes| {
            let dst_rows = bytes[..pixel_bytes].chunks_exact_mut(stride);
            let src_rows = surface.rgba.chunks_exact(width * 4);
            if bpp == 4 {
                for (row, pixels) in dst_rows.zip(src_rows) {
                    for (target, source) in row[8..8 + width * 4]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(pixels.as_chunks::<4>().0.iter())
                    {
                        *target = [source[3], source[2], source[1], source[0]];
                    }
                }
            } else {
                for (row, pixels) in dst_rows.zip(src_rows) {
                    for (target, source) in row[8..8 + width * 3]
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(pixels.as_chunks::<4>().0.iter())
                    {
                        *target = [source[2], source[1], source[0]];
                    }
                }
            }
        });
        self.synced.set(self.memory.revision());
        Ok(())
    }
}
impl Resources {
    pub(crate) fn fade_frame(&mut self, level: u32) -> Result<()> {
        ensure!(level <= 255, "fade level exceeds 255");
        let dst = self.surfaces.get(&0).context("fade destination missing")?;
        let src = self.surfaces.get(&1).context("fade source missing")?;
        ensure!(
            dst.width == src.width && dst.height == src.height && dst.stride == src.stride,
            "fade surfaces differ in size"
        );
        let lut: [u8; 256] = std::array::from_fn(|v| ((v as u32 * level) / 255) as u8);
        let row_bytes = dst.width as usize * 3;
        let height = dst.height as usize;
        let stride = dst.stride;
        let width_i32 = dst.width as i32;
        let height_i32 = dst.height as i32;
        if dst.pixels.same_region(&src.pixels) {
            dst.pixels.with_bytes_mut(|bytes| {
                for row in 0..height {
                    let off = row * stride;
                    for b in &mut bytes[off..off + row_bytes] {
                        *b = lut[usize::from(*b)];
                    }
                }
            });
        } else {
            src.pixels.with_bytes(|input| {
                dst.pixels.with_bytes_mut(|bytes| {
                    for row in 0..height {
                        let off = row * stride;
                        for (d, &s) in bytes[off..off + row_bytes]
                            .iter_mut()
                            .zip(&input[off..off + row_bytes])
                        {
                            *d = lut[usize::from(s)];
                        }
                    }
                });
            });
        }
        self.commit_display([0, 0, width_i32, height_i32]);
        Ok(())
    }

    pub fn image_stride(&self, image: u32, frame: u32) -> Result<u32> {
        let Image::Mutable {
            bytes_per_pixel,
            frames,
        } = self
            .images
            .get(&image)
            .context("image slot is not loaded")?
        else {
            bail!("raw image access requires a mutable image");
        };
        let surface = frames
            .get(frame as usize)
            .context("raw image frame is missing")?;
        Ok(surface.width * bytes_per_pixel + 8)
    }
    pub fn image_pixels(
        &mut self,
        image: u32,
        frame: u32,
        position: [u32; 2],
    ) -> Result<(SharedMemory, usize)> {
        let stride = self.image_stride(image, frame)? as usize;
        let Image::Mutable {
            bytes_per_pixel,
            frames,
        } = &self.images[&image]
        else {
            unreachable!()
        };
        let surface = &frames[frame as usize];
        ensure!(
            position[0] < surface.width && position[1] < surface.height,
            "raw image pixel outside frame"
        );
        let offset =
            position[1] as usize * stride + 8 + position[0] as usize * *bytes_per_pixel as usize;
        if !self.raw_frames.contains_key(&(image, frame)) {
            let pixel_bytes = stride
                .checked_mul(surface.height as usize)
                .context("raw image size overflow")?;
            // Native x86 2x2 bilinear filters (e.g. subpixel shift/scale) read
            // `[esi + 4]`, `[esi + stride]`, and `[esi + stride + 4]` even on
            // the right/bottom border pixels. Provide one zeroed trailing guard
            // row (+8 bytes) beyond the visible pixel rows so border taps stay
            // in-bounds without affecting `RawFrame::surface()`.
            let length = pixel_bytes
                .checked_add(stride)
                .and_then(|n| n.checked_add(8))
                .context("raw image size overflow")?;
            ensure!(
                self.resident + length <= LIMIT,
                "raw image exceeds resource budget"
            );
            let raw = RawFrame {
                memory: SharedMemory::zeroed(length)?,
                size: [surface.width, surface.height],
                bpp: *bytes_per_pixel as usize,
                stride,
                pixel_bytes,
                synced: Cell::new(0),
            };
            // Native 410f70 stores the row flags/byte count and pixel count.
            for row in 0..surface.height as usize {
                raw.memory.write(
                    row * stride,
                    &((if *bytes_per_pixel == 4 {
                        0x8000_0000
                    } else {
                        0x4000_0000
                    }) | (surface.width * *bytes_per_pixel + 6))
                        .to_le_bytes(),
                )?;
                raw.memory
                    .write(row * stride + 4, &(surface.width).to_le_bytes())?;
            }
            raw.store(surface)?;
            self.raw_frames.insert((image, frame), raw);
            self.resident += length;
        }
        Ok((self.raw_frames[&(image, frame)].memory.clone(), offset))
    }
    pub(super) fn sync_raw_images(&mut self) -> Result<()> {
        for (&(id, index), raw) in &self.raw_frames {
            if !raw.is_synced() {
                let Image::Mutable { frames, .. } = self
                    .images
                    .get_mut(&id)
                    .context("raw image slot is missing")?
                else {
                    bail!("raw image is no longer mutable");
                };
                raw.sync_into(&mut frames[index as usize]);
                raw.synced.set(raw.memory.revision());
            }
        }
        Ok(())
    }
    pub(super) fn update_raw_images(&mut self, request: &PlatformRequest) -> Result<()> {
        let replaced = match request {
            PlatformRequest::CreateImage { id, .. }
            | PlatformRequest::CreateImageFromSurface { id, .. }
            | PlatformRequest::LoadImage { id, .. }
            | PlatformRequest::BindImageMemory { id, .. }
            | PlatformRequest::ReleaseImage { id } => Some(*id),
            _ => None,
        };
        if let Some(id) = replaced {
            self.raw_frames.retain(|&(slot, _), raw| {
                let keep = slot != id && id != 256;
                if !keep {
                    self.resident -= raw.memory.len();
                }
                keep
            });
        }
        let changed = match request {
            PlatformRequest::FillImage { id, frame, .. } => Some((*id, *frame)),
            PlatformRequest::DrawImageGlyph { image, frame, .. } => Some((*image, *frame)),
            PlatformRequest::DrawImageIntoImage { destination, .. } => {
                Some((destination[0], destination[1]))
            }
            PlatformRequest::CaptureSurface(copy) => Some((copy.image, copy.frame)),
            PlatformRequest::CopyImage(copy) => Some((copy.destination.id, copy.destination.frame)),
            PlatformRequest::BlendImages(blend) => {
                Some((blend.destination.id, blend.destination.frame))
            }
            PlatformRequest::AffineImage(transform) => {
                Some((transform.destination[0], transform.destination[1]))
            }
            _ => None,
        };
        if let Some(key) = changed
            && let Some(raw) = self.raw_frames.get(&key)
        {
            let Image::Mutable { frames, .. } = &self.images[&key.0] else {
                bail!("raw image is no longer mutable");
            };
            raw.store(&frames[key.1 as usize])?;
        }
        Ok(())
    }
}
