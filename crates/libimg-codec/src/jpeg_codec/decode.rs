//! Clean-room ITU-T T.81 JPEG decoder supporting 8-bit `SOF0` baseline,
//! `SOF1` extended sequential, and `SOF2` progressive DCT streams, with
//! ITU-T T.871 (JFIF), Adobe Technical Note #5116 (`APP14`), and ICC.1
//! Annex B.4 multi-chunk `APP2 ICC_PROFILE` support.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::ZIGZAG;
use super::color::{
    ColorModel, cmyk_to_rgb_row, rgb_to_rgb_row, upsample_generic_row, upsample_h1v2_row,
    upsample_h2v1_row, upsample_h2v2_row, ycbcr_to_rgb_row, ycbcr_to_rgb_row_scratch,
    ycck_to_rgb_row,
};
use super::huffman::{
    AcHuffmanTable, BitReader, BlockStatus, DcHuffmanTable, EntropyError, ZIGZAG_T,
    decode_ac_first, decode_ac_refine, decode_block_seq, decode_dc_first, decode_dc_refine,
};
use super::idct::{idct_8x8_dc_only, idct_8x8_dequant, idct_8x8_t_bounded, idct_8x8_t_checked};
use crate::gainmap::JPEG_ICC_PREFIX;

const JFIF_PREFIX: &[u8] = b"JFIF\0";
const ADOBE_PREFIX: &[u8] = b"Adobe";
const MAX_COMPONENTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameMode {
    Baseline,
    ExtendedSequential,
    Progressive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpsampleKind {
    Identity,
    H2V1,
    H1V2,
    H2V2,
    Generic,
}

#[derive(Debug, Clone, Copy)]
struct Component {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    sample_w: usize,
    sample_h: usize,
    blocks_x: usize,
    blocks_y: usize,
    upsample: UpsampleKind,
}

impl Component {
    const EMPTY: Self = Self {
        id: 0,
        h_samp: 1,
        v_samp: 1,
        qt_id: 0,
        sample_w: 0,
        sample_h: 0,
        blocks_x: 0,
        blocks_y: 0,
        upsample: UpsampleKind::Identity,
    };
}

#[derive(Debug, Clone, Copy)]
struct FrameInfo {
    mode: FrameMode,
    width: u32,
    height: u32,
    num_comps: usize,
    max_h: usize,
    max_v: usize,
    mcus_x: usize,
    mcus_y: usize,
    comps: [Component; MAX_COMPONENTS],
}

#[derive(Clone, Copy)]
struct QuantTable {
    nat: [u16; 64],
    /// Packed `u32::from(q) | (u32::from(ZIGZAG_T[k]) << 16)` for single-load
    /// dequantization and transposed-zigzag indexing in [`decode_block_seq`].
    zz: [u32; 64],
}

#[derive(Debug, Clone, Copy)]
struct ScanComponent {
    comp_idx: usize,
    dc_id: usize,
    ac_id: usize,
}

#[derive(Debug, Clone, Copy)]
struct ScanHeader {
    num_comps: usize,
    comps: [ScanComponent; MAX_COMPONENTS],
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

/// Zero-copy accumulator for ICC.1 Annex B.4 `APP2 ICC_PROFILE` chunks.
#[derive(Default)]
struct IccCollector<'a> {
    expected_count: Option<u8>,
    single: Option<&'a [u8]>,
    chunks: Option<Vec<Option<&'a [u8]>>>,
    total_bytes: u64,
    invalid: bool,
}

impl<'a> IccCollector<'a> {
    fn push(&mut self, rest: &'a [u8], budget: &ResourceBudget) -> ImgResult<()> {
        if self.invalid {
            return Ok(());
        }
        if rest.len() < 2 {
            self.invalid = true;
            return Ok(());
        }
        let seq_no = rest[0];
        let count = rest[1];
        let data = &rest[2..];
        if seq_no == 0 || count == 0 || seq_no > count {
            self.invalid = true;
            return Ok(());
        }
        if let Some(prev) = self.expected_count {
            if prev != count {
                self.invalid = true;
                return Ok(());
            }
        } else {
            self.expected_count = Some(count);
        }

        if count == 1 {
            if self.single.is_some() {
                self.invalid = true;
                return Ok(());
            }
            let len = data.len() as u64;
            budget.check_metadata_bytes(len)?;
            self.single = Some(data);
            self.total_bytes = len;
            return Ok(());
        }

        let slots = match self.chunks.as_mut() {
            Some(v) => v,
            None => {
                let n = usize::from(count);
                let mut v = Vec::new();
                v.try_reserve_exact(n).map_err(|_| {
                    ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        budget.max_live_bytes,
                        (n * core::mem::size_of::<Option<&[u8]>>()) as u64,
                    )
                })?;
                v.resize(n, None);
                self.chunks.insert(v)
            }
        };
        let slot = &mut slots[usize::from(seq_no - 1)];
        if slot.is_some() {
            self.invalid = true;
            return Ok(());
        }
        let next_total = self
            .total_bytes
            .checked_add(data.len() as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_icc_bytes", Some(self.total_bytes), None))?;
        budget.check_metadata_bytes(next_total)?;
        *slot = Some(data);
        self.total_bytes = next_total;
        Ok(())
    }

    fn assemble(&self, budget: &ResourceBudget) -> ImgResult<Option<Vec<u8>>> {
        if self.invalid || self.total_bytes == 0 {
            return Ok(None);
        }
        let Some(count) = self.expected_count else {
            return Ok(None);
        };
        budget.check_metadata_bytes(self.total_bytes)?;
        budget.check_alloc_bytes(self.total_bytes)?;
        let len = usize::try_from(self.total_bytes)
            .map_err(|_| ImgError::overflow("jpeg_icc_len", Some(self.total_bytes), None))?;

        if count == 1 {
            let Some(data) = self.single else {
                return Ok(None);
            };
            let mut out = Vec::new();
            out.try_reserve_exact(len).map_err(|_| {
                ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    budget.max_live_bytes,
                    self.total_bytes,
                )
            })?;
            out.extend_from_slice(data);
            return Ok(Some(out));
        }

        let Some(slots) = self.chunks.as_ref() else {
            return Ok(None);
        };
        if slots.iter().any(Option::is_none) {
            return Ok(None);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                self.total_bytes,
            )
        })?;
        for chunk in slots.iter().flatten() {
            out.extend_from_slice(chunk);
        }
        Ok(Some(out))
    }
}

/// Restart-interval tracker shared across sequential and progressive scans.
#[derive(Debug, Clone, Copy)]
struct RestartState {
    interval: u32,
    remaining: u32,
    next_rst: u8,
}

impl RestartState {
    #[inline]
    fn new(interval: u16) -> Self {
        let iv = u32::from(interval);
        Self {
            interval: iv,
            remaining: iv,
            next_rst: 0,
        }
    }

    /// Call before decoding each MCU. Consumes `RSTn` and resets `dc_pred` and
    /// `eobrun` when the previous restart interval just completed.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn before_mcu(
        &mut self,
        br: &mut BitReader<'_>,
        dc_pred: &mut [i32; MAX_COMPONENTS],
        eobrun: &mut u32,
    ) -> Result<(), EntropyError> {
        if self.interval == 0 {
            return Ok(());
        }
        if self.remaining == 0 {
            br.consume_restart(self.next_rst)?;
            self.next_rst = (self.next_rst + 1) & 7;
            self.remaining = self.interval;
            *dc_pred = [0; MAX_COMPONENTS];
            *eobrun = 0;
        }
        self.remaining -= 1;
        Ok(())
    }
}

/// Parsed JPEG header summary returned by [`JpegDecoder::decode_headers`].
#[derive(Debug, Clone, Copy)]
pub(super) struct JpegHeaderInfo {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) color_model: ColorModel,
}

pub(super) struct JpegDecoder<'a> {
    src: &'a [u8],
    pos: usize,
    frame: Option<FrameInfo>,
    color_model: Option<ColorModel>,
    qtables: [Option<QuantTable>; 4],
    dc_tables: [Option<Box<DcHuffmanTable>>; 4],
    ac_tables: [Option<Box<AcHuffmanTable>>; 4],
    restart_interval: u16,
    saw_jfif: bool,
    adobe_transform: Option<u8>,
    icc: IccCollector<'a>,
    non_rst_markers: u32,
    scans_seen: u32,
    simd_enabled: bool,
}

impl<'a> JpegDecoder<'a> {
    pub(super) fn new(src: &'a [u8], simd_enabled: bool) -> Self {
        #[cfg(feature = "simd")]
        let use_simd = simd_enabled && libimg_simd::has_hw_jpeg();
        #[cfg(not(feature = "simd"))]
        let use_simd = {
            let _ = simd_enabled;
            false
        };
        Self {
            src,
            pos: 0,
            frame: None,
            color_model: None,
            qtables: [None; 4],
            dc_tables: [None, None, None, None],
            ac_tables: [None, None, None, None],
            restart_interval: 0,
            saw_jfif: false,
            adobe_transform: None,
            icc: IccCollector::default(),
            non_rst_markers: 0,
            scans_seen: 0,
            simd_enabled: use_simd,
        }
    }

    /// Parse markers from `SOI` up to (but not consuming) the first `SOS`.
    pub(super) fn decode_headers(&mut self, budget: &ResourceBudget) -> ImgResult<JpegHeaderInfo> {
        if self.src.get(..2) != Some(&[0xFF, 0xD8]) {
            return Err(ImgError::malformed("invalid JPEG SOI marker", Some(0)));
        }
        self.pos = 2;

        let found_sos = self.parse_markers_until_sos(budget, true)?;
        if !found_sos {
            return Err(ImgError::malformed(
                "JPEG stream missing SOS scan header",
                Some(self.pos as u64),
            ));
        }
        let frame = self.frame.ok_or_else(|| {
            ImgError::malformed(
                "JPEG SOS encountered before SOF header",
                Some(self.pos as u64),
            )
        })?;
        let color_model = self.resolve_color_model(&frame)?;
        self.color_model = Some(color_model);

        Ok(JpegHeaderInfo {
            width: frame.width,
            height: frame.height,
            color_model,
        })
    }

    /// Assemble the validated ICC.1 Annex B.4 `APP2 ICC_PROFILE`, if complete.
    pub(super) fn icc_profile(&self, budget: &ResourceBudget) -> ImgResult<Option<Vec<u8>>> {
        self.icc.assemble(budget)
    }

    /// Decode the full JPEG image into a newly allocated `GRAY8` or `RGB8` buffer,
    /// enforcing `budget` against `meta_bytes + out_bytes + scratch + coeffs/planes`
    /// before every allocation.
    pub(super) fn decode_pixels(
        &mut self,
        out_bytes: usize,
        meta_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        let frame = self
            .frame
            .ok_or_else(|| ImgError::malformed("JPEG headers not parsed before decode", None))?;
        let color_model = self.color_model.ok_or_else(|| {
            ImgError::malformed("JPEG color model unresolved before decode", None)
        })?;

        let first_scan = self.read_sos_at_cursor(&frame, budget)?;
        let base_live = checked_add(meta_bytes, out_bytes as u64, "jpeg_base_live")?;

        if frame.mode == FrameMode::Progressive {
            return self.decode_progressive(
                &frame,
                color_model,
                first_scan,
                out_bytes,
                base_live,
                budget,
            );
        }

        if first_scan.num_comps == frame.num_comps {
            self.decode_sequential_single_scan(
                &frame,
                color_model,
                first_scan,
                out_bytes,
                base_live,
                budget,
            )
        } else {
            self.decode_sequential_multi_scan(
                &frame,
                color_model,
                first_scan,
                out_bytes,
                base_live,
                budget,
            )
        }
    }

    /// Advance through markers until either `SOS` (returns `Ok(true)`, leaving
    /// `self.pos` on the `0xFF` immediately preceding `0xDA`) or `EOI` (returns
    /// `Ok(false)`).
    fn parse_markers_until_sos(
        &mut self,
        budget: &ResourceBudget,
        before_first_sos: bool,
    ) -> ImgResult<bool> {
        loop {
            let marker_offset = self.pos as u64;
            let Some(&first) = self.src.get(self.pos) else {
                return Err(ImgError::malformed(
                    "truncated JPEG stream missing EOI",
                    Some(marker_offset),
                ));
            };
            if first != 0xFF {
                return Err(ImgError::malformed(
                    format!("expected JPEG marker 0xFF, got 0x{first:02X}"),
                    Some(marker_offset),
                ));
            }
            let mut mpos = self.pos + 1;
            while self.src.get(mpos) == Some(&0xFF) {
                mpos += 1;
            }
            let Some(&marker) = self.src.get(mpos) else {
                return Err(ImgError::malformed(
                    "truncated JPEG marker prefix",
                    Some(marker_offset),
                ));
            };

            if marker == 0xDA {
                self.pos = mpos - 1;
                return Ok(true);
            }
            self.pos = mpos + 1;

            if marker == 0xD9 {
                return Ok(false);
            }
            if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8
            {
                continue;
            }

            self.non_rst_markers = self.non_rst_markers.saturating_add(1);
            budget.check_ifd_entries(self.non_rst_markers)?;

            let payload = self.read_segment_payload(marker_offset)?;
            match marker {
                0xC0 => self.parse_sof(FrameMode::Baseline, payload, marker_offset, budget)?,
                0xC1 => self.parse_sof(
                    FrameMode::ExtendedSequential,
                    payload,
                    marker_offset,
                    budget,
                )?,
                0xC2 => self.parse_sof(FrameMode::Progressive, payload, marker_offset, budget)?,
                0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                    return Err(ImgError::unsupported(
                        format!("unsupported JPEG frame marker SOF (0x{marker:02X})"),
                        Some(marker_offset),
                    ));
                }
                0xCC => {
                    return Err(ImgError::unsupported(
                        "JPEG arithmetic coding (DAC) is unsupported",
                        Some(marker_offset),
                    ));
                }
                0xDC => {
                    return Err(ImgError::unsupported(
                        "JPEG DNL marker is unsupported",
                        Some(marker_offset),
                    ));
                }
                0xC4 => self.parse_dht(payload, marker_offset)?,
                0xDB => self.parse_dqt(payload, marker_offset)?,
                0xDD => self.parse_dri(payload, marker_offset)?,
                0xE0 if before_first_sos => {
                    if payload.starts_with(JFIF_PREFIX) {
                        self.saw_jfif = true;
                    }
                }
                0xE2 if before_first_sos => {
                    if let Some(rest) = payload.strip_prefix(JPEG_ICC_PREFIX) {
                        self.icc.push(rest, budget)?;
                    }
                }
                0xEE if before_first_sos => {
                    if payload.len() >= 12 && payload.starts_with(ADOBE_PREFIX) {
                        self.adobe_transform = Some(payload[11]);
                    }
                }
                // Other APPn, COM, and ignorable extension markers (already
                // metadata-budget-checked by preflight).
                0xE0..=0xFE => {}
                other => {
                    return Err(ImgError::unsupported(
                        format!("unsupported JPEG marker 0x{other:02X}"),
                        Some(marker_offset),
                    ));
                }
            }
        }
    }

    fn read_segment_payload(&mut self, marker_offset: u64) -> ImgResult<&'a [u8]> {
        let Some(len_bytes) = self.src.get(self.pos..).and_then(|s| s.first_chunk::<2>()) else {
            return Err(ImgError::malformed(
                "truncated JPEG marker segment length",
                Some(marker_offset),
            ));
        };
        let seg_len = usize::from(u16::from_be_bytes(*len_bytes));
        if seg_len < 2 {
            return Err(ImgError::malformed_bounds(
                "JPEG marker segment length < 2",
                Some(marker_offset),
                2,
                seg_len as u64,
            ));
        }
        let payload_len = seg_len - 2;
        let start = self.pos + 2;
        let Some(payload) = self.src.get(start..).and_then(|s| s.get(..payload_len)) else {
            return Err(ImgError::malformed(
                "truncated JPEG marker segment payload",
                Some(marker_offset),
            ));
        };
        self.pos = start + payload_len;
        Ok(payload)
    }

    fn parse_sof(
        &mut self,
        mode: FrameMode,
        payload: &[u8],
        offset: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        if self.frame.is_some() {
            return Err(ImgError::malformed(
                "duplicate JPEG SOF header",
                Some(offset),
            ));
        }
        if payload.len() < 6 {
            return Err(ImgError::malformed(
                "truncated JPEG SOF segment",
                Some(offset),
            ));
        }
        let precision = payload[0];
        if precision != 8 {
            return Err(ImgError::unsupported(
                format!("unsupported JPEG sample precision {precision} (only 8-bit supported)"),
                Some(offset),
            ));
        }
        let height = u32::from(u16::from_be_bytes([payload[1], payload[2]]));
        let width = u32::from(u16::from_be_bytes([payload[3], payload[4]]));
        budget.check_dimensions(width, height)?;

        let num_comps = usize::from(payload[5]);
        if num_comps == 2 {
            return Err(ImgError::unsupported(
                "2-component JPEG images are unsupported",
                Some(offset),
            ));
        }
        if !matches!(num_comps, 1 | 3 | 4) {
            return Err(ImgError::malformed(
                format!("invalid JPEG component count {num_comps}"),
                Some(offset),
            ));
        }
        let expected_len = 6 + 3 * num_comps;
        if payload.len() != expected_len {
            return Err(ImgError::malformed_bounds(
                "JPEG SOF payload length mismatch",
                Some(offset),
                expected_len as u64,
                payload.len() as u64,
            ));
        }

        let mut comps = [Component::EMPTY; MAX_COMPONENTS];
        let mut max_h = 1usize;
        let mut max_v = 1usize;
        let mut hv_sum = 0usize;
        for i in 0..num_comps {
            let base = 6 + 3 * i;
            let id = payload[base];
            for prev in &comps[..i] {
                if prev.id == id {
                    return Err(ImgError::malformed(
                        format!("duplicate JPEG SOF component id {id}"),
                        Some(offset),
                    ));
                }
            }
            let hv = payload[base + 1];
            let h_samp = usize::from(hv >> 4);
            let v_samp = usize::from(hv & 0x0F);
            if !(1..=4).contains(&h_samp) || !(1..=4).contains(&v_samp) {
                return Err(ImgError::malformed(
                    "invalid JPEG component sampling factor",
                    Some(offset),
                ));
            }
            let qt_id = usize::from(payload[base + 2]);
            if qt_id > 3 {
                return Err(ImgError::malformed(
                    format!("invalid JPEG quantization table selector {qt_id}"),
                    Some(offset),
                ));
            }
            hv_sum += h_samp * v_samp;
            max_h = max_h.max(h_samp);
            max_v = max_v.max(v_samp);
            comps[i] = Component {
                id,
                h_samp,
                v_samp,
                qt_id,
                ..Component::EMPTY
            };
        }
        if num_comps > 1 && hv_sum > 10 {
            return Err(ImgError::malformed(
                format!("JPEG MCU sampling factor sum {hv_sum} exceeds ITU-T T.81 limit 10"),
                Some(offset),
            ));
        }

        // Single-component scans are always non-interleaved (ITU-T T.81 A.2.2),
        // so normalize H/V to 1x1 after validating them.
        if num_comps == 1 {
            comps[0].h_samp = 1;
            comps[0].v_samp = 1;
            max_h = 1;
            max_v = 1;
        }

        let w = width as usize;
        let h = height as usize;
        for c in &mut comps[..num_comps] {
            c.sample_w = (w * c.h_samp).div_ceil(max_h);
            c.sample_h = (h * c.v_samp).div_ceil(max_v);
            c.blocks_x = c.sample_w.div_ceil(8);
            c.blocks_y = c.sample_h.div_ceil(8);
            c.upsample = if c.h_samp == max_h && c.v_samp == max_v {
                UpsampleKind::Identity
            } else if c.h_samp * 2 == max_h && c.v_samp == max_v {
                UpsampleKind::H2V1
            } else if c.h_samp == max_h && c.v_samp * 2 == max_v {
                UpsampleKind::H1V2
            } else if c.h_samp * 2 == max_h && c.v_samp * 2 == max_v {
                UpsampleKind::H2V2
            } else {
                UpsampleKind::Generic
            };
        }

        let mcus_x = w.div_ceil(8 * max_h);
        let mcus_y = h.div_ceil(8 * max_v);

        self.frame = Some(FrameInfo {
            mode,
            width,
            height,
            num_comps,
            max_h,
            max_v,
            mcus_x,
            mcus_y,
            comps,
        });
        Ok(())
    }

    fn parse_dqt(&mut self, payload: &[u8], offset: u64) -> ImgResult<()> {
        if payload.is_empty() {
            return Err(ImgError::malformed("empty JPEG DQT segment", Some(offset)));
        }
        let mut p = 0usize;
        while p < payload.len() {
            let info = payload[p];
            p += 1;
            let pq = info >> 4;
            let tq = usize::from(info & 0x0F);
            if pq > 1 || tq > 3 {
                return Err(ImgError::malformed(
                    "invalid JPEG DQT precision or table destination",
                    Some(offset),
                ));
            }
            let mut zz = [0u32; 64];
            let mut nat = [0u16; 64];
            if pq == 0 {
                let Some(raw) = payload.get(p..).and_then(|s| s.first_chunk::<64>()) else {
                    return Err(ImgError::malformed(
                        "truncated 8-bit JPEG DQT table",
                        Some(offset),
                    ));
                };
                for k in 0..64 {
                    let v = u16::from(raw[k]);
                    if v == 0 {
                        return Err(ImgError::malformed(
                            "zero entry in JPEG DQT quantization table",
                            Some(offset),
                        ));
                    }
                    zz[k] = u32::from(v) | (u32::from(ZIGZAG_T[k]) << 16);
                    nat[ZIGZAG[k]] = v;
                }
                p += 64;
            } else {
                let Some(raw) = payload.get(p..).and_then(|s| s.first_chunk::<128>()) else {
                    return Err(ImgError::malformed(
                        "truncated 16-bit JPEG DQT table",
                        Some(offset),
                    ));
                };
                for k in 0..64 {
                    let v = u16::from_be_bytes([raw[k * 2], raw[k * 2 + 1]]);
                    if v == 0 {
                        return Err(ImgError::malformed(
                            "zero entry in JPEG DQT quantization table",
                            Some(offset),
                        ));
                    }
                    zz[k] = u32::from(v) | (u32::from(ZIGZAG_T[k]) << 16);
                    nat[ZIGZAG[k]] = v;
                }
                p += 128;
            }
            #[cfg(not(target_arch = "wasm32"))]
            super::huffman::pack_qt_zz_flags(&mut zz);
            self.qtables[tq] = Some(QuantTable { nat, zz });
        }
        Ok(())
    }

    fn parse_dht(&mut self, payload: &[u8], offset: u64) -> ImgResult<()> {
        if payload.is_empty() {
            return Err(ImgError::malformed("empty JPEG DHT segment", Some(offset)));
        }
        let mut p = 0usize;
        while p < payload.len() {
            let Some(hdr) = payload.get(p..).and_then(|s| s.first_chunk::<17>()) else {
                return Err(ImgError::malformed(
                    "truncated JPEG DHT header",
                    Some(offset),
                ));
            };
            let tc = hdr[0] >> 4;
            let th = usize::from(hdr[0] & 0x0F);
            if tc > 1 || th > 3 {
                return Err(ImgError::malformed(
                    "invalid JPEG DHT table class or destination",
                    Some(offset),
                ));
            }
            let mut bits = [0u8; 16];
            bits.copy_from_slice(&hdr[1..17]);
            let total: usize = bits.iter().map(|&c| usize::from(c)).sum();
            if total > 256 {
                return Err(ImgError::malformed(
                    "JPEG DHT symbol count exceeds 256",
                    Some(offset),
                ));
            }
            p += 17;
            let Some(vals) = payload.get(p..).and_then(|s| s.get(..total)) else {
                return Err(ImgError::malformed(
                    "truncated JPEG DHT symbol values",
                    Some(offset),
                ));
            };
            p += total;

            if tc == 0 {
                let table = DcHuffmanTable::from_bits_vals(&bits, vals, offset)?;
                match self.dc_tables[th].as_mut() {
                    Some(slot) => **slot = table,
                    None => self.dc_tables[th] = Some(Box::new(table)),
                }
            } else {
                let table = AcHuffmanTable::from_bits_vals(&bits, vals, offset)?;
                match self.ac_tables[th].as_mut() {
                    Some(slot) => **slot = table,
                    None => self.ac_tables[th] = Some(Box::new(table)),
                }
            }
        }
        Ok(())
    }

    fn parse_dri(&mut self, payload: &[u8], offset: u64) -> ImgResult<()> {
        let Some(bytes) = payload.first_chunk::<2>() else {
            return Err(ImgError::malformed(
                "JPEG DRI marker segment must have length 4",
                Some(offset),
            ));
        };
        if payload.len() != 2 {
            return Err(ImgError::malformed(
                "JPEG DRI marker segment must have length 4",
                Some(offset),
            ));
        }
        self.restart_interval = u16::from_be_bytes(*bytes);
        Ok(())
    }

    fn resolve_color_model(&self, frame: &FrameInfo) -> ImgResult<ColorModel> {
        match frame.num_comps {
            1 => Ok(ColorModel::Gray),
            3 => {
                if self.saw_jfif {
                    Ok(ColorModel::YCbCr)
                } else if let Some(transform) = self.adobe_transform {
                    match transform {
                        0 => Ok(ColorModel::Rgb),
                        1 => Ok(ColorModel::YCbCr),
                        other => Err(ImgError::malformed(
                            format!(
                                "invalid Adobe APP14 color transform {other} for 3-component JPEG"
                            ),
                            None,
                        )),
                    }
                } else if [frame.comps[0].id, frame.comps[1].id, frame.comps[2].id] == *b"RGB" {
                    Ok(ColorModel::Rgb)
                } else {
                    Ok(ColorModel::YCbCr)
                }
            }
            4 => match self.adobe_transform {
                None | Some(0) => Ok(ColorModel::Cmyk),
                Some(2) => Ok(ColorModel::Ycck),
                Some(other) => Err(ImgError::malformed(
                    format!("invalid Adobe APP14 color transform {other} for 4-component JPEG"),
                    None,
                )),
            },
            other => Err(ImgError::unsupported(
                format!("unsupported JPEG component count {other}"),
                None,
            )),
        }
    }

    fn read_sos_at_cursor(
        &mut self,
        frame: &FrameInfo,
        budget: &ResourceBudget,
    ) -> ImgResult<ScanHeader> {
        let offset = self.pos as u64;
        if self.src.get(self.pos..).and_then(|s| s.first_chunk::<2>()) != Some(&[0xFF, 0xDA]) {
            return Err(ImgError::malformed(
                "expected JPEG SOS marker",
                Some(offset),
            ));
        }
        self.pos += 2;
        self.non_rst_markers = self.non_rst_markers.saturating_add(1);
        budget.check_ifd_entries(self.non_rst_markers)?;
        self.scans_seen = self.scans_seen.saturating_add(1);
        budget.check_scans(self.scans_seen)?;

        let payload = self.read_segment_payload(offset)?;
        if payload.len() < 4 {
            return Err(ImgError::malformed(
                "truncated JPEG SOS header",
                Some(offset),
            ));
        }
        let num_comps = usize::from(payload[0]);
        let expected_len = 1 + 2 * num_comps + 3;
        if num_comps == 0 || num_comps > frame.num_comps || payload.len() != expected_len {
            return Err(ImgError::malformed(
                "invalid JPEG SOS component count or length",
                Some(offset),
            ));
        }

        let mut comps = [ScanComponent {
            comp_idx: 0,
            dc_id: 0,
            ac_id: 0,
        }; MAX_COMPONENTS];
        let mut seen_mask = 0u8;
        let mut hv_sum = 0usize;
        for i in 0..num_comps {
            let cid = payload[1 + 2 * i];
            let td_ta = payload[2 + 2 * i];
            let dc_id = usize::from(td_ta >> 4);
            let ac_id = usize::from(td_ta & 0x0F);
            if dc_id > 3 || ac_id > 3 {
                return Err(ImgError::malformed(
                    "invalid JPEG SOS Huffman table selector",
                    Some(offset),
                ));
            }
            let Some(comp_idx) = frame.comps[..frame.num_comps]
                .iter()
                .position(|c| c.id == cid)
            else {
                return Err(ImgError::malformed(
                    format!("JPEG SOS references unknown component id {cid}"),
                    Some(offset),
                ));
            };
            let bit = 1u8 << comp_idx;
            if (seen_mask & bit) != 0 {
                return Err(ImgError::malformed(
                    format!("duplicate JPEG SOS component id {cid}"),
                    Some(offset),
                ));
            }
            seen_mask |= bit;
            hv_sum += frame.comps[comp_idx].h_samp * frame.comps[comp_idx].v_samp;
            comps[i] = ScanComponent {
                comp_idx,
                dc_id,
                ac_id,
            };
        }
        if num_comps > 1 && hv_sum > 10 {
            return Err(ImgError::malformed(
                "JPEG SOS MCU exceeds 10 data units",
                Some(offset),
            ));
        }

        let tail = 1 + 2 * num_comps;
        let ss = usize::from(payload[tail]);
        let se = usize::from(payload[tail + 1]);
        let ah = u32::from(payload[tail + 2] >> 4);
        let al = u32::from(payload[tail + 2] & 0x0F);

        match frame.mode {
            FrameMode::Baseline | FrameMode::ExtendedSequential => {
                if ss != 0 || se != 63 || ah != 0 || al != 0 {
                    return Err(ImgError::malformed(
                        "invalid JPEG SOS spectral/approximation parameters for sequential scan",
                        Some(offset),
                    ));
                }
            }
            FrameMode::Progressive => {
                if ss > se || se > 63 || ah > 13 || al > 13 {
                    return Err(ImgError::malformed(
                        "invalid JPEG progressive SOS spectral or point-transform range",
                        Some(offset),
                    ));
                }
                if ss == 0 && se != 0 {
                    return Err(ImgError::malformed(
                        "JPEG progressive DC scan must have Se = 0",
                        Some(offset),
                    ));
                }
                if ss > 0 && num_comps != 1 {
                    return Err(ImgError::malformed(
                        "JPEG progressive AC scan must contain exactly one component",
                        Some(offset),
                    ));
                }
                if ah != 0 && ah != al + 1 {
                    return Err(ImgError::malformed(
                        "JPEG progressive refinement scan must satisfy Ah = Al + 1",
                        Some(offset),
                    ));
                }
            }
        }

        Ok(ScanHeader {
            num_comps,
            comps,
            ss,
            se,
            ah,
            al,
        })
    }

    fn require_qt(&self, id: usize) -> ImgResult<&QuantTable> {
        self.qtables[id].as_ref().ok_or_else(|| {
            ImgError::malformed(
                format!("JPEG references undefined quantization table {id}"),
                Some(self.pos as u64),
            )
        })
    }

    fn require_dc(&self, id: usize) -> ImgResult<&DcHuffmanTable> {
        self.dc_tables[id].as_deref().ok_or_else(|| {
            ImgError::malformed(
                format!("JPEG references undefined DC Huffman table {id}"),
                Some(self.pos as u64),
            )
        })
    }

    fn require_ac(&self, id: usize) -> ImgResult<&AcHuffmanTable> {
        self.ac_tables[id].as_deref().ok_or_else(|| {
            ImgError::malformed(
                format!("JPEG references undefined AC Huffman table {id}"),
                Some(self.pos as u64),
            )
        })
    }

    fn decode_sequential_single_scan(
        &mut self,
        frame: &FrameInfo,
        color_model: ColorModel,
        scan: ScanHeader,
        out_bytes: usize,
        base_live: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        // Validate all referenced scan tables before allocating pixel/scratch buffers.
        for sc in &scan.comps[..scan.num_comps] {
            let _ = self.require_dc(sc.dc_id)?;
            let _ = self.require_ac(sc.ac_id)?;
            let _ = self.require_qt(frame.comps[sc.comp_idx].qt_id)?;
        }

        // Fast path 1: single-component grayscale (zero heap scratch).
        if frame.num_comps == 1 {
            budget.check_alloc_bytes(base_live)?;
            let mut out = alloc_zeroed_u8(out_bytes, budget)?;
            self.decode_seq_gray(frame, scan, &mut out)?;
            self.consume_trailing_to_eoi(budget)?;
            return Ok(out);
        }

        // Fast path 2: 3-component 4:4:4 YCbCr/RGB in [0, 1, 2] scan order (zero heap scratch).
        if frame.num_comps == 3
            && frame.max_h == 1
            && frame.max_v == 1
            && scan.comps[0].comp_idx == 0
            && scan.comps[1].comp_idx == 1
            && scan.comps[2].comp_idx == 2
        {
            budget.check_alloc_bytes(base_live)?;
            let mut out = alloc_zeroed_u8(out_bytes, budget)?;
            self.decode_seq_444(frame, color_model, scan, &mut out)?;
            self.consume_trailing_to_eoi(budget)?;
            return Ok(out);
        }

        // General single-scan streaming MCU-row path (4:2:0, 4:2:2, 4:4:0, 4:1:1,
        // arbitrary H/V, reordered SOS components, and 4-component CMYK/YCCK).
        let scratch_bytes = StripRenderer::scratch_bytes(frame)?;
        let total_live = checked_add(base_live, scratch_bytes, "jpeg_seq_live")?;
        budget.check_alloc_bytes(total_live)?;

        let mut out = alloc_cap_u8(out_bytes, budget)?;
        let mut renderer = StripRenderer::new(frame, color_model, budget, self.simd_enabled)?;

        let mut dcs: [Option<&DcHuffmanTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        let mut acs: [Option<&AcHuffmanTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        let mut qts: [Option<&QuantTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        for sc in &scan.comps[..scan.num_comps] {
            dcs[sc.comp_idx] = Some(self.require_dc(sc.dc_id)?);
            acs[sc.comp_idx] = Some(self.require_ac(sc.ac_id)?);
            qts[sc.comp_idx] = Some(self.require_qt(frame.comps[sc.comp_idx].qt_id)?);
        }

        let is_420_ordered = frame.num_comps == 3
            && frame.max_h == 2
            && frame.max_v == 2
            && frame.comps[0].h_samp == 2
            && frame.comps[0].v_samp == 2
            && frame.comps[1].h_samp == 1
            && frame.comps[1].v_samp == 1
            && frame.comps[2].h_samp == 1
            && frame.comps[2].v_samp == 1
            && scan.comps[0].comp_idx == 0
            && scan.comps[1].comp_idx == 1
            && scan.comps[2].comp_idx == 2;

        let mut br = BitReader::new(self.src, self.pos);
        let mut rst = RestartState::new(self.restart_interval);
        let mut dc_pred = [0i32; MAX_COMPONENTS];
        let mut eobrun = 0u32;
        let mut block = [[0i32; 8]; 8];

        let scan_res: Result<(), EntropyError> = if is_420_ordered
            && let (
                Some(dc0),
                Some(dc1),
                Some(dc2),
                Some(ac0),
                Some(ac1),
                Some(ac2),
                Some(qt0),
                Some(qt1),
                Some(qt2),
            ) = (
                dcs[0], dcs[1], dcs[2], acs[0], acs[1], acs[2], qts[0], qts[1], qts[2],
            ) {
            let y_stride = renderer.strides[0];
            let cb_stride = renderer.strides[1];
            let cr_stride = renderer.strides[2];
            let simd = self.simd_enabled;
            (|| {
                #[cfg(not(target_arch = "wasm32"))]
                let mut b0 = [[0i32; 8]; 8];
                #[cfg(not(target_arch = "wasm32"))]
                let mut b1 = [[0i32; 8]; 8];
                #[cfg(not(target_arch = "wasm32"))]
                let mut b2 = [[0i32; 8]; 8];
                #[cfg(not(target_arch = "wasm32"))]
                let mut tiles = [[[0.0f32; 4]; 4]; 4];
                #[cfg(not(target_arch = "wasm32"))]
                let mut up_next = [[0u8; 4096]; 2];
                #[cfg(not(target_arch = "wasm32"))]
                let mut h_cache = [[0u16; 2048]; 4];
                #[cfg(not(target_arch = "wasm32"))]
                let mut planes = [[0u8; 256]; 3];
                for mcu_y in 0..frame.mcus_y {
                    let [y_strip, cb_strip, cr_strip, _] = &mut renderer.strips;
                    for mcu_x in 0..frame.mcus_x {
                        rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                        let yx = mcu_x * 16;
                        let cx = mcu_x * 8;
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            // 2-block ping-pong: overlaps serial INT Huffman decode
                            // with FP/SIMD IDCT in the same ROB while letting the
                            // previous block's 4-byte coeff stores drain before 16B loads.
                            if simd {
                                let s0 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b0,
                                )?;
                                let s1 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b1,
                                )?;
                                idct_and_clear::<true>(
                                    s0,
                                    &mut b0,
                                    &mut y_strip[yx..],
                                    y_stride,
                                    &mut tiles,
                                );
                                let s2 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b0,
                                )?;
                                idct_and_clear::<true>(
                                    s1,
                                    &mut b1,
                                    &mut y_strip[yx + 8..],
                                    y_stride,
                                    &mut tiles,
                                );
                                let s3 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b1,
                                )?;
                                idct_and_clear::<true>(
                                    s2,
                                    &mut b0,
                                    &mut y_strip[8 * y_stride + yx..],
                                    y_stride,
                                    &mut tiles,
                                );
                                let s4 = decode_block_seq(
                                    &mut br,
                                    dc1,
                                    ac1,
                                    &qt1.zz,
                                    &mut dc_pred[1],
                                    &mut b0,
                                )?;
                                idct_and_clear::<true>(
                                    s3,
                                    &mut b1,
                                    &mut y_strip[8 * y_stride + yx + 8..],
                                    y_stride,
                                    &mut tiles,
                                );
                                let s5 = decode_block_seq(
                                    &mut br,
                                    dc2,
                                    ac2,
                                    &qt2.zz,
                                    &mut dc_pred[2],
                                    &mut b1,
                                )?;
                                idct_and_clear::<true>(
                                    s4,
                                    &mut b0,
                                    &mut cb_strip[cx..],
                                    cb_stride,
                                    &mut tiles,
                                );
                                idct_and_clear::<true>(
                                    s5,
                                    &mut b1,
                                    &mut cr_strip[cx..],
                                    cr_stride,
                                    &mut tiles,
                                );
                            } else {
                                let s0 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b0,
                                )?;
                                let s1 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b1,
                                )?;
                                let s2 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b2,
                                )?;
                                idct_and_clear::<false>(
                                    s0,
                                    &mut b0,
                                    &mut y_strip[yx..],
                                    y_stride,
                                    &mut tiles,
                                );
                                let s3 = decode_block_seq(
                                    &mut br,
                                    dc0,
                                    ac0,
                                    &qt0.zz,
                                    &mut dc_pred[0],
                                    &mut b0,
                                )?;
                                idct_and_clear::<false>(
                                    s1,
                                    &mut b1,
                                    &mut y_strip[yx + 8..],
                                    y_stride,
                                    &mut tiles,
                                );
                                let s4 = decode_block_seq(
                                    &mut br,
                                    dc1,
                                    ac1,
                                    &qt1.zz,
                                    &mut dc_pred[1],
                                    &mut b1,
                                )?;
                                idct_and_clear::<false>(
                                    s2,
                                    &mut b2,
                                    &mut y_strip[8 * y_stride + yx..],
                                    y_stride,
                                    &mut tiles,
                                );
                                let s5 = decode_block_seq(
                                    &mut br,
                                    dc2,
                                    ac2,
                                    &qt2.zz,
                                    &mut dc_pred[2],
                                    &mut b2,
                                )?;
                                idct_and_clear::<false>(
                                    s3,
                                    &mut b0,
                                    &mut y_strip[8 * y_stride + yx + 8..],
                                    y_stride,
                                    &mut tiles,
                                );
                                idct_and_clear::<false>(
                                    s4,
                                    &mut b1,
                                    &mut cb_strip[cx..],
                                    cb_stride,
                                    &mut tiles,
                                );
                                idct_and_clear::<false>(
                                    s5,
                                    &mut b2,
                                    &mut cr_strip[cx..],
                                    cr_stride,
                                    &mut tiles,
                                );
                            }
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            decode_and_idct(
                                &mut br,
                                (dc0, ac0, &qt0.zz),
                                &mut dc_pred[0],
                                &mut block,
                                &mut y_strip[yx..],
                                y_stride,
                                simd,
                            )?;
                            decode_and_idct(
                                &mut br,
                                (dc0, ac0, &qt0.zz),
                                &mut dc_pred[0],
                                &mut block,
                                &mut y_strip[yx + 8..],
                                y_stride,
                                simd,
                            )?;
                            decode_and_idct(
                                &mut br,
                                (dc0, ac0, &qt0.zz),
                                &mut dc_pred[0],
                                &mut block,
                                &mut y_strip[8 * y_stride + yx..],
                                y_stride,
                                simd,
                            )?;
                            decode_and_idct(
                                &mut br,
                                (dc0, ac0, &qt0.zz),
                                &mut dc_pred[0],
                                &mut block,
                                &mut y_strip[8 * y_stride + yx + 8..],
                                y_stride,
                                simd,
                            )?;
                            decode_and_idct(
                                &mut br,
                                (dc1, ac1, &qt1.zz),
                                &mut dc_pred[1],
                                &mut block,
                                &mut cb_strip[cx..],
                                cb_stride,
                                simd,
                            )?;
                            decode_and_idct(
                                &mut br,
                                (dc2, ac2, &qt2.zz),
                                &mut dc_pred[2],
                                &mut block,
                                &mut cr_strip[cx..],
                                cr_stride,
                                simd,
                            )?;
                        }
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if !simd {
                        renderer.emit_mcu_row_420_safe(
                            mcu_y,
                            &mut out,
                            &mut up_next,
                            &mut h_cache,
                            &mut planes,
                        );
                    } else {
                        renderer.emit_mcu_row(mcu_y, &mut out);
                    }
                    #[cfg(target_arch = "wasm32")]
                    renderer.emit_mcu_row(mcu_y, &mut out);
                }
                Ok(())
            })()
        } else {
            let mut resolved = [None; MAX_COMPONENTS];
            for (slot, sc) in resolved.iter_mut().zip(&scan.comps[..scan.num_comps]) {
                let ci = sc.comp_idx;
                let (Some(dc), Some(ac), Some(qt)) = (dcs[ci], acs[ci], qts[ci]) else {
                    return Err(ImgError::malformed("missing JPEG scan table", None));
                };
                *slot = Some((ci, dc, ac, &qt.zz));
            }
            (|| {
                for mcu_y in 0..frame.mcus_y {
                    for mcu_x in 0..frame.mcus_x {
                        rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                        for &(ci, dc, ac, qt_zz) in resolved[..scan.num_comps].iter().flatten() {
                            let comp = frame.comps[ci];
                            let stride = renderer.strides[ci];
                            let strip = &mut renderer.strips[ci];
                            for v in 0..comp.v_samp {
                                let row_off = v * 8 * stride;
                                for h in 0..comp.h_samp {
                                    let bx = mcu_x * comp.h_samp + h;
                                    let off = row_off + bx * 8;
                                    decode_and_idct(
                                        &mut br,
                                        (dc, ac, qt_zz),
                                        &mut dc_pred[ci],
                                        &mut block,
                                        &mut strip[off..],
                                        stride,
                                        self.simd_enabled,
                                    )?;
                                }
                            }
                        }
                    }
                    renderer.emit_mcu_row(mcu_y, &mut out);
                }
                Ok(())
            })()
        };
        scan_res.map_err(|e| e.into_img_error(br.pos()))?;

        self.pos = br.finish_scan()?;
        self.consume_trailing_to_eoi(budget)?;
        Ok(out)
    }

    fn decode_seq_gray(
        &mut self,
        frame: &FrameInfo,
        scan: ScanHeader,
        out: &mut [u8],
    ) -> ImgResult<()> {
        let sc = scan.comps[0];
        let dc = self.require_dc(sc.dc_id)?;
        let ac = self.require_ac(sc.ac_id)?;
        let qt = self.require_qt(frame.comps[0].qt_id)?;
        let w = frame.width as usize;
        let h = frame.height as usize;
        let bx_count = frame.comps[0].blocks_x;
        let by_count = frame.comps[0].blocks_y;

        let mut br = BitReader::new(self.src, self.pos);
        let mut rst = RestartState::new(self.restart_interval);
        let mut dc_pred = [0i32; MAX_COMPONENTS];
        let mut eobrun = 0u32;
        let mut block = [[0i32; 8]; 8];
        let mut tmp = [0u8; 64];

        let scan_res: Result<(), EntropyError> = (|| {
            for by in 0..by_count {
                let y0 = by * 8;
                let bh = (h - y0).min(8);
                for bx in 0..bx_count {
                    rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                    let x0 = bx * 8;
                    let bw = (w - x0).min(8);
                    if bw == 8 && bh == 8 {
                        decode_and_idct(
                            &mut br,
                            (dc, ac, &qt.zz),
                            &mut dc_pred[0],
                            &mut block,
                            &mut out[y0 * w + x0..],
                            w,
                            self.simd_enabled,
                        )?;
                    } else {
                        decode_and_idct(
                            &mut br,
                            (dc, ac, &qt.zz),
                            &mut dc_pred[0],
                            &mut block,
                            &mut tmp,
                            8,
                            self.simd_enabled,
                        )?;
                        for r in 0..bh {
                            let dst = &mut out[(y0 + r) * w + x0..(y0 + r) * w + x0 + bw];
                            dst.copy_from_slice(&tmp[r * 8..r * 8 + bw]);
                        }
                    }
                }
            }
            Ok(())
        })();
        scan_res.map_err(|e| e.into_img_error(br.pos()))?;
        self.pos = br.finish_scan()?;
        Ok(())
    }

    fn decode_seq_444(
        &mut self,
        frame: &FrameInfo,
        color_model: ColorModel,
        scan: ScanHeader,
        out: &mut [u8],
    ) -> ImgResult<()> {
        let dc0 = self.require_dc(scan.comps[0].dc_id)?;
        let dc1 = self.require_dc(scan.comps[1].dc_id)?;
        let dc2 = self.require_dc(scan.comps[2].dc_id)?;
        let ac0 = self.require_ac(scan.comps[0].ac_id)?;
        let ac1 = self.require_ac(scan.comps[1].ac_id)?;
        let ac2 = self.require_ac(scan.comps[2].ac_id)?;
        let qt0 = self.require_qt(frame.comps[0].qt_id)?;
        let qt1 = self.require_qt(frame.comps[1].qt_id)?;
        let qt2 = self.require_qt(frame.comps[2].qt_id)?;

        let w = frame.width as usize;
        let h = frame.height as usize;
        let row_stride = w * 3;
        let is_ycbcr = color_model == ColorModel::YCbCr;

        let mut br = BitReader::new(self.src, self.pos);
        let mut rst = RestartState::new(self.restart_interval);
        let mut dc_pred = [0i32; MAX_COMPONENTS];
        let mut eobrun = 0u32;
        let mut block = [[0i32; 8]; 8];
        let mut p0 = [0u8; 64];
        let mut p1 = [0u8; 64];
        let mut p2 = [0u8; 64];
        let mut rgb64 = [0u8; 192];
        let mut rgbx_scratch = [[0u16; 2]; 256];

        let scan_res: Result<(), EntropyError> = (|| {
            for mcu_y in 0..frame.mcus_y {
                let y0 = mcu_y * 8;
                let bh = (h - y0).min(8);
                for mcu_x in 0..frame.mcus_x {
                    rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                    let simd = self.simd_enabled;
                    decode_and_idct(
                        &mut br,
                        (dc0, ac0, &qt0.zz),
                        &mut dc_pred[0],
                        &mut block,
                        &mut p0,
                        8,
                        simd,
                    )?;
                    decode_and_idct(
                        &mut br,
                        (dc1, ac1, &qt1.zz),
                        &mut dc_pred[1],
                        &mut block,
                        &mut p1,
                        8,
                        simd,
                    )?;
                    decode_and_idct(
                        &mut br,
                        (dc2, ac2, &qt2.zz),
                        &mut dc_pred[2],
                        &mut block,
                        &mut p2,
                        8,
                        simd,
                    )?;

                    let x0 = mcu_x * 8;
                    let bw = (w - x0).min(8);
                    if is_ycbcr && bw == 8 && bh == 8 {
                        ycbcr_to_rgb_row_scratch(
                            &p0,
                            &p1,
                            &p2,
                            &mut rgb64,
                            64,
                            simd,
                            &mut rgbx_scratch,
                        );
                        for r in 0..8 {
                            let d = (y0 + r) * row_stride + x0 * 3;
                            out[d..d + 24].copy_from_slice(&rgb64[r * 24..r * 24 + 24]);
                        }
                    } else if is_ycbcr {
                        for r in 0..bh {
                            let s = r * 8;
                            let d = (y0 + r) * row_stride + x0 * 3;
                            ycbcr_to_rgb_row(&p0[s..], &p1[s..], &p2[s..], &mut out[d..], bw, simd);
                        }
                    } else {
                        for r in 0..bh {
                            let s = r * 8;
                            let d = (y0 + r) * row_stride + x0 * 3;
                            rgb_to_rgb_row(&p0[s..], &p1[s..], &p2[s..], &mut out[d..], bw);
                        }
                    }
                }
            }
            Ok(())
        })();
        scan_res.map_err(|e| e.into_img_error(br.pos()))?;
        self.pos = br.finish_scan()?;
        Ok(())
    }

    fn decode_sequential_multi_scan(
        &mut self,
        frame: &FrameInfo,
        color_model: ColorModel,
        first_scan: ScanHeader,
        out_bytes: usize,
        base_live: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        let mut plane_lens = [0usize; MAX_COMPONENTS];
        let mut plane_bytes = 0u64;
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            let pw = (c.blocks_x as u64)
                .checked_mul(8)
                .ok_or_else(|| ImgError::overflow("jpeg_plane_w", None, None))?;
            let ph = (c.blocks_y as u64)
                .checked_mul(8)
                .ok_or_else(|| ImgError::overflow("jpeg_plane_h", None, None))?;
            let sz = pw
                .checked_mul(ph)
                .ok_or_else(|| ImgError::overflow("jpeg_plane_bytes", Some(pw), Some(ph)))?;
            plane_bytes = checked_add(plane_bytes, sz, "jpeg_planes_total")?;
            plane_lens[i] = usize::try_from(sz)
                .map_err(|_| ImgError::overflow("jpeg_plane_usize", Some(sz), None))?;
        }
        let scratch_bytes = StripRenderer::scratch_bytes(frame)?;
        let total_live = checked_add(
            checked_add(base_live, plane_bytes, "jpeg_multiscan_planes")?,
            scratch_bytes,
            "jpeg_multiscan_live",
        )?;
        budget.check_alloc_bytes(total_live)?;

        let mut planes: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        for i in 0..frame.num_comps {
            planes[i] = alloc_zeroed_u8(plane_lens[i], budget)?;
        }

        let mut decoded_mask = 0u8;
        let mut scan = first_scan;
        let mut block = [[0i32; 8]; 8];
        loop {
            for sc in &scan.comps[..scan.num_comps] {
                let bit = 1u8 << sc.comp_idx;
                if (decoded_mask & bit) != 0 {
                    return Err(ImgError::malformed(
                        "duplicate component across sequential JPEG scans",
                        Some(self.pos as u64),
                    ));
                }
                decoded_mask |= bit;
            }

            let mut dcs: [Option<&DcHuffmanTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
            let mut acs: [Option<&AcHuffmanTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
            let mut qts: [Option<&QuantTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
            for sc in &scan.comps[..scan.num_comps] {
                dcs[sc.comp_idx] = Some(self.require_dc(sc.dc_id)?);
                acs[sc.comp_idx] = Some(self.require_ac(sc.ac_id)?);
                qts[sc.comp_idx] = Some(self.require_qt(frame.comps[sc.comp_idx].qt_id)?);
            }

            let mut br = BitReader::new(self.src, self.pos);
            let mut rst = RestartState::new(self.restart_interval);
            let mut dc_pred = [0i32; MAX_COMPONENTS];
            let mut eobrun = 0u32;

            let scan_res: Result<(), EntropyError> = if scan.num_comps == 1 {
                let ci = scan.comps[0].comp_idx;
                let comp = frame.comps[ci];
                let (Some(dc), Some(ac), Some(qt)) = (dcs[ci], acs[ci], qts[ci]) else {
                    return Err(ImgError::malformed("missing JPEG scan table", None));
                };
                let stride = comp.blocks_x * 8;
                let plane = &mut planes[ci];
                (|| {
                    for by in 0..comp.blocks_y {
                        for bx in 0..comp.blocks_x {
                            rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                            let off = by * 8 * stride + bx * 8;
                            decode_and_idct(
                                &mut br,
                                (dc, ac, &qt.zz),
                                &mut dc_pred[ci],
                                &mut block,
                                &mut plane[off..],
                                stride,
                                self.simd_enabled,
                            )?;
                        }
                    }
                    Ok(())
                })()
            } else {
                let mut resolved = [None; MAX_COMPONENTS];
                for (slot, sc) in resolved.iter_mut().zip(&scan.comps[..scan.num_comps]) {
                    let ci = sc.comp_idx;
                    let (Some(dc), Some(ac), Some(qt)) = (dcs[ci], acs[ci], qts[ci]) else {
                        return Err(ImgError::malformed("missing JPEG scan table", None));
                    };
                    *slot = Some((ci, dc, ac, &qt.zz));
                }
                (|| {
                    for mcu_y in 0..frame.mcus_y {
                        for mcu_x in 0..frame.mcus_x {
                            rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                            for &(ci, dc, ac, qt_zz) in resolved[..scan.num_comps].iter().flatten()
                            {
                                let comp = frame.comps[ci];
                                let stride = comp.blocks_x * 8;
                                let plane = &mut planes[ci];
                                for v in 0..comp.v_samp {
                                    let by = mcu_y * comp.v_samp + v;
                                    for h in 0..comp.h_samp {
                                        let bx = mcu_x * comp.h_samp + h;
                                        if bx < comp.blocks_x && by < comp.blocks_y {
                                            let off = by * 8 * stride + bx * 8;
                                            decode_and_idct(
                                                &mut br,
                                                (dc, ac, qt_zz),
                                                &mut dc_pred[ci],
                                                &mut block,
                                                &mut plane[off..],
                                                stride,
                                                self.simd_enabled,
                                            )?;
                                        } else {
                                            let st = decode_block_seq(
                                                &mut br,
                                                dc,
                                                ac,
                                                qt_zz,
                                                &mut dc_pred[ci],
                                                &mut block,
                                            )?;
                                            clear_block_ac(&mut block, st);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })()
            };
            scan_res.map_err(|e| e.into_img_error(br.pos()))?;
            self.pos = br.finish_scan()?;

            if !self.parse_markers_until_sos(budget, false)? {
                break;
            }
            scan = self.read_sos_at_cursor(frame, budget)?;
        }

        let all_mask = (1u8 << frame.num_comps) - 1;
        if decoded_mask != all_mask {
            return Err(ImgError::malformed(
                "sequential JPEG ended before all components were decoded",
                Some(self.pos as u64),
            ));
        }

        let mut out = alloc_cap_u8(out_bytes, budget)?;
        let mut renderer = StripRenderer::new(frame, color_model, budget, self.simd_enabled)?;
        for mcu_y in 0..frame.mcus_y {
            for (ci, comp) in frame.comps[..frame.num_comps].iter().enumerate() {
                let p_stride = comp.blocks_x * 8;
                let s_stride = renderer.strides[ci];
                let cy0 = mcu_y * comp.v_samp * 8;
                let rows = comp.sample_h.saturating_sub(cy0).min(comp.v_samp * 8);
                for r in 0..rows {
                    let src_off = (cy0 + r) * p_stride;
                    let dst_off = r * s_stride;
                    renderer.strips[ci][dst_off..dst_off + comp.sample_w]
                        .copy_from_slice(&planes[ci][src_off..src_off + comp.sample_w]);
                }
            }
            renderer.emit_mcu_row(mcu_y, &mut out);
        }
        Ok(out)
    }

    fn decode_progressive(
        &mut self,
        frame: &FrameInfo,
        color_model: ColorModel,
        first_scan: ScanHeader,
        out_bytes: usize,
        base_live: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        let mut block_counts = [0usize; MAX_COMPONENTS];
        let mut coeff_bytes = 0u64;
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            let count = (c.blocks_x as u64)
                .checked_mul(c.blocks_y as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_prog_blocks", None, None))?;
            let sz = count
                .checked_mul(core::mem::size_of::<[i16; 64]>() as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_prog_coeff_bytes", Some(count), None))?;
            coeff_bytes = checked_add(coeff_bytes, sz, "jpeg_prog_coeffs_total")?;
            block_counts[i] = usize::try_from(count)
                .map_err(|_| ImgError::overflow("jpeg_prog_blocks_usize", Some(count), None))?;
        }
        let scratch_bytes = if frame.num_comps == 1 {
            0
        } else {
            StripRenderer::scratch_bytes(frame)?
        };
        let total_live = checked_add(
            checked_add(base_live, coeff_bytes, "jpeg_prog_base_coeffs")?,
            scratch_bytes,
            "jpeg_prog_live",
        )?;
        budget.check_alloc_bytes(total_live)?;

        let mut coeffs: [Vec<[i16; 64]>; MAX_COMPONENTS] = Default::default();
        for i in 0..frame.num_comps {
            coeffs[i] = alloc_zeroed_blocks(block_counts[i], budget)?;
        }

        let mut dc_seen_mask = 0u8;
        let mut scan = first_scan;
        loop {
            if scan.ss == 0 && scan.ah == 0 {
                for sc in &scan.comps[..scan.num_comps] {
                    dc_seen_mask |= 1u8 << sc.comp_idx;
                }
            }
            self.decode_progressive_scan(frame, &scan, &mut coeffs)?;

            if !self.parse_markers_until_sos(budget, false)? {
                break;
            }
            scan = self.read_sos_at_cursor(frame, budget)?;
        }

        let all_mask = (1u8 << frame.num_comps) - 1;
        if dc_seen_mask != all_mask {
            return Err(ImgError::malformed(
                "progressive JPEG missing initial DC scan for one or more components",
                Some(self.pos as u64),
            ));
        }

        let mut qts: [Option<&QuantTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            qts[i] = Some(self.require_qt(c.qt_id)?);
        }

        if frame.num_comps == 1 {
            let mut out = alloc_zeroed_u8(out_bytes, budget)?;
            let Some(qt) = qts[0] else {
                return Err(ImgError::malformed("missing JPEG quantization table", None));
            };
            let w = frame.width as usize;
            let h = frame.height as usize;
            let comp = frame.comps[0];
            let mut tmp = [0u8; 64];
            for by in 0..comp.blocks_y {
                let y0 = by * 8;
                let bh = (h - y0).min(8);
                for bx in 0..comp.blocks_x {
                    let x0 = bx * 8;
                    let bw = (w - x0).min(8);
                    let blk = &coeffs[0][by * comp.blocks_x + bx];
                    if bw == 8 && bh == 8 {
                        idct_8x8_dequant(
                            blk,
                            &qt.nat,
                            &mut out[y0 * w + x0..],
                            w,
                            self.simd_enabled,
                        );
                    } else {
                        idct_8x8_dequant(blk, &qt.nat, &mut tmp, 8, self.simd_enabled);
                        for r in 0..bh {
                            out[(y0 + r) * w + x0..(y0 + r) * w + x0 + bw]
                                .copy_from_slice(&tmp[r * 8..r * 8 + bw]);
                        }
                    }
                }
            }
            return Ok(out);
        }

        let mut out = alloc_cap_u8(out_bytes, budget)?;
        let mut renderer = StripRenderer::new(frame, color_model, budget, self.simd_enabled)?;
        for mcu_y in 0..frame.mcus_y {
            for (ci, comp) in frame.comps[..frame.num_comps].iter().enumerate() {
                let Some(qt) = qts[ci] else {
                    return Err(ImgError::malformed("missing JPEG quantization table", None));
                };
                let stride = renderer.strides[ci];
                let strip = &mut renderer.strips[ci];
                let c_blocks = &coeffs[ci];
                for v in 0..comp.v_samp {
                    let by = mcu_y * comp.v_samp + v;
                    if by >= comp.blocks_y {
                        break;
                    }
                    let row_off = v * 8 * stride;
                    let blk_row = by * comp.blocks_x;
                    for bx in 0..comp.blocks_x {
                        idct_8x8_dequant(
                            &c_blocks[blk_row + bx],
                            &qt.nat,
                            &mut strip[row_off + bx * 8..],
                            stride,
                            self.simd_enabled,
                        );
                    }
                }
            }
            renderer.emit_mcu_row(mcu_y, &mut out);
        }
        Ok(out)
    }

    fn decode_progressive_scan(
        &mut self,
        frame: &FrameInfo,
        scan: &ScanHeader,
        coeffs: &mut [Vec<[i16; 64]>; MAX_COMPONENTS],
    ) -> ImgResult<()> {
        let mut br = BitReader::new(self.src, self.pos);
        let mut rst = RestartState::new(self.restart_interval);
        let mut dc_pred = [0i32; MAX_COMPONENTS];
        let mut eobrun = 0u32;

        let scan_res: Result<(), EntropyError> = if scan.ss == 0 {
            let is_first = scan.ah == 0;
            if scan.num_comps == 1 {
                let sc = scan.comps[0];
                let ci = sc.comp_idx;
                let c_blocks = &mut coeffs[ci];
                if is_first {
                    let dc = self.require_dc(sc.dc_id)?;
                    (|| {
                        for blk in c_blocks.iter_mut() {
                            rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                            decode_dc_first(&mut br, dc, scan.al, &mut dc_pred[ci], blk)?;
                        }
                        Ok(())
                    })()
                } else {
                    (|| {
                        for blk in c_blocks.iter_mut() {
                            rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                            decode_dc_refine(&mut br, scan.al, blk)?;
                        }
                        Ok(())
                    })()
                }
            } else {
                let mut dcs: [Option<&DcHuffmanTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
                if is_first {
                    for sc in &scan.comps[..scan.num_comps] {
                        dcs[sc.comp_idx] = Some(self.require_dc(sc.dc_id)?);
                    }
                }
                let mut dummy = [0i16; 64];
                (|| {
                    for mcu_y in 0..frame.mcus_y {
                        for mcu_x in 0..frame.mcus_x {
                            rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                            for sc in &scan.comps[..scan.num_comps] {
                                let ci = sc.comp_idx;
                                let comp = frame.comps[ci];
                                let dc_opt = dcs[ci];
                                for v in 0..comp.v_samp {
                                    let by = mcu_y * comp.v_samp + v;
                                    for h in 0..comp.h_samp {
                                        let bx = mcu_x * comp.h_samp + h;
                                        let blk = if bx < comp.blocks_x && by < comp.blocks_y {
                                            &mut coeffs[ci][by * comp.blocks_x + bx]
                                        } else {
                                            &mut dummy
                                        };
                                        if let Some(dc) = dc_opt {
                                            decode_dc_first(
                                                &mut br,
                                                dc,
                                                scan.al,
                                                &mut dc_pred[ci],
                                                blk,
                                            )?;
                                        } else {
                                            decode_dc_refine(&mut br, scan.al, blk)?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })()
            }
        } else {
            let sc = scan.comps[0];
            let ac = self.require_ac(sc.ac_id)?;
            let c_blocks = &mut coeffs[sc.comp_idx];
            (|| {
                if scan.ah == 0 {
                    for blk in c_blocks.iter_mut() {
                        rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                        decode_ac_first(&mut br, ac, scan.ss, scan.se, scan.al, &mut eobrun, blk)?;
                    }
                } else {
                    for blk in c_blocks.iter_mut() {
                        rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                        decode_ac_refine(&mut br, ac, scan.ss, scan.se, scan.al, &mut eobrun, blk)?;
                    }
                }
                Ok(())
            })()
        };
        scan_res.map_err(|e| e.into_img_error(br.pos()))?;

        self.pos = br.finish_scan()?;
        Ok(())
    }

    fn consume_trailing_to_eoi(&mut self, budget: &ResourceBudget) -> ImgResult<()> {
        if self.parse_markers_until_sos(budget, false)? {
            return Err(ImgError::malformed(
                "unexpected extra SOS scan after complete sequential JPEG",
                Some(self.pos as u64),
            ));
        }
        Ok(())
    }
}

/// Streaming single-MCU-row upsampler and color converter with 1-row vertical
/// context for centered `H1V2` / `H2V2` triangle filtering.
struct StripRenderer {
    frame: FrameInfo,
    color_model: ColorModel,
    needs_v_context: bool,
    simd_enabled: bool,
    strides: [usize; MAX_COMPONENTS],
    strips: [Vec<u8>; MAX_COMPONENTS],
    prev_rows: [Vec<u8>; MAX_COMPONENTS],
    up_rows: [Vec<u8>; MAX_COMPONENTS],
    rgbx_scratch: [[u16; 2]; 256],
    rgb_tile: [u8; 768],
}

impl StripRenderer {
    fn layout(frame: &FrameInfo) -> (bool, [usize; MAX_COMPONENTS], [usize; MAX_COMPONENTS]) {
        let mut needs_v_context = false;
        let mut strides = [0usize; MAX_COMPONENTS];
        let mut up_lens = [0usize; MAX_COMPONENTS];
        let w = frame.width as usize;
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            strides[i] = frame.mcus_x * c.h_samp * 8;
            match c.upsample {
                UpsampleKind::Identity => up_lens[i] = 0,
                UpsampleKind::H2V1 => up_lens[i] = c.sample_w * 2,
                UpsampleKind::H1V2 => {
                    needs_v_context = true;
                    up_lens[i] = w;
                }
                UpsampleKind::H2V2 => {
                    needs_v_context = true;
                    up_lens[i] = c.sample_w * 2;
                }
                UpsampleKind::Generic => up_lens[i] = w,
            }
        }
        (needs_v_context, strides, up_lens)
    }

    fn scratch_bytes(frame: &FrameInfo) -> ImgResult<u64> {
        let (needs_v_context, strides, up_lens) = Self::layout(frame);
        let mut total = 0u64;
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            let strip_h = (c.v_samp * 8) as u64;
            let strip_sz = (strides[i] as u64)
                .checked_mul(strip_h)
                .ok_or_else(|| ImgError::overflow("jpeg_strip_bytes", None, None))?;
            total = checked_add(total, strip_sz, "jpeg_strip_total")?;
            if needs_v_context {
                total = checked_add(total, c.sample_w as u64, "jpeg_prev_row_total")?;
            }
            total = checked_add(total, up_lens[i] as u64, "jpeg_up_row_total")?;
        }
        Ok(total)
    }

    fn new(
        frame: &FrameInfo,
        color_model: ColorModel,
        budget: &ResourceBudget,
        simd_enabled: bool,
    ) -> ImgResult<Self> {
        debug_assert_ne!(color_model, ColorModel::Gray);
        let (needs_v_context, strides, up_lens) = Self::layout(frame);
        let mut strips: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        let mut prev_rows: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        let mut up_rows: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            strips[i] = alloc_zeroed_u8(strides[i] * c.v_samp * 8, budget)?;
            if needs_v_context {
                prev_rows[i] = alloc_zeroed_u8(c.sample_w, budget)?;
            }
            if up_lens[i] > 0 {
                up_rows[i] = alloc_zeroed_u8(up_lens[i], budget)?;
            }
        }
        Ok(Self {
            frame: *frame,
            color_model,
            needs_v_context,
            simd_enabled,
            strides,
            strips,
            prev_rows,
            up_rows,
            rgbx_scratch: [[0u16; 2]; 256],
            rgb_tile: [0u8; 768],
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn emit_mcu_row_420_safe(
        &mut self,
        mcu_y: usize,
        out: &mut Vec<u8>,
        up_next: &mut [[u8; 4096]; 2],
        h_cache: &mut [[u16; 2048]; 4],
        planes: &mut [[u8; 256]; 3],
    ) {
        let h = self.frame.height as usize;
        let mcu_h = self.frame.max_v * 8;
        let y0 = mcu_y * mcu_h;
        let has_next = y0 + mcu_h < h;
        if !self.simd_enabled
            && self.needs_v_context
            && self.color_model == ColorModel::YCbCr
            && self.frame.num_comps == 3
            && self.frame.comps[0].upsample == UpsampleKind::Identity
            && self.frame.comps[1].upsample == UpsampleKind::H2V2
            && self.frame.comps[2].upsample == UpsampleKind::H2V2
            && self.frame.comps[1].sample_w == self.frame.comps[2].sample_w
            && (1..=2048).contains(&self.frame.comps[1].sample_w)
            && mcu_h == 16
            && has_next
        {
            let w = self.frame.width as usize;
            let cw = self.frame.comps[1].sample_w;
            let ys = self.strides[0];
            let cbs = self.strides[1];
            let crs = self.strides[2];
            let [cb_next, cr_next] = up_next;
            let [cbl, cbh, crl, crh] = h_cache;
            let (mut cb_ends, mut cr_ends) = if mcu_y > 0 {
                // `h_cache` already holds row 7 of `mcu_y - 1` (since every
                // earlier MCU row also satisfied `has_next` and took this path).
                let [_, up_cb, up_cr, _] = &mut self.up_rows;
                let p_cb = (self.prev_rows[1][0], self.prev_rows[1][cw - 1]);
                let p_cr = (self.prev_rows[2][0], self.prev_rows[2][cw - 1]);
                let e_cb = super::color::h2v2_horiz_step(
                    &self.strips[1][..cw],
                    p_cb,
                    (cbl, cbh),
                    up_cb,
                    cb_next,
                    cw,
                );
                let e_cr = super::color::h2v2_horiz_step(
                    &self.strips[2][..cw],
                    p_cr,
                    (crl, crh),
                    up_cr,
                    cr_next,
                    cw,
                );
                append_ycbcr_safe(
                    &self.prev_rows[0][..w],
                    &up_cb[..w],
                    &up_cr[..w],
                    out,
                    &mut self.rgbx_scratch,
                    &mut self.rgb_tile,
                    planes,
                );
                append_ycbcr_safe(
                    &self.strips[0][..w],
                    &cb_next[..w],
                    &cr_next[..w],
                    out,
                    &mut self.rgbx_scratch,
                    &mut self.rgb_tile,
                    planes,
                );
                (e_cb, e_cr)
            } else {
                self.emit_local_row(0, 0, out);
                let cb0 = &self.strips[1][..cw];
                let cr0 = &self.strips[2][..cw];
                super::color::h2v2_horiz_init(cb0, cbl, cbh, cw);
                super::color::h2v2_horiz_init(cr0, crl, crh, cw);
                ((cb0[0], cb0[cw - 1]), (cr0[0], cr0[cw - 1]))
            };
            let [_, up_cb, up_cr, _] = &mut self.up_rows;
            for lcy in 0..7 {
                cb_ends = super::color::h2v2_horiz_step(
                    &self.strips[1][(lcy + 1) * cbs..(lcy + 1) * cbs + cw],
                    cb_ends,
                    (cbl, cbh),
                    up_cb,
                    cb_next,
                    cw,
                );
                cr_ends = super::color::h2v2_horiz_step(
                    &self.strips[2][(lcy + 1) * crs..(lcy + 1) * crs + cw],
                    cr_ends,
                    (crl, crh),
                    up_cr,
                    cr_next,
                    cw,
                );
                let ly1 = lcy * 2 + 1;
                let ly2 = ly1 + 1;
                append_ycbcr_safe(
                    &self.strips[0][ly1 * ys..ly1 * ys + w],
                    &up_cb[..w],
                    &up_cr[..w],
                    out,
                    &mut self.rgbx_scratch,
                    &mut self.rgb_tile,
                    planes,
                );
                append_ycbcr_safe(
                    &self.strips[0][ly2 * ys..ly2 * ys + w],
                    &cb_next[..w],
                    &cr_next[..w],
                    out,
                    &mut self.rgbx_scratch,
                    &mut self.rgb_tile,
                    planes,
                );
            }
            for (i, c) in self.frame.comps[..3].iter().enumerate() {
                let last_row = c.v_samp * 8 - 1;
                let off = last_row * self.strides[i];
                self.prev_rows[i].copy_from_slice(&self.strips[i][off..off + c.sample_w]);
            }
            return;
        }
        self.emit_mcu_row(mcu_y, out);
    }

    fn emit_mcu_row(&mut self, mcu_y: usize, out: &mut Vec<u8>) {
        let h = self.frame.height as usize;
        let mcu_h = self.frame.max_v * 8;
        let y0 = mcu_y * mcu_h;
        let has_next = y0 + mcu_h < h;

        if self.needs_v_context && mcu_y > 0 {
            self.emit_deferred_prev_row(y0 - 1, out);
        }

        let emit_count = if self.needs_v_context && has_next {
            mcu_h - 1
        } else {
            (h - y0).min(mcu_h)
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            for ly in 0..emit_count {
                self.emit_local_row(mcu_y, ly, out);
            }
        }
        #[cfg(target_arch = "wasm32")]
        for ly in 0..emit_count {
            self.emit_local_row(mcu_y, ly, out);
        }

        if self.needs_v_context && has_next {
            for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
                let last_row = c.v_samp * 8 - 1;
                let off = last_row * self.strides[i];
                self.prev_rows[i].copy_from_slice(&self.strips[i][off..off + c.sample_w]);
            }
        }
    }

    fn emit_deferred_prev_row(&mut self, y: usize, out: &mut Vec<u8>) {
        let w = self.frame.width as usize;
        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            let prev = &self.prev_rows[i];
            match c.upsample {
                UpsampleKind::Identity => {}
                UpsampleKind::H2V1 => upsample_h2v1_row(prev, &mut self.up_rows[i], c.sample_w),
                UpsampleKind::H1V2 => {
                    upsample_h1v2_row(prev, &self.strips[i][..c.sample_w], &mut self.up_rows[i], w);
                }
                UpsampleKind::H2V2 => {
                    upsample_h2v2_row(
                        prev,
                        &self.strips[i][..c.sample_w],
                        &mut self.up_rows[i],
                        c.sample_w,
                        self.simd_enabled,
                    );
                }
                UpsampleKind::Generic => {
                    upsample_generic_row(
                        prev,
                        c.sample_w,
                        c.h_samp,
                        self.frame.max_h,
                        &mut self.up_rows[i],
                        w,
                    );
                }
            }
        }
        let mut rows: [&[u8]; MAX_COMPONENTS] = [&[]; MAX_COMPONENTS];
        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            rows[i] = if c.upsample == UpsampleKind::Identity {
                &self.prev_rows[i]
            } else {
                &self.up_rows[i]
            };
        }
        debug_assert_eq!(out.len(), y * w * 3);
        convert_row_append(
            self.color_model,
            rows,
            out,
            w,
            self.simd_enabled,
            &mut self.rgbx_scratch,
            &mut self.rgb_tile,
        );
    }

    #[inline]
    fn emit_local_row(&mut self, mcu_y: usize, ly: usize, out: &mut Vec<u8>) {
        let w = self.frame.width as usize;
        let mcu_h = self.frame.max_v * 8;
        let y = mcu_y * mcu_h + ly;

        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            let stride = self.strides[i];
            let strip = &self.strips[i];
            match c.upsample {
                UpsampleKind::Identity => {}
                UpsampleKind::H2V1 => {
                    let src = &strip[ly * stride..ly * stride + c.sample_w];
                    upsample_h2v1_row(src, &mut self.up_rows[i], c.sample_w);
                }
                UpsampleKind::H1V2 | UpsampleKind::H2V2 => {
                    let lcy = ly >> 1;
                    let cy0 = mcu_y * c.v_samp * 8;
                    let near = &strip[lcy * stride..lcy * stride + c.sample_w];
                    let far = if (ly & 1) == 0 {
                        if lcy == 0 {
                            if mcu_y == 0 {
                                near
                            } else {
                                &self.prev_rows[i][..c.sample_w]
                            }
                        } else {
                            let off = (lcy - 1) * stride;
                            &strip[off..off + c.sample_w]
                        }
                    } else if cy0 + lcy + 1 < c.sample_h {
                        let off = (lcy + 1) * stride;
                        &strip[off..off + c.sample_w]
                    } else {
                        near
                    };
                    if c.upsample == UpsampleKind::H2V2 {
                        upsample_h2v2_row(
                            near,
                            far,
                            &mut self.up_rows[i],
                            c.sample_w,
                            self.simd_enabled,
                        );
                    } else {
                        upsample_h1v2_row(near, far, &mut self.up_rows[i], w);
                    }
                }
                UpsampleKind::Generic => {
                    let cy0 = mcu_y * c.v_samp * 8;
                    let sy = ((y * c.v_samp) / self.frame.max_v).min(c.sample_h - 1);
                    let lcy = sy - cy0;
                    let src = &strip[lcy * stride..lcy * stride + c.sample_w];
                    upsample_generic_row(
                        src,
                        c.sample_w,
                        c.h_samp,
                        self.frame.max_h,
                        &mut self.up_rows[i],
                        w,
                    );
                }
            }
        }

        let mut rows: [&[u8]; MAX_COMPONENTS] = [&[]; MAX_COMPONENTS];
        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            rows[i] = if c.upsample == UpsampleKind::Identity {
                let off = ly * self.strides[i];
                &self.strips[i][off..off + w]
            } else {
                &self.up_rows[i]
            };
        }
        debug_assert_eq!(out.len(), y * w * 3);
        convert_row_append(
            self.color_model,
            rows,
            out,
            w,
            self.simd_enabled,
            &mut self.rgbx_scratch,
            &mut self.rgb_tile,
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn append_ycbcr_safe(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut Vec<u8>,
    rgbx: &mut [[u16; 2]; 256],
    tile: &mut [u8; 768],
    planes: &mut [[u8; 256]; 3],
) {
    let width = y.len();
    let (yc, yr) = y.as_chunks::<256>();
    let (cbc, _) = cb.as_chunks::<256>();
    let (crc, _) = cr.as_chunks::<256>();
    for ((y256, cb256), cr256) in yc.iter().zip(cbc).zip(crc) {
        super::color::ycbcr_256_append_rgb(y256, cb256, cr256, out, planes);
    }
    let rem = yr.len();
    if rem >= 128
        && let (Some(yt), Some(cbt), Some(crt)) = (
            y.last_chunk::<256>(),
            cb.last_chunk::<256>(),
            cr.last_chunk::<256>(),
        )
    {
        super::color::ycbcr_256_to_rgb(yt, cbt, crt, tile, planes);
        out.extend_from_slice(&tile[(256 - rem) * 3..]);
    } else if rem > 0 {
        let x = width - rem;
        let dst = &mut tile[..rem * 3];
        ycbcr_to_rgb_row_scratch(&y[x..], &cb[x..], &cr[x..], dst, rem, false, rgbx);
        out.extend_from_slice(dst);
    }
}

#[inline]
fn convert_row_append(
    model: ColorModel,
    rows: [&[u8]; MAX_COMPONENTS],
    out: &mut Vec<u8>,
    width: usize,
    simd_enabled: bool,
    rgbx: &mut [[u16; 2]; 256],
    tile: &mut [u8; 768],
) {
    if model == ColorModel::YCbCr && width >= 256 {
        #[cfg(not(target_arch = "wasm32"))]
        if !simd_enabled {
            let mut planes = [[0u8; 256]; 3];
            let (y, cb, cr) = (&rows[0][..width], &rows[1][..width], &rows[2][..width]);
            let (yc, yr) = y.as_chunks::<256>();
            let (cbc, _) = cb.as_chunks::<256>();
            let (crc, _) = cr.as_chunks::<256>();
            for ((y256, cb256), cr256) in yc.iter().zip(cbc).zip(crc) {
                super::color::ycbcr_256_to_rgb(y256, cb256, cr256, tile, &mut planes);
                out.extend_from_slice(tile);
            }
            let rem = yr.len();
            if rem >= 128
                && let (Some(yt), Some(cbt), Some(crt)) = (
                    y.last_chunk::<256>(),
                    cb.last_chunk::<256>(),
                    cr.last_chunk::<256>(),
                )
            {
                super::color::ycbcr_256_to_rgb(yt, cbt, crt, tile, &mut planes);
                out.extend_from_slice(&tile[(256 - rem) * 3..]);
            } else if rem > 0 {
                let x = width - rem;
                let dst = &mut tile[..rem * 3];
                ycbcr_to_rgb_row_scratch(&y[x..], &cb[x..], &cr[x..], dst, rem, false, rgbx);
                out.extend_from_slice(dst);
            }
            return;
        }
        let mut x = 0usize;
        while x + 256 <= width {
            ycbcr_to_rgb_row_scratch(
                &rows[0][x..],
                &rows[1][x..],
                &rows[2][x..],
                tile,
                256,
                simd_enabled,
                rgbx,
            );
            out.extend_from_slice(tile);
            x += 256;
        }
        let rem = width - x;
        if rem >= 128 {
            // Overlap the final 256-pixel tile so the tail stays on the fast
            // fixed-size `ycbcr_256_to_rgbx` + `pack_rgbx_256_to_rgb` path.
            let start = width - 256;
            ycbcr_to_rgb_row_scratch(
                &rows[0][start..],
                &rows[1][start..],
                &rows[2][start..],
                tile,
                256,
                simd_enabled,
                rgbx,
            );
            out.extend_from_slice(&tile[(256 - rem) * 3..]);
        } else if rem > 0 {
            let dst = &mut tile[..rem * 3];
            ycbcr_to_rgb_row_scratch(
                &rows[0][x..],
                &rows[1][x..],
                &rows[2][x..],
                dst,
                rem,
                simd_enabled,
                rgbx,
            );
            out.extend_from_slice(dst);
        }
        return;
    }
    let mut x = 0usize;
    while x < width {
        let n = (width - x).min(256);
        let dst = &mut tile[..n * 3];
        match model {
            ColorModel::Gray => {
                unreachable!("StripRenderer only renders multi-component RGB outputs")
            }
            ColorModel::YCbCr => ycbcr_to_rgb_row_scratch(
                &rows[0][x..],
                &rows[1][x..],
                &rows[2][x..],
                dst,
                n,
                simd_enabled,
                rgbx,
            ),
            ColorModel::Rgb => rgb_to_rgb_row(&rows[0][x..], &rows[1][x..], &rows[2][x..], dst, n),
            ColorModel::Cmyk => cmyk_to_rgb_row(
                [&rows[0][x..], &rows[1][x..], &rows[2][x..], &rows[3][x..]],
                dst,
                n,
            ),
            ColorModel::Ycck => ycck_to_rgb_row(
                [&rows[0][x..], &rows[1][x..], &rows[2][x..], &rows[3][x..]],
                dst,
                n,
            ),
        }
        out.extend_from_slice(dst);
        x += n;
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn clear_block_ac(block_t: &mut [[i32; 8]; 8], status: BlockStatus) {
    match status {
        BlockStatus::DcOnly => {}
        #[cfg(not(target_arch = "wasm32"))]
        BlockStatus::AcBounded(idx_or) if (idx_or & 0b110_110) == 0 => {
            block_t[0][1] = 0;
            block_t[1][0] = 0;
            block_t[1][1] = 0;
        }
        BlockStatus::AcBounded(idx_or) if (idx_or & 0b100_100) == 0 => {
            for col in &mut block_t[..4] {
                col[..4].fill(0);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        BlockStatus::AcBounded(idx_or) if (idx_or & 0b100_000) == 0 => {
            block_t[..4].fill([0i32; 8]);
        }
        BlockStatus::AcBounded(_) | BlockStatus::AcLarge => *block_t = [[0i32; 8]; 8],
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn idct_and_clear<const SIMD: bool>(
    status: BlockStatus,
    block_t: &mut [[i32; 8]; 8],
    out: &mut [u8],
    stride: usize,
    tiles: &mut [[[f32; 4]; 4]; 4],
) {
    match status {
        BlockStatus::DcOnly => idct_8x8_dc_only(block_t[0][0], out, stride),
        BlockStatus::AcBounded(idx_or) => {
            #[cfg(feature = "simd")]
            if SIMD {
                idct_8x8_t_bounded(block_t, idx_or, out, stride, true);
                clear_block_ac(block_t, status);
                return;
            }
            super::idct::idct_8x8_t_bounded_clear(block_t, idx_or, out, stride, tiles);
        }
        BlockStatus::AcLarge => {
            idct_8x8_t_checked(block_t, out, stride, SIMD);
            *block_t = [[0i32; 8]; 8];
        }
    }
}

#[inline]
fn decode_and_idct(
    br: &mut BitReader<'_>,
    tables: (&DcHuffmanTable, &AcHuffmanTable, &[u32; 64]),
    dc_pred: &mut i32,
    block_t: &mut [[i32; 8]; 8],
    out: &mut [u8],
    stride: usize,
    simd_enabled: bool,
) -> Result<(), EntropyError> {
    let status = decode_block_seq(br, tables.0, tables.1, tables.2, dc_pred, block_t)?;
    match status {
        BlockStatus::DcOnly => idct_8x8_dc_only(block_t[0][0], out, stride),
        BlockStatus::AcBounded(idx_or) => {
            idct_8x8_t_bounded(block_t, idx_or, out, stride, simd_enabled);
            clear_block_ac(block_t, status);
        }
        BlockStatus::AcLarge => {
            idct_8x8_t_checked(block_t, out, stride, simd_enabled);
            *block_t = [[0i32; 8]; 8];
        }
    }
    Ok(())
}

#[inline]
fn checked_add(a: u64, b: u64, ctx: &'static str) -> ImgResult<u64> {
    a.checked_add(b)
        .ok_or_else(|| ImgError::overflow(ctx, Some(a), Some(b)))
}

fn alloc_cap_u8(len: usize, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, len as u64)
    })?;
    Ok(v)
}

fn alloc_zeroed_u8(len: usize, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let mut v = alloc_cap_u8(len, budget)?;
    v.resize(len, 0);
    Ok(v)
}

fn alloc_zeroed_blocks(count: usize, budget: &ResourceBudget) -> ImgResult<Vec<[i16; 64]>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            (count as u64).saturating_mul(core::mem::size_of::<[i16; 64]>() as u64),
        )
    })?;
    v.resize(count, [0i16; 64]);
    Ok(v)
}

// Appended at EOF so `wasm32` panic-location line numbers and codegen in
// `minimal` and `web_default` builds remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
mod scaled;
#[cfg(not(target_arch = "wasm32"))]
pub use scaled::JpegScale;
#[cfg(not(target_arch = "wasm32"))]
pub(super) use scaled::orient_interleaved_u8;
