//! Animated AVIF (`avis` / `moov` / `trak`) demuxer and track decoder.

use super::*;

pub(super) const AVIS_TIMESCALE_MS: u32 = 1000;
pub(super) const MAX_ZERO_DURATION_ELST_LOOPS: u32 = 1024;
pub(super) const ISOBMFF_IDENTITY_MATRIX: [u8; 36] = [
    0x00, 0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x01, 0x00, 0x00, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0x40, 0x00, 0x00, 0x00,
];

#[derive(Default)]
pub(super) struct AvisMoov<'a> {
    timescale: Option<u32>,
    duration: u64,
    duration_indefinite: bool,
    has_mvex: bool,
    pub(super) tracks: Vec<AvisTrack<'a>>,
}

#[derive(Clone, Copy)]
struct ElstEntry {
    segment_duration: u64,
    media_time: i64,
}

struct AvisElst {
    repeat: bool,
    entries: Vec<ElstEntry>,
}

struct Av01SampleEntry<'a> {
    width: u32,
    height: u32,
    av1c: Option<&'a [u8]>,
    high_bd: bool,
    nclx: Option<NclxColor>,
    icc: Option<&'a [u8]>,
    aux_urn: Option<&'a str>,
}

enum TrackSampleEntry<'a> {
    Av01(Av01SampleEntry<'a>),
    Other([u8; 4]),
}

struct SttsTable {
    entries: Vec<(u32, u32)>,
    total_samples: u32,
    total_duration: u64,
}

#[derive(Clone, Copy)]
struct StscEntry {
    first_chunk: u32,
    samples_per_chunk: u32,
    sample_desc_index: u32,
}

enum StszTable {
    Constant { size: u32, count: u32 },
    Variable(Vec<u32>),
}

impl StszTable {
    fn count(&self) -> u32 {
        match self {
            Self::Constant { count, .. } => *count,
            Self::Variable(v) => v.len() as u32,
        }
    }

    fn size_at(&self, idx: usize) -> u32 {
        match self {
            Self::Constant { size, .. } => *size,
            Self::Variable(v) => v[idx],
        }
    }
}

#[derive(Default)]
pub(super) struct AvisTrack<'a> {
    track_id: Option<u32>,
    enabled: bool,
    tkhd_duration: u64,
    tkhd_indefinite: bool,
    pub(super) handler_type: Option<[u8; 4]>,
    media_timescale: Option<u32>,
    media_duration: u64,
    tref_auxl: Vec<u32>,
    tref_prem: Vec<u32>,
    total_tref: u32,
    elst: Option<AvisElst>,
    stsd: Option<Vec<TrackSampleEntry<'a>>>,
    stts: Option<SttsTable>,
    stsc: Option<Vec<StscEntry>>,
    stsz: Option<StszTable>,
    chunk_offsets: Option<Vec<u64>>,
}

#[derive(Clone, Copy)]
struct ResolvedSample {
    offset: usize,
    len: usize,
    desc_idx: usize,
    delay_ms: u32,
}

struct MoovParseCtx<'b> {
    src_len: u64,
    budget: &'b ResourceBudget,
    metadata_bytes: u64,
    table_bytes: u64,
}

impl MoovParseCtx<'_> {
    fn charge_table(&mut self, count: u32, elem_size: usize, label: &'static str) -> ImgResult<()> {
        let bytes = u64::from(count)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| {
                ImgError::overflow(label, Some(u64::from(count)), Some(elem_size as u64))
            })?;
        let next = self
            .table_bytes
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow(label, Some(self.table_bytes), Some(bytes)))?;
        self.budget.check_alloc_bytes(next)?;
        self.table_bytes = next;
        Ok(())
    }
}

pub(super) fn parse_moov_box<'a>(
    body: &'a [u8],
    base_offset: u64,
    src_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<AvisMoov<'a>> {
    let mut guard = isobmff::guard_from_budget(budget);
    let moov_start = base_offset.saturating_sub(8);
    let moov_size = (body.len() as u64)
        .checked_add(8)
        .ok_or_else(|| ImgError::overflow("avis_moov_size", Some(body.len() as u64), Some(8)))?;
    let _ = guard.enter_box(moov_start, moov_size, 8)?;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let mut moov = AvisMoov::default();
    let mut pctx = MoovParseCtx {
        src_len,
        budget,
        metadata_bytes: 0,
        table_bytes: 0,
    };
    let mut seen_ids = HashSet::<u64>::new();

    let res = (|| -> ImgResult<()> {
        while !cur.is_empty() {
            let bx = next_box(&mut cur, &mut guard)?;
            let inner = match &bx.fourcc {
                b"mvhd" => {
                    let (ts, dur, indef) = parse_mvhd_or_mdhd(bx.body, bx.body_offset, "mvhd")?;
                    moov.timescale = Some(ts);
                    moov.duration = dur;
                    moov.duration_indefinite = indef;
                    Ok(())
                }
                b"mvex" => {
                    moov.has_mvex = true;
                    Ok(())
                }
                b"trak" => {
                    let mut track = AvisTrack::default();
                    parse_trak_box(bx.body, bx.body_offset, &mut pctx, &mut guard, &mut track)?;
                    let tid = track.track_id.ok_or_else(|| {
                        ImgError::malformed("AVIF trak missing tkhd box", Some(bx.offset))
                    })?;
                    if !seen_ids.insert(u64::from(tid)) {
                        return Err(ImgError::malformed(
                            format!("duplicate AVIF track_id {tid} in moov"),
                            Some(bx.offset),
                        ));
                    }
                    moov.tracks.push(track);
                    budget.check_ifd_entries(u32::try_from(moov.tracks.len()).unwrap_or(u32::MAX))
                }
                _ => Ok(()),
            };
            guard.leave();
            inner?;
        }
        Ok(())
    })();
    guard.leave();
    res?;
    Ok(moov)
}

// ISO/IEC 14496-12 §§8.2.2.3/8.3.2.3 use all-1s for indeterminate duration;
// some muxers also write INT64_MAX in v1 tkhd for infinite repeat.
pub(super) fn is_indefinite_bmff_duration(version: u8, duration: u64) -> bool {
    match version {
        0 => duration == u64::from(u32::MAX),
        1 => duration == u64::MAX || duration == i64::MAX as u64,
        _ => false,
    }
}

fn parse_mvhd_or_mdhd(body: &[u8], base_offset: u64, label: &str) -> ImgResult<(u32, u64, bool)> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    let (timescale, duration) = match version {
        0 => {
            cur.skip(8)?;
            (cur.read_u32_be()?, u64::from(cur.read_u32_be()?))
        }
        1 => {
            cur.skip(16)?;
            (cur.read_u32_be()?, cur.read_u64_be()?)
        }
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF {label} version {other}"),
                Some(base_offset),
            ));
        }
    };
    if timescale == 0 {
        return Err(ImgError::malformed(
            format!("AVIF {label} has zero timescale"),
            Some(base_offset),
        ));
    }
    Ok((
        timescale,
        duration,
        is_indefinite_bmff_duration(version, duration),
    ))
}

fn parse_trak_box<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"tkhd" => parse_tkhd(bx.body, bx.body_offset, pctx.budget, track),
            b"tref" => parse_tref(bx.body, bx.body_offset, pctx, guard, track),
            b"edts" => parse_edts(bx.body, bx.body_offset, pctx, guard, track),
            b"mdia" => parse_mdia(bx.body, bx.body_offset, pctx, guard, track),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_tkhd(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    track: &mut AvisTrack<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let flags = cur.read_array::<3>()?;
    let (track_id, duration) = match version {
        0 => {
            cur.skip(8)?;
            let id = cur.read_u32_be()?;
            cur.skip(4)?;
            (id, u64::from(cur.read_u32_be()?))
        }
        1 => {
            cur.skip(16)?;
            let id = cur.read_u32_be()?;
            cur.skip(4)?;
            (id, cur.read_u64_be()?)
        }
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF tkhd version {other}"),
                Some(base_offset),
            ));
        }
    };
    if track_id == 0 {
        return Err(ImgError::malformed(
            "AVIF tkhd has zero track_id",
            Some(base_offset),
        ));
    }
    cur.skip(52)?;
    let w = cur.read_u32_be()? >> 16;
    let h = cur.read_u32_be()? >> 16;
    if w > 0 && h > 0 {
        budget.check_dimensions(w, h)?;
    }
    track.track_id = Some(track_id);
    track.enabled = (flags[2] & 0x01) != 0;
    track.tkhd_duration = duration;
    track.tkhd_indefinite = is_indefinite_bmff_duration(version, duration);
    Ok(())
}

fn parse_tref(
    body: &[u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            if matches!(&bx.fourcc, b"auxl" | b"prem") {
                if !bx.body.len().is_multiple_of(4) {
                    return Err(ImgError::malformed(
                        "AVIF tref entry length is not a multiple of 4",
                        Some(bx.offset),
                    ));
                }
                let count = u32::try_from(bx.body.len() / 4).unwrap_or(u32::MAX);
                add_ifd_entries(&mut track.total_tref, count, pctx.budget)?;
                pctx.charge_table(count, size_of::<u32>(), "avis_tref_bytes")?;
                let mut rc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                let dst = if &bx.fourcc == b"auxl" {
                    &mut track.tref_auxl
                } else {
                    &mut track.tref_prem
                };
                for _ in 0..count {
                    dst.push(rc.read_u32_be()?);
                }
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_edts(
    body: &[u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = if &bx.fourcc == b"elst" {
            parse_elst(bx.body, bx.body_offset, pctx).map(|e| track.elst = Some(e))
        } else {
            Ok(())
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_elst(body: &[u8], base_offset: u64, pctx: &mut MoovParseCtx<'_>) -> ImgResult<AvisElst> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let flags = cur.read_array::<3>()?;
    let count = cur.read_u32_be()?;
    pctx.budget.check_ifd_entries(count)?;
    let stride = match version {
        0 => 12u64,
        1 => 20u64,
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF elst version {other}"),
                Some(base_offset),
            ));
        }
    };
    check_table_remaining(
        count,
        stride,
        0,
        cur.remaining(),
        "truncated AVIF elst box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<ElstEntry>(), "avis_elst_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let (segment_duration, media_time) = if version == 1 {
            (cur.read_u64_be()?, cur.read_u64_be()? as i64)
        } else {
            (
                u64::from(cur.read_u32_be()?),
                i64::from(cur.read_u32_be()? as i32),
            )
        };
        cur.skip(4)?; // media_rate_integer + media_rate_fraction
        entries.push(ElstEntry {
            segment_duration,
            media_time,
        });
    }
    Ok(AvisElst {
        repeat: (flags[2] & 0x01) != 0,
        entries,
    })
}

fn parse_mdia<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"mdhd" => parse_mvhd_or_mdhd(bx.body, bx.body_offset, "mdhd").map(|(ts, dur, _)| {
                track.media_timescale = Some(ts);
                track.media_duration = dur;
            }),
            b"hdlr" => {
                isobmff::parse_hdlr(bx.body, bx.body_offset).map(|ht| track.handler_type = Some(ht))
            }
            b"minf" => parse_minf(bx.body, bx.body_offset, pctx, guard, track),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_minf<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = if &bx.fourcc == b"stbl" {
            parse_stbl(bx.body, bx.body_offset, pctx, guard, track)
        } else {
            Ok(())
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_stbl<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            match &bx.fourcc {
                b"stsd" => {
                    if track.stsd.is_some() {
                        return Err(ImgError::malformed("duplicate stsd box", Some(bx.offset)));
                    }
                    track.stsd = Some(parse_stsd(bx.body, bx.body_offset, pctx, guard)?);
                }
                b"stts" => {
                    if track.stts.is_some() {
                        return Err(ImgError::malformed("duplicate stts box", Some(bx.offset)));
                    }
                    track.stts = Some(parse_stts(bx.body, bx.body_offset, pctx)?);
                }
                b"stsc" => {
                    if track.stsc.is_some() {
                        return Err(ImgError::malformed("duplicate stsc box", Some(bx.offset)));
                    }
                    track.stsc = Some(parse_stsc(bx.body, bx.body_offset, pctx)?);
                }
                b"stsz" => {
                    if track.stsz.is_some() {
                        return Err(ImgError::malformed("duplicate stsz box", Some(bx.offset)));
                    }
                    track.stsz = Some(parse_stsz(bx.body, bx.body_offset, pctx)?);
                }
                b"stco" | b"co64" => {
                    if track.chunk_offsets.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate stco/co64 box",
                            Some(bx.offset),
                        ));
                    }
                    track.chunk_offsets = Some(parse_chunk_offsets(
                        bx.body,
                        bx.body_offset,
                        &bx.fourcc == b"co64",
                        pctx,
                    )?);
                }
                _ => {}
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_stsd<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
) -> ImgResult<Vec<TrackSampleEntry<'a>>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    cur.skip(4)?;
    let count = cur.read_u32_be()?;
    pctx.budget.check_ifd_entries(count)?;
    check_table_remaining(
        count,
        8,
        0,
        cur.remaining(),
        "truncated AVIF stsd box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<TrackSampleEntry<'_>>(), "avis_stsd_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let bx = next_box(&mut cur, guard)?;
        let res = if &bx.fourcc == b"av01" {
            parse_av01_sample_entry(bx.body, bx.body_offset, pctx, guard)
                .map(TrackSampleEntry::Av01)
        } else {
            Ok(TrackSampleEntry::Other(bx.fourcc))
        };
        guard.leave();
        entries.push(res?);
    }
    Ok(entries)
}

fn parse_av01_sample_entry<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
) -> ImgResult<Av01SampleEntry<'a>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    cur.skip(24)?;
    let width = u32::from(cur.read_u16_be()?);
    let height = u32::from(cur.read_u16_be()?);
    cur.skip(50)?;
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "AVIF av01 sample entry has zero dimension",
            Some(base_offset),
        ));
    }
    pctx.budget.check_dimensions(width, height)?;
    let mut entry = Av01SampleEntry {
        width,
        height,
        av1c: None,
        high_bd: false,
        nclx: None,
        icc: None,
        aux_urn: None,
    };
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            match &bx.fourcc {
                b"av1C" => {
                    if bx.body.len() < 4 {
                        return Err(ImgError::malformed(
                            "truncated AVIF av1C box in stsd",
                            Some(bx.offset),
                        ));
                    }
                    if entry.av1c.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate AVIF av1C box in stsd",
                            Some(bx.offset),
                        ));
                    }
                    let cfg = read_av1c(bx.body)?;
                    entry.high_bd = cfg.bit_depth > 8;
                    entry.av1c = Some(bx.body);
                }
                b"colr" => {
                    match isobmff::parse_colr(
                        bx.body,
                        bx.body_offset,
                        &mut pctx.metadata_bytes,
                        pctx.budget,
                    )? {
                        ColrBox::Nclx(n) => entry.nclx = Some(n),
                        ColrBox::Icc(icc) => entry.icc = Some(icc),
                        ColrBox::Other(_) => {}
                    }
                }
                b"auxi" => {
                    entry.aux_urn = Some(isobmff::parse_urn_full_box(
                        bx.body,
                        bx.offset,
                        "auxi",
                        &mut pctx.metadata_bytes,
                        pctx.budget,
                    )?);
                }
                _ => {}
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(entry)
}

fn parse_stts(body: &[u8], base_offset: u64, pctx: &mut MoovParseCtx<'_>) -> ImgResult<SttsTable> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stts version {version}"),
            Some(base_offset),
        ));
    }
    let count = cur.read_u32_be()?;
    if count > 0 {
        pctx.budget.check_frames(count)?;
    }
    check_table_remaining(
        count,
        8,
        0,
        cur.remaining(),
        "truncated AVIF stts box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<(u32, u32)>(), "avis_stts_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    let mut total_samples = 0u32;
    let mut total_duration = 0u64;
    for _ in 0..count {
        let sc = cur.read_u32_be()?;
        let delta = cur.read_u32_be()?;
        total_samples = total_samples.checked_add(sc).ok_or_else(|| {
            ImgError::overflow(
                "avis_stts_sample_count",
                Some(u64::from(total_samples)),
                Some(u64::from(sc)),
            )
        })?;
        if total_samples > 0 {
            pctx.budget.check_frames(total_samples)?;
        }
        let run_dur = u64::from(sc) * u64::from(delta);
        total_duration = total_duration.checked_add(run_dur).ok_or_else(|| {
            ImgError::overflow("avis_stts_duration", Some(total_duration), Some(run_dur))
        })?;
        if sc > 0 {
            entries.push((sc, delta));
        }
    }
    Ok(SttsTable {
        entries,
        total_samples,
        total_duration,
    })
}

fn parse_stsc(
    body: &[u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
) -> ImgResult<Vec<StscEntry>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stsc version {version}"),
            Some(base_offset),
        ));
    }
    let count = cur.read_u32_be()?;
    if count > 0 {
        pctx.budget.check_frames(count)?;
    }
    check_table_remaining(
        count,
        12,
        0,
        cur.remaining(),
        "truncated AVIF stsc box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<StscEntry>(), "avis_stsc_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    let mut prev_first = 0u32;
    for i in 0..count {
        let first_chunk = cur.read_u32_be()?;
        let samples_per_chunk = cur.read_u32_be()?;
        let sample_desc_index = cur.read_u32_be()?;
        if (i == 0 && first_chunk != 1)
            || first_chunk <= prev_first
            || samples_per_chunk == 0
            || sample_desc_index == 0
        {
            return Err(ImgError::malformed(
                "invalid AVIF stsc entry (non-monotonic first_chunk or zero count/index)",
                Some(base_offset),
            ));
        }
        prev_first = first_chunk;
        entries.push(StscEntry {
            first_chunk,
            samples_per_chunk,
            sample_desc_index,
        });
    }
    Ok(entries)
}

fn parse_stsz(body: &[u8], base_offset: u64, pctx: &mut MoovParseCtx<'_>) -> ImgResult<StszTable> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stsz version {version}"),
            Some(base_offset),
        ));
    }
    let sample_size = cur.read_u32_be()?;
    let sample_count = cur.read_u32_be()?;
    if sample_count > 0 {
        pctx.budget.check_frames(sample_count)?;
    }
    if sample_size != 0 {
        if sample_count > 0 && u64::from(sample_size) > pctx.src_len {
            return Err(ImgError::malformed_bounds(
                "AVIF stsz sample_size exceeds container length",
                Some(base_offset),
                pctx.src_len,
                u64::from(sample_size),
            ));
        }
        return Ok(StszTable::Constant {
            size: sample_size,
            count: sample_count,
        });
    }
    check_table_remaining(
        sample_count,
        4,
        0,
        cur.remaining(),
        "truncated AVIF stsz box",
        Some(base_offset),
    )?;
    pctx.charge_table(sample_count, size_of::<u32>(), "avis_stsz_bytes")?;
    let mut sizes = Vec::with_capacity(sample_count as usize);
    for _ in 0..sample_count {
        let sz = cur.read_u32_be()?;
        if sz == 0 {
            return Err(ImgError::malformed(
                "AVIF stsz contains zero-byte sample",
                Some(base_offset),
            ));
        }
        if u64::from(sz) > pctx.src_len {
            return Err(ImgError::malformed_bounds(
                "AVIF stsz entry_size exceeds container length",
                Some(base_offset),
                pctx.src_len,
                u64::from(sz),
            ));
        }
        sizes.push(sz);
    }
    Ok(StszTable::Variable(sizes))
}

fn parse_chunk_offsets(
    body: &[u8],
    base_offset: u64,
    is_64: bool,
    pctx: &mut MoovParseCtx<'_>,
) -> ImgResult<Vec<u64>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stco/co64 version {version}"),
            Some(base_offset),
        ));
    }
    let count = cur.read_u32_be()?;
    if count > 0 {
        pctx.budget.check_frames(count)?;
    }
    let stride = if is_64 { 8u64 } else { 4u64 };
    check_table_remaining(
        count,
        stride,
        0,
        cur.remaining(),
        "truncated AVIF stco/co64 box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<u64>(), "avis_chunk_offsets_bytes")?;
    let mut offsets = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let off = if is_64 {
            cur.read_u64_be()?
        } else {
            u64::from(cur.read_u32_be()?)
        };
        if off > pctx.src_len {
            return Err(ImgError::malformed_bounds(
                "AVIF chunk offset exceeds container length",
                Some(base_offset),
                pctx.src_len,
                off,
            ));
        }
        offsets.push(off);
    }
    Ok(offsets)
}

fn resolve_track_samples<'a>(
    track: &'a AvisTrack<'a>,
    has_mvex: bool,
    src_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<(&'a [TrackSampleEntry<'a>], Vec<ResolvedSample>, u64)> {
    let timescale = track
        .media_timescale
        .ok_or_else(|| ImgError::malformed("AVIF track missing mdhd box", None))?;
    let stsd = track
        .stsd
        .as_deref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stsd box", None))?;
    let SttsTable {
        entries: stts,
        total_samples: stts_total,
        total_duration: stts_duration,
    } = track
        .stts
        .as_ref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stts box", None))?;
    let stsc = track
        .stsc
        .as_deref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stsc box", None))?;
    let stsz = track
        .stsz
        .as_ref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stsz box", None))?;
    let chunks = track
        .chunk_offsets
        .as_deref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stco/co64 box", None))?;

    let sample_count = stsz.count();
    if sample_count == 0 {
        return if has_mvex {
            Err(ImgError::unsupported(
                "fragmented ISOBMFF/AVIF sequences (mvex/moof) are unsupported",
                None,
            ))
        } else {
            Err(ImgError::malformed(
                "AVIF track contains zero samples",
                None,
            ))
        };
    }
    budget.check_frames(sample_count)?;
    if *stts_total != sample_count {
        return Err(ImgError::malformed_bounds(
            "AVIF stts sample count does not match stsz",
            None,
            u64::from(sample_count),
            u64::from(*stts_total),
        ));
    }
    if stsc.is_empty() || chunks.is_empty() {
        return Err(ImgError::malformed(
            "AVIF track has empty stsc or stco/co64 table",
            None,
        ));
    }
    let num_chunks = chunks.len() as u64;
    let mut mapped_samples = 0u64;
    for (idx, run) in stsc.iter().enumerate() {
        if u64::from(run.first_chunk) > num_chunks {
            return Err(ImgError::malformed_bounds(
                "AVIF stsc first_chunk exceeds chunk table length",
                None,
                num_chunks,
                u64::from(run.first_chunk),
            ));
        }
        let desc_idx = (run.sample_desc_index - 1) as usize;
        match stsd.get(desc_idx) {
            Some(TrackSampleEntry::Av01(_)) => {}
            Some(TrackSampleEntry::Other(fourcc)) => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported AVIF track sample entry `{}`",
                        String::from_utf8_lossy(fourcc)
                    ),
                    None,
                ));
            }
            None => {
                return Err(ImgError::malformed_bounds(
                    "AVIF stsc sample_description_index out of range",
                    None,
                    stsd.len() as u64,
                    u64::from(run.sample_desc_index),
                ));
            }
        }
        let end_chunk = stsc
            .get(idx + 1)
            .map_or(num_chunks + 1, |next| u64::from(next.first_chunk));
        let span = end_chunk - u64::from(run.first_chunk);
        let run_samples = span
            .checked_mul(u64::from(run.samples_per_chunk))
            .ok_or_else(|| {
                ImgError::overflow(
                    "avis_stsc_run_samples",
                    Some(span),
                    Some(u64::from(run.samples_per_chunk)),
                )
            })?;
        mapped_samples = mapped_samples.checked_add(run_samples).ok_or_else(|| {
            ImgError::overflow(
                "avis_stsc_total_samples",
                Some(mapped_samples),
                Some(run_samples),
            )
        })?;
    }
    if mapped_samples != u64::from(sample_count) {
        return Err(ImgError::malformed_bounds(
            "AVIF stsc/stco sample count does not match stsz",
            None,
            u64::from(sample_count),
            mapped_samples,
        ));
    }

    let table_bytes = u64::from(sample_count)
        .checked_mul(std::mem::size_of::<ResolvedSample>() as u64)
        .ok_or_else(|| ImgError::overflow("avis_sample_table_bytes", None, None))?;
    budget.check_alloc_bytes(table_bytes)?;
    let mut samples = Vec::with_capacity(sample_count as usize);
    let mut stsc_idx = 0usize;
    let mut stts_idx = 0usize;
    let mut stts_rem = stts[0].0;
    let ts_u128 = u128::from(timescale);

    for (c_idx, &chunk_off) in chunks.iter().enumerate() {
        let chunk_num = (c_idx + 1) as u32;
        if stsc_idx + 1 < stsc.len() && stsc[stsc_idx + 1].first_chunk == chunk_num {
            stsc_idx += 1;
        }
        let run = stsc[stsc_idx];
        let desc_idx = (run.sample_desc_index - 1) as usize;
        let mut cursor = chunk_off;
        for _ in 0..run.samples_per_chunk {
            let s_idx = samples.len();
            let sz = u64::from(stsz.size_at(s_idx));
            let end = cursor
                .checked_add(sz)
                .ok_or_else(|| ImgError::overflow("avis_sample_end", Some(cursor), Some(sz)))?;
            if end > src_len {
                return Err(ImgError::malformed_bounds(
                    "AVIF sample extends past end of container",
                    Some(cursor),
                    src_len,
                    end,
                ));
            }
            budget.check_chunk_bytes(sz)?;
            while stts_rem == 0 {
                stts_idx += 1;
                stts_rem = stts[stts_idx].0;
            }
            let delta = stts[stts_idx].1;
            stts_rem -= 1;
            let ms_u128 = (u128::from(delta) * 1000 + ts_u128 / 2) / ts_u128;
            let delay_ms = u32::try_from(ms_u128).map_err(|_| {
                ImgError::overflow(
                    "avis_sample_delay_ms",
                    Some(u64::from(delta)),
                    Some(u64::from(timescale)),
                )
            })?;
            samples.push(ResolvedSample {
                offset: usize::try_from(cursor)
                    .map_err(|_| ImgError::overflow("avis_sample_offset", Some(cursor), None))?,
                len: usize::try_from(sz)
                    .map_err(|_| ImgError::overflow("avis_sample_len", Some(sz), None))?,
                desc_idx,
                delay_ms,
            });
            cursor = end;
        }
    }
    Ok((stsd, samples, *stts_duration))
}

fn av01_entry<'a>(
    stsd: &'a [TrackSampleEntry<'a>],
    desc_idx: usize,
) -> ImgResult<&'a Av01SampleEntry<'a>> {
    match stsd.get(desc_idx) {
        Some(TrackSampleEntry::Av01(e)) => Ok(e),
        _ => Err(ImgError::malformed(
            "AVIF sample description is not av01",
            None,
        )),
    }
}

fn track_has_av01(track: &AvisTrack<'_>) -> bool {
    track
        .stsd
        .as_ref()
        .is_some_and(|v| v.iter().any(|e| matches!(e, TrackSampleEntry::Av01(_))))
}

fn select_color_track<'a>(moov: &'a AvisMoov<'a>) -> ImgResult<&'a AvisTrack<'a>> {
    let rank = |t: &AvisTrack<'_>| -> Option<u8> {
        let is_pict = match t.handler_type.as_ref() {
            Some(b"pict") => true,
            Some(b"vide") => false,
            _ => return None,
        };
        let av01 = track_has_av01(t);
        Some(
            (if av01 { 0 } else { 4 })
                + (if is_pict { 0 } else { 2 })
                + (if t.enabled { 0 } else { 1 }),
        )
    };
    let best = moov
        .tracks
        .iter()
        .filter_map(|t| rank(t).map(|r| (r, t)))
        .min_by_key(|&(r, _)| r)
        .map(|(_, t)| t)
        .ok_or_else(|| {
            ImgError::malformed("animated AVIF moov contains no pict/vide track", None)
        })?;
    if !track_has_av01(best)
        && let Some(stsd) = &best.stsd
        && let Some(TrackSampleEntry::Other(fourcc)) = stsd.first()
    {
        return Err(ImgError::unsupported(
            format!(
                "unsupported AVIF track sample entry `{}`",
                String::from_utf8_lossy(fourcc)
            ),
            None,
        ));
    }
    Ok(best)
}

fn find_alpha_track<'a>(moov: &'a AvisMoov<'a>, color_track_id: u32) -> Option<&'a AvisTrack<'a>> {
    moov.tracks.iter().find(|t| {
        t.handler_type.as_ref() == Some(b"auxv")
            && t.tref_auxl.contains(&color_track_id)
            && t.stsd.as_ref().is_some_and(|entries| {
                entries.iter().any(|e| {
                    matches!(
                        e,
                        TrackSampleEntry::Av01(a)
                            if matches!(a.aux_urn, Some(ALPHA_URN_CICP | ALPHA_URN_HEVC))
                    )
                })
            })
    })
}

fn derive_avis_loop_count(
    moov: &AvisMoov<'_>,
    track: &AvisTrack<'_>,
    stts_duration: u64,
) -> LoopCount {
    let Some(ref elst) = track.elst else {
        return LoopCount::Infinite;
    };
    if elst.entries.is_empty() {
        return LoopCount::Infinite;
    }
    let active = elst.entries.iter().filter(|e| e.media_time >= 0).count() as u128;
    if !elst.repeat {
        if active == 0 {
            return LoopCount::ONCE;
        }
        return LoopCount::Finite(u32::try_from(active).unwrap_or(u32::MAX));
    }
    let seg_sum: u128 = elst.entries.iter().fold(0u128, |acc, e| {
        acc.saturating_add(u128::from(e.segment_duration))
    });
    if seg_sum == 0 {
        return LoopCount::Infinite;
    }
    // Prefer the track's own tkhd duration (ISO/IEC 14496-12 §8.3.2.2) over
    // mvhd, since some muxers keep mvhd at a single-pass duration.
    let (track_dur, indefinite) = if track.tkhd_duration > 0 {
        (track.tkhd_duration, track.tkhd_indefinite)
    } else {
        (moov.duration, moov.duration_indefinite)
    };
    if track_dur == 0 || indefinite {
        return LoopCount::Infinite;
    }
    let movie_dur = u128::from(track_dur);
    let plays = if movie_dur > seg_sum {
        let reps = (movie_dur.saturating_add(seg_sum / 2)) / seg_sum;
        reps.saturating_mul(active.max(1))
    } else if elst.entries.len() == 1
        && let (Some(mvhd_ts), Some(mdhd_ts)) = (moov.timescale, track.media_timescale)
    {
        let media_dur = if stts_duration > 0 {
            stts_duration
        } else {
            track.media_duration
        };
        let denom = u128::from(media_dur) * u128::from(mvhd_ts);
        let numer = seg_sum * u128::from(mdhd_ts);
        if denom > 0 && numer > denom {
            (numer.saturating_add(denom / 2)) / denom
        } else {
            1
        }
    } else {
        active.max(1)
    };
    LoopCount::Finite(u32::try_from(plays.max(1)).unwrap_or(u32::MAX))
}

fn charge_sample_bytes(
    acc: &mut u64,
    len: u64,
    src_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let next = acc
        .checked_add(len)
        .ok_or_else(|| ImgError::overflow("avis_total_sample_bytes", Some(*acc), Some(len)))?;
    budget.check_bytes_read(next)?;
    check_ratio(budget, src_len, next)?;
    *acc = next;
    Ok(())
}

struct TrackAv1Decoder {
    channels: u64,
    src_len: u64,
    simd: bool,
    desc_idx: Option<usize>,
    cfg_seq_max_px: Option<u64>,
    seq_max_px: Option<u64>,
    saw_high_bd: bool,
    decoder: Option<Decoder>,
}

impl TrackAv1Decoder {
    fn new(channels: u64, src_len: u64) -> Self {
        Self {
            channels,
            src_len,
            simd: false,
            desc_idx: None,
            cfg_seq_max_px: None,
            seq_max_px: None,
            saw_high_bd: false,
            decoder: None,
        }
    }

    fn with_simd(mut self, simd: bool) -> Self {
        self.simd = simd;
        self
    }

    fn decode_sample(
        &mut self,
        payload: &[u8],
        desc_idx: usize,
        entry: &Av01SampleEntry<'_>,
        budget: &ResourceBudget,
        sample_bytes: &mut u64,
        retain_refs: bool,
    ) -> ImgResult<Picture> {
        let channels = self.channels;
        let src_len = self.src_len;
        let same_desc = self.desc_idx == Some(desc_idx);
        let high_bd = entry.high_bd || (same_desc && self.saw_high_bd);
        let bpp = channels * if high_bd { 2 } else { 1 };
        let px = budget.check_dimensions(entry.width, entry.height)?;
        let est = px
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("avis_frame_est_bytes", Some(px), Some(bpp)))?;
        budget.check_alloc_bytes(est)?;
        check_ratio(budget, src_len, est)?;

        if !same_desc {
            let prev_total = self.decoder.take().map_or(0, |d| d.total_bytes());
            self.desc_idx = None;
            self.saw_high_bd = entry.high_bd;
            let mut cfg_seq_max_px = None;
            let mut dec = match entry.av1c {
                Some(av1c) => {
                    let cfg = read_av1c(av1c)?;
                    if !cfg.config_obus.is_empty() {
                        cfg_seq_max_px = precheck_av1_obus(cfg.config_obus, bpp, src_len, budget)?;
                    }
                    Decoder::from_av1c(av1c, budget)?
                }
                None => Decoder::new(),
            };
            dec.set_simd(self.simd);
            dec.carry_total_bytes(prev_total);
            self.desc_idx = Some(desc_idx);
            self.cfg_seq_max_px = cfg_seq_max_px;
            self.seq_max_px = cfg_seq_max_px;
            self.decoder = Some(dec);
        }

        let payload_seq_px = precheck_av1_obus(payload, bpp, src_len, budget)?;
        let has_seq = payload_seq_px.is_some();
        self.seq_max_px = self.seq_max_px.max(payload_seq_px);
        let Some(seq_px) = self.seq_max_px else {
            return Err(ImgError::malformed(
                "AVIF track sample contains no AV1 sequence header OBU",
                None,
            ));
        };
        let seq_est = seq_px
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("av1_seq_live_bytes", Some(seq_px), Some(bpp)))?;
        budget.check_alloc_bytes(seq_est)?;
        check_ratio(budget, src_len, seq_est)?;

        let dec = self
            .decoder
            .as_mut()
            .ok_or_else(|| ImgError::malformed("AV1 track decoder not initialized", None))?;
        let mut pics = match dec.decode(payload, budget, retain_refs) {
            Ok(p) => p,
            Err(err) if has_seq && !matches!(err, ImgError::BudgetExceeded { .. }) => {
                let prev_total = dec.total_bytes();
                self.decoder = None;
                let mut fresh = match entry.av1c {
                    Some(av1c) => {
                        charge_sample_bytes(sample_bytes, av1c.len() as u64, src_len, budget)?;
                        Decoder::from_av1c(av1c, budget)?
                    }
                    None => Decoder::new(),
                };
                fresh.set_simd(self.simd);
                fresh.carry_total_bytes(prev_total);
                let retried = fresh
                    .decode(payload, budget, retain_refs)
                    .map_err(|retry_err| match retry_err {
                        ImgError::BudgetExceeded { .. } => retry_err,
                        _ => err,
                    })?;
                self.seq_max_px = self.cfg_seq_max_px.max(payload_seq_px);
                self.decoder = Some(fresh);
                retried
            }
            Err(err) => return Err(err),
        };
        if pics.is_empty() {
            return Err(ImgError::malformed(
                "AVIF track sample decoded zero AV1 frames",
                None,
            ));
        }
        let pic = pics.swap_remove(0);
        if !matches!(pic.bit_depth, 8 | 10 | 12) {
            return Err(ImgError::unsupported(
                format!("unsupported AV1 bit depth {}", pic.bit_depth),
                None,
            ));
        }
        let pw = u32::try_from(pic.width)
            .map_err(|_| ImgError::overflow("avis_pic_width", Some(pic.width as u64), None))?;
        let ph = u32::try_from(pic.height)
            .map_err(|_| ImgError::overflow("avis_pic_height", Some(pic.height as u64), None))?;
        if pw != entry.width || ph != entry.height {
            return Err(ImgError::malformed(
                format!(
                    "AVIF track sample entry {}x{} mismatches decoded AV1 frame {pw}x{ph}",
                    entry.width, entry.height
                ),
                None,
            ));
        }
        if pic.bit_depth > 8 {
            self.saw_high_bd = true;
        }
        let actual_bpp = channels * if pic.bit_depth > 8 { 2 } else { 1 };
        let actual_est = px
            .checked_mul(actual_bpp)
            .ok_or_else(|| ImgError::overflow("avis_pic_bytes", Some(px), Some(actual_bpp)))?;
        budget.check_alloc_bytes(actual_est)?;
        check_ratio(budget, src_len, actual_est)?;
        Ok(pic)
    }
}

pub(super) fn decode_avis_tracks(
    src: &[u8],
    moov: &AvisMoov<'_>,
    budget: &ResourceBudget,
    sample_limit: Option<usize>,
    simd_enabled: bool,
) -> ImgResult<ImageSequence> {
    decode_avis_tracks_impl(
        src,
        moov,
        budget,
        sample_limit,
        simd_enabled,
        #[cfg(not(target_arch = "wasm32"))]
        None,
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn decode_avis_tracks_with_bands(
    src: &[u8],
    moov: &AvisMoov<'_>,
    budget: &ResourceBudget,
    sample_limit: Option<usize>,
    simd_enabled: bool,
    parallel: Option<(usize, &crate::sequence::SequenceBandExecutor<'_>)>,
) -> ImgResult<ImageSequence> {
    decode_avis_tracks_impl(src, moov, budget, sample_limit, simd_enabled, parallel)
}

/// Conservative AV1 OBU scanner returning `true` only when `payload` has an
/// inline `OBU_SEQUENCE_HEADER` followed by a single shown `KEY_FRAME`
/// (`show_existing_frame == 0`, `frame_type == 0`, `show_frame == 1`), no
/// extension headers, and no leading `OBU_TILE_GROUP` (no prior ref needed).
#[cfg(not(target_arch = "wasm32"))]
fn is_self_contained_av1_keyframe(payload: &[u8]) -> bool {
    let mut pos = 0usize;
    let mut saw_seq = false;
    let mut reduced_still = false;
    let mut frame_hdrs = 0u32;
    while pos < payload.len() {
        let hdr = payload[pos];
        pos += 1;
        // forbidden == 0, extension == 0, has_size == 1, reserved == 0
        if (hdr & 0x87) != 0x02 {
            return false;
        }
        let obu_type = (hdr >> 3) & 0x0f;
        let mut size = 0u64;
        let mut done = false;
        for k in 0..8 {
            let Some(&b) = payload.get(pos) else {
                return false;
            };
            pos += 1;
            size |= u64::from(b & 0x7f) << (k * 7);
            if (b & 0x80) == 0 {
                done = true;
                break;
            }
        }
        if !done || size > u64::from(u32::MAX) {
            return false;
        }
        let Some(end) = pos.checked_add(size as usize) else {
            return false;
        };
        if end > payload.len() {
            return false;
        }
        let body = &payload[pos..end];
        pos = end;
        match obu_type {
            1 => {
                // OBU_SEQUENCE_HEADER: seq_profile(3), still_picture(1), reduced_still(1)
                if body.is_empty() || frame_hdrs > 0 {
                    return false;
                }
                reduced_still = (body[0] & 0x08) != 0;
                saw_seq = true;
            }
            3 | 6 => {
                // OBU_FRAME_HEADER or OBU_FRAME
                if !saw_seq || frame_hdrs > 0 {
                    return false;
                }
                if !reduced_still {
                    let Some(&b0) = body.first() else {
                        return false;
                    };
                    // show_existing_frame(1)=0, frame_type(2)=00 (KEY_FRAME), show_frame(1)=1
                    if (b0 & 0xf0) != 0x10 {
                        return false;
                    }
                }
                frame_hdrs += 1;
            }
            4 if frame_hdrs == 1 => {}
            2 | 5 | 15 => {}
            _ => return false,
        }
    }
    saw_seq && frame_hdrs == 1
}

fn decode_avis_tracks_impl(
    src: &[u8],
    moov: &AvisMoov<'_>,
    budget: &ResourceBudget,
    sample_limit: Option<usize>,
    simd_enabled: bool,
    #[cfg(not(target_arch = "wasm32"))] parallel: Option<(
        usize,
        &crate::sequence::SequenceBandExecutor<'_>,
    )>,
) -> ImgResult<ImageSequence> {
    #[cfg(feature = "simd")]
    let simd = simd_enabled && libimg_simd::has_hw_av1();
    #[cfg(not(feature = "simd"))]
    let simd = {
        let _ = simd_enabled;
        false
    };
    let src_len = src.len() as u64;
    let color_track = select_color_track(moov)?;
    let color_id = color_track
        .track_id
        .ok_or_else(|| ImgError::malformed("AVIF color track missing track_id", None))?;
    let (color_stsd, color_samples, stts_duration) =
        resolve_track_samples(color_track, moov.has_mvex, src_len, budget)?;

    let alpha_info = if let Some(alpha_track) = find_alpha_track(moov, color_id) {
        let alpha_id = alpha_track
            .track_id
            .ok_or_else(|| ImgError::malformed("AVIF alpha track missing track_id", None))?;
        if alpha_id == color_id {
            return Err(ImgError::CycleDetected {
                offset: 0,
                step: 1,
                depth: 1,
                limit: Some(u64::from(budget.max_recursion_depth)),
            });
        }
        let (alpha_stsd, alpha_samples, _) =
            resolve_track_samples(alpha_track, moov.has_mvex, src_len, budget)?;
        if alpha_samples.len() != color_samples.len() {
            return Err(ImgError::malformed_bounds(
                "AVIF alpha track sample count does not match color track",
                None,
                color_samples.len() as u64,
                alpha_samples.len() as u64,
            ));
        }
        let prem = color_track.tref_prem.contains(&alpha_id);
        Some((alpha_stsd, alpha_samples, prem))
    } else {
        None
    };

    let total_frames = color_samples.len() as u32;
    let decode_count = sample_limit.map_or(color_samples.len(), |l| l.min(color_samples.len()));
    let has_alpha = alpha_info.is_some();
    let out_ch = if has_alpha { 4u64 } else { 3u64 };

    // Pre-check cumulative sample payload bytes (guarding against aliased stco/co64
    // offsets and repeated av1C config OBUs), output bytes, and decompression ratio
    // BEFORE scanning or decoding any frame.
    let mut est_sample_bytes = 0u64;
    let mut prev_color_desc = None;
    let mut prev_alpha_desc = None;
    let mut est_total = 0u64;
    let charge_sample = |acc: &mut u64, len: u64| charge_sample_bytes(acc, len, src_len, budget);
    for (i, cs) in color_samples[..decode_count].iter().enumerate() {
        let ce = av01_entry(color_stsd, cs.desc_idx)?;
        if prev_color_desc != Some(cs.desc_idx) {
            if let Some(av1c) = ce.av1c {
                budget.check_chunk_bytes(av1c.len() as u64)?;
                charge_sample(&mut est_sample_bytes, av1c.len() as u64)?;
            }
            prev_color_desc = Some(cs.desc_idx);
        }
        charge_sample(&mut est_sample_bytes, cs.len as u64)?;
        if let Some((alpha_stsd, ref alpha_samples, _)) = alpha_info {
            let asamp = alpha_samples[i];
            let ae = av01_entry(alpha_stsd, asamp.desc_idx)?;
            if !matches!(ae.aux_urn, Some(ALPHA_URN_CICP | ALPHA_URN_HEVC)) {
                return Err(ImgError::malformed(
                    "AVIF alpha track sample references non-alpha sample entry",
                    None,
                ));
            }
            if (ae.width, ae.height) != (ce.width, ce.height) {
                return Err(ImgError::malformed(
                    format!(
                        "AVIF alpha track dimensions {}x{} do not match color {}x{}",
                        ae.width, ae.height, ce.width, ce.height
                    ),
                    None,
                ));
            }
            if prev_alpha_desc != Some(asamp.desc_idx) {
                if let Some(av1c) = ae.av1c {
                    budget.check_chunk_bytes(av1c.len() as u64)?;
                    charge_sample(&mut est_sample_bytes, av1c.len() as u64)?;
                }
                prev_alpha_desc = Some(asamp.desc_idx);
            }
            charge_sample(&mut est_sample_bytes, asamp.len as u64)?;
        }
        let px = budget.check_dimensions(ce.width, ce.height)?;
        let bpp = out_ch * if ce.high_bd { 2 } else { 1 };
        let frame_bytes = px
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("avis_frame_bytes", Some(px), Some(bpp)))?;
        est_total = est_total.checked_add(frame_bytes).ok_or_else(|| {
            ImgError::overflow("avis_total_frame_bytes", Some(est_total), Some(frame_bytes))
        })?;
        budget.check_alloc_bytes(est_total)?;
        check_ratio(budget, src_len, est_total)?;
    }

    let icc_cache_bytes = (color_stsd.len() as u64)
        .checked_mul(size_of::<Option<Arc<[u8]>>>() as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "avis_icc_cache_bytes",
                Some(color_stsd.len() as u64),
                Some(size_of::<Option<Arc<[u8]>>>() as u64),
            )
        })?;
    budget.check_alloc_bytes(icc_cache_bytes)?;
    let mut icc_cache: Vec<Option<Arc<[u8]>>> = vec![None; color_stsd.len()];
    let mut held_bytes = 0u64;
    let mut held_pixels = 0u64;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some((max_workers, exec)) = parallel
        && decode_count >= 2
        && max_workers >= 2
    {
        let all_kf = (0..decode_count).all(|i| {
            let cs = color_samples[i];
            if !is_self_contained_av1_keyframe(&src[cs.offset..cs.offset + cs.len]) {
                return false;
            }
            if let Some((_, ref alpha_samples, _)) = alpha_info {
                let asamp = alpha_samples[i];
                is_self_contained_av1_keyframe(&src[asamp.offset..asamp.offset + asamp.len])
            } else {
                true
            }
        });
        if all_kf {
            // Pre-populate ICC cache identically to sequential order.
            let mut par_icc_bytes = 0u64;
            for cs in &color_samples[..decode_count] {
                let ce = av01_entry(color_stsd, cs.desc_idx)?;
                if let Some(raw_icc) = ce.icc.filter(|b| !b.is_empty())
                    && icc_cache[cs.desc_idx].is_none()
                {
                    let next =
                        par_icc_bytes
                            .checked_add(raw_icc.len() as u64)
                            .ok_or_else(|| {
                                ImgError::overflow(
                                    "avis_icc_held_bytes",
                                    Some(par_icc_bytes),
                                    Some(raw_icc.len() as u64),
                                )
                            })?;
                    budget.check_alloc_bytes(next)?;
                    par_icc_bytes = next;
                    icc_cache[cs.desc_idx] = Some(Arc::from(raw_icc));
                }
            }
            held_bytes = par_icc_bytes;
            let rem_live = budget.max_live_bytes.saturating_sub(held_bytes);
            let rem_total = budget.max_total_bytes.saturating_sub(est_sample_bytes);
            let per_live = rem_live / (decode_count as u64);
            let per_total = rem_total / (decode_count as u64);
            let min_frame = (est_total / (decode_count as u64)).saturating_add(4096);
            if per_live >= min_frame && per_total >= min_frame {
                let mut worker_budget = budget.clone();
                worker_budget.max_live_bytes = per_live.min(per_total);
                worker_budget.max_total_bytes = per_total;
                let mut slots: Vec<crate::sequence::SequenceBandSlot> =
                    (0..decode_count).map(|_| Default::default()).collect();
                {
                    let mut bands: Vec<&mut [crate::sequence::SequenceBandSlot]> =
                        slots.chunks_mut(1).collect();
                    let icc_ref = &icc_cache;
                    let alpha_ref = &alpha_info;
                    let task = |i: usize,
                                band: &mut [crate::sequence::SequenceBandSlot]|
                     -> ImgResult<()> {
                        let slot = &mut band[0];
                        let mut local_sample_bytes = 0u64;
                        let res = (|| -> ImgResult<ImageFrame> {
                            let cs = color_samples[i];
                            let ce = av01_entry(color_stsd, cs.desc_idx)?;
                            let icc = icc_ref[cs.desc_idx].clone();
                            let mut c_dec = TrackAv1Decoder::new(3, src_len).with_simd(simd);
                            let c_pic = c_dec.decode_sample(
                                &src[cs.offset..cs.offset + cs.len],
                                cs.desc_idx,
                                ce,
                                &worker_budget,
                                &mut local_sample_bytes,
                                false,
                            )?;
                            let c_samples = super::picture_to_rgb_with_simd(&c_pic, ce.nclx, simd)?;
                            let color = DecodedRgb {
                                width: c_pic.width as u32,
                                height: c_pic.height as u32,
                                bit_depth: c_pic.bit_depth,
                                samples: c_samples,
                                tile_grid: None,
                                tile_shape: None,
                                nclx: ce.nclx,
                                icc,
                            };
                            drop(c_pic);
                            let (alpha, is_prem) = if let Some((alpha_stsd, alpha_samples, prem)) =
                                alpha_ref
                            {
                                let asamp = alpha_samples[i];
                                let ae = av01_entry(alpha_stsd, asamp.desc_idx)?;
                                let alpha_budget =
                                    remaining_budget(&worker_budget, color.samples.byte_len())?;
                                let mut a_dec = TrackAv1Decoder::new(1, src_len).with_simd(simd);
                                let a_pic = a_dec.decode_sample(
                                    &src[asamp.offset..asamp.offset + asamp.len],
                                    asamp.desc_idx,
                                    ae,
                                    &alpha_budget,
                                    &mut local_sample_bytes,
                                    false,
                                )?;
                                let full_range = ae.nclx.map_or(a_pic.full_range, |n| n.full_range);
                                let a_samples = picture_to_alpha(&a_pic, full_range);
                                (
                                    Some(DecodedAlpha {
                                        width: a_pic.width as u32,
                                        height: a_pic.height as u32,
                                        bit_depth: a_pic.bit_depth,
                                        samples: a_samples,
                                    }),
                                    *prem,
                                )
                            } else {
                                (None, false)
                            };
                            let spec =
                                build_rgb_spec(&color, alpha.is_some(), is_prem, total_frames)?;
                            worker_budget.check_spec(&spec)?;
                            let out_len = spec.buffer_bytes()?;
                            let caps = build_avif_caps(None, None, color.bit_depth, out_len as u64);
                            let data = compose_rgb_alpha(color, alpha, out_len, &worker_budget)?;
                            Ok(ImageFrame::new(DecodedImage::new(spec, caps, data)?)
                                .with_delay_ms(cs.delay_ms))
                        })();
                        match res {
                            Ok(f) => {
                                slot.frame = Some(f);
                                slot.total_bytes = local_sample_bytes;
                                Ok(())
                            }
                            Err(ImgError::BudgetExceeded { .. }) => {
                                slot.budget_hit = true;
                                Ok(())
                            }
                            Err(e) => Err(e),
                        }
                    };
                    exec(&mut bands, &task)?;
                }
                if !slots.iter().any(|s| s.budget_hit) {
                    let mut par_frames = Vec::with_capacity(decode_count);
                    for slot in slots {
                        if slot.total_bytes > 0 {
                            charge_sample(&mut est_sample_bytes, slot.total_bytes)?;
                        }
                        let f = slot.frame.ok_or_else(|| {
                            ImgError::malformed("AVIF parallel frame slot empty", None)
                        })?;
                        let out_bytes = f.image.data.len() as u64;
                        let next_pixels = held_pixels.checked_add(out_bytes).ok_or_else(|| {
                            ImgError::overflow(
                                "avis_cumulative_pixels",
                                Some(held_pixels),
                                Some(out_bytes),
                            )
                        })?;
                        check_ratio(budget, src_len, next_pixels)?;
                        held_bytes = held_bytes.checked_add(out_bytes).ok_or_else(|| {
                            ImgError::overflow(
                                "avis_cumulative_bytes",
                                Some(held_bytes),
                                Some(out_bytes),
                            )
                        })?;
                        budget.check_alloc_bytes(held_bytes)?;
                        held_pixels = next_pixels;
                        par_frames.push(f);
                    }
                    let loop_count = derive_avis_loop_count(moov, color_track, stts_duration);
                    return Ok(ImageSequence::from_frames(par_frames)?.with_loop_count(loop_count));
                }
            }
        }
    }

    let mut color_dec = TrackAv1Decoder::new(3, src_len).with_simd(simd);
    let mut alpha_dec = TrackAv1Decoder::new(1, src_len).with_simd(simd);
    let mut frames: Vec<ImageFrame> = Vec::with_capacity(decode_count);

    for (i, cs) in color_samples[..decode_count].iter().enumerate() {
        let ce = av01_entry(color_stsd, cs.desc_idx)?;
        let icc = if let Some(raw_icc) = ce.icc.filter(|b| !b.is_empty()) {
            if icc_cache[cs.desc_idx].is_none() {
                let next_held = held_bytes
                    .checked_add(raw_icc.len() as u64)
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "avis_icc_held_bytes",
                            Some(held_bytes),
                            Some(raw_icc.len() as u64),
                        )
                    })?;
                budget.check_alloc_bytes(next_held)?;
                held_bytes = next_held;
                icc_cache[cs.desc_idx] = Some(Arc::from(raw_icc));
            }
            icc_cache[cs.desc_idx].clone()
        } else {
            None
        };

        let frame_budget = if held_bytes > 0 {
            remaining_budget(budget, held_bytes)?
        } else {
            budget.clone()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let retain_refs = i + 1 < decode_count && {
            let next_c = color_samples[i + 1];
            let next_c_kf =
                is_self_contained_av1_keyframe(&src[next_c.offset..next_c.offset + next_c.len]);
            let next_a_kf = match alpha_info {
                Some((_, ref alpha_samples, _)) => {
                    let next_a = alpha_samples[i + 1];
                    is_self_contained_av1_keyframe(&src[next_a.offset..next_a.offset + next_a.len])
                }
                None => true,
            };
            !(next_c_kf && next_a_kf)
        };
        #[cfg(target_arch = "wasm32")]
        let retain_refs = i + 1 < decode_count;
        let c_payload = &src[cs.offset..cs.offset + cs.len];
        #[cfg(not(target_arch = "wasm32"))]
        if i > 0 && !retain_refs && is_self_contained_av1_keyframe(c_payload) {
            let prev_c = color_samples[i - 1];
            let same_c = prev_c.desc_idx == cs.desc_idx
                && crate::sequence::frame_bytes_equal(
                    &src[prev_c.offset..prev_c.offset + prev_c.len],
                    c_payload,
                    simd,
                );
            let same_a = same_c
                && match alpha_info {
                    Some((_, ref alpha_samples, _)) => {
                        let pa = alpha_samples[i - 1];
                        let ca = alpha_samples[i];
                        let ap = &src[ca.offset..ca.offset + ca.len];
                        pa.desc_idx == ca.desc_idx
                            && is_self_contained_av1_keyframe(ap)
                            && crate::sequence::frame_bytes_equal(
                                &src[pa.offset..pa.offset + pa.len],
                                ap,
                                simd,
                            )
                    }
                    None => true,
                };
            if same_a {
                let prev = &frames[i - 1].image;
                frame_budget.check_spec(&prev.spec)?;
                let out_bytes = prev.data.len() as u64;
                let next_pixels = held_pixels.checked_add(out_bytes).ok_or_else(|| {
                    ImgError::overflow("avis_cumulative_pixels", Some(held_pixels), Some(out_bytes))
                })?;
                check_ratio(budget, src_len, next_pixels)?;
                let mut data = Vec::new();
                data.try_reserve_exact(prev.data.len()).map_err(|_| {
                    ImgError::budget_exceeded(
                        libimg_core::BudgetKind::LiveBytes,
                        frame_budget.max_live_bytes,
                        out_bytes,
                    )
                })?;
                data.extend_from_slice(&prev.data);
                held_bytes = held_bytes.checked_add(out_bytes).ok_or_else(|| {
                    ImgError::overflow("avis_cumulative_bytes", Some(held_bytes), Some(out_bytes))
                })?;
                held_pixels = next_pixels;
                let decoded = DecodedImage::new(prev.spec.clone(), prev.capabilities, data)?;
                frames.push(ImageFrame::new(decoded).with_delay_ms(cs.delay_ms));
                continue;
            }
        }
        let c_pic = color_dec.decode_sample(
            c_payload,
            cs.desc_idx,
            ce,
            &frame_budget,
            &mut est_sample_bytes,
            retain_refs,
        )?;
        let c_samples = super::picture_to_rgb_with_simd(&c_pic, ce.nclx, simd)?;
        let color = DecodedRgb {
            width: c_pic.width as u32,
            height: c_pic.height as u32,
            bit_depth: c_pic.bit_depth,
            samples: c_samples,
            tile_grid: None,
            tile_shape: None,
            nclx: ce.nclx,
            icc,
        };
        drop(c_pic);

        let (alpha, is_prem) = if let Some((alpha_stsd, ref alpha_samples, prem)) = alpha_info {
            let asamp = alpha_samples[i];
            let ae = av01_entry(alpha_stsd, asamp.desc_idx)?;
            let alpha_budget = remaining_budget(&frame_budget, color.samples.byte_len())?;
            let a_payload = &src[asamp.offset..asamp.offset + asamp.len];
            let a_pic = alpha_dec.decode_sample(
                a_payload,
                asamp.desc_idx,
                ae,
                &alpha_budget,
                &mut est_sample_bytes,
                retain_refs,
            )?;
            let full_range = ae.nclx.map_or(a_pic.full_range, |n| n.full_range);
            let a_samples = picture_to_alpha(&a_pic, full_range);
            (
                Some(DecodedAlpha {
                    width: a_pic.width as u32,
                    height: a_pic.height as u32,
                    bit_depth: a_pic.bit_depth,
                    samples: a_samples,
                }),
                prem,
            )
        } else {
            (None, false)
        };

        let spec = build_rgb_spec(&color, alpha.is_some(), is_prem, total_frames)?;
        frame_budget.check_spec(&spec)?;
        let out_len = spec.buffer_bytes()?;
        let out_bytes = out_len as u64;
        let next_pixels = held_pixels.checked_add(out_bytes).ok_or_else(|| {
            ImgError::overflow("avis_cumulative_pixels", Some(held_pixels), Some(out_bytes))
        })?;
        check_ratio(budget, src_len, next_pixels)?;
        let caps = build_avif_caps(None, None, color.bit_depth, out_bytes);
        let data = compose_rgb_alpha(color, alpha, out_len, &frame_budget)?;
        held_bytes = held_bytes.checked_add(out_bytes).ok_or_else(|| {
            ImgError::overflow("avis_cumulative_bytes", Some(held_bytes), Some(out_bytes))
        })?;
        held_pixels = next_pixels;
        let decoded = DecodedImage::new(spec, caps, data)?;
        frames.push(ImageFrame::new(decoded).with_delay_ms(cs.delay_ms));
    }

    let loop_count = derive_avis_loop_count(moov, color_track, stts_duration);
    Ok(ImageSequence::from_frames(frames)?.with_loop_count(loop_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_decoder_retry_charges_av1c_bytes() {
        let spec = ImageSpec::new(2, 2, PixelFormat::RGB8).unwrap();
        let still = encode_avif(&spec, &[128u8; 12]).unwrap();
        let base_budget = ResourceBudget::strict();
        let meta = parse_avif_container(&still, &base_budget).unwrap();
        let pid = meta.primary_item_id.unwrap();
        let props = resolve_item_props(&meta, pid).unwrap();
        let av1c = props.av1c.expect("encoded AVIF carries av1C");
        assert!(av1c.len() >= 4);
        let mut payload = read_item_data(&still, &meta, pid, &base_budget)
            .unwrap()
            .into_owned();
        // Append a truncated OBU_FRAME_HEADER (type=3, has_size=1, size=1) so
        // `precheck_av1_obus` still sees the sequence header (`has_seq = true`)
        // while `Decoder::decode` fails and enters the fresh-decoder retry path.
        payload.extend_from_slice(&[0x1a, 0x01, 0xff]);
        assert!(
            precheck_av1_obus(&payload, 3, still.len() as u64, &base_budget)
                .unwrap()
                .is_some()
        );

        let entry = Av01SampleEntry {
            width: 2,
            height: 2,
            av1c: Some(av1c),
            high_bd: false,
            nclx: None,
            icc: None,
            aux_urn: None,
        };

        let mut tight = base_budget.clone();
        tight.max_bytes_read = (av1c.len() as u64) - 1;
        let mut dec = TrackAv1Decoder::new(3, still.len() as u64);
        let mut charged = 0u64;
        let err = dec
            .decode_sample(&payload, 0, &entry, &tight, &mut charged, false)
            .unwrap_err();
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::BytesRead,
                    ..
                }
            ),
            "expected BytesRead BudgetExceeded on av1C retry, got {err:?}"
        );
        assert_eq!(charged, 0);

        let mut exact = base_budget.clone();
        exact.max_bytes_read = av1c.len() as u64;
        let mut dec = TrackAv1Decoder::new(3, still.len() as u64);
        let mut charged = 0u64;
        let err = dec
            .decode_sample(&payload, 0, &entry, &exact, &mut charged, false)
            .unwrap_err();
        assert!(!matches!(err, ImgError::BudgetExceeded { .. }), "{err:?}");
        assert_eq!(charged, av1c.len() as u64);

        let no_av1c = Av01SampleEntry {
            av1c: None,
            ..entry
        };
        let mut dec = TrackAv1Decoder::new(3, still.len() as u64);
        let mut charged = 0u64;
        assert!(
            dec.decode_sample(&payload, 0, &no_av1c, &tight, &mut charged, false)
                .is_err()
        );
        assert_eq!(charged, 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn self_contained_av1_keyframe_scanner_rejects_non_keyframes() {
        fn obu(obu_type: u8, ext: bool, body: &[u8]) -> Vec<u8> {
            let mut out = Vec::with_capacity(3 + body.len());
            let hdr = (obu_type << 3) | if ext { 0x04 } else { 0 } | 0x02;
            out.push(hdr);
            if ext {
                out.push(0x00);
            }
            assert!(body.len() < 128);
            out.push(body.len() as u8);
            out.extend_from_slice(body);
            out
        }

        let td = obu(2, false, &[]);
        let seq = obu(1, false, &[0x00]); // reduced_still_picture_header == 0
        let seq_reduced = obu(1, false, &[0x08]); // reduced_still_picture_header == 1
        let kf_frame = obu(6, false, &[0x10, 0x00]); // show_existing=0, KEY(00), show_frame=1
        let kf_hdr = obu(3, false, &[0x10]);
        let tile_group = obu(4, false, &[0xAA]);
        let meta = obu(5, false, &[0x01]);
        let pad = obu(15, false, &[]);

        // Valid self-contained keyframes.
        assert!(is_self_contained_av1_keyframe(
            &[&td[..], &seq, &kf_frame].concat()
        ));
        assert!(is_self_contained_av1_keyframe(
            &[&td[..], &seq, &meta, &kf_hdr, &tile_group, &pad].concat()
        ));
        assert!(is_self_contained_av1_keyframe(
            &[&seq_reduced[..], &obu(6, false, &[0x00])].concat()
        ));

        // INTER_FRAME (frame_type=01, show_frame=1 -> 0x30), INTRA_ONLY (0x50), SWITCH (0x70).
        for b0 in [0x30u8, 0x50, 0x70] {
            assert!(!is_self_contained_av1_keyframe(
                &[&seq[..], &obu(6, false, &[b0])].concat()
            ));
        }
        // show_existing_frame == 1 (0x80 / 0x90).
        assert!(!is_self_contained_av1_keyframe(
            &[&seq[..], &obu(3, false, &[0x80])].concat()
        ));
        assert!(!is_self_contained_av1_keyframe(
            &[&seq[..], &obu(6, false, &[0x90])].concat()
        ));
        // show_frame == 0 (delayed keyframe -> 0x00).
        assert!(!is_self_contained_av1_keyframe(
            &[&seq[..], &obu(6, false, &[0x00])].concat()
        ));
        // Missing OBU_SEQUENCE_HEADER (and sequence header after frame header).
        assert!(!is_self_contained_av1_keyframe(&kf_frame));
        assert!(!is_self_contained_av1_keyframe(
            &[&td[..], &kf_hdr, &tile_group].concat()
        ));
        assert!(!is_self_contained_av1_keyframe(
            &[&seq[..], &kf_frame, &seq].concat()
        ));
        // Extension header on TD, sequence header, or frame OBU.
        assert!(!is_self_contained_av1_keyframe(
            &[&obu(2, true, &[])[..], &seq, &kf_frame].concat()
        ));
        assert!(!is_self_contained_av1_keyframe(
            &[&obu(1, true, &[0x00])[..], &kf_frame].concat()
        ));
        assert!(!is_self_contained_av1_keyframe(
            &[&seq[..], &obu(6, true, &[0x10])].concat()
        ));
        // Leading OBU_TILE_GROUP (before seq header, or between seq header and frame header).
        assert!(!is_self_contained_av1_keyframe(
            &[&tile_group[..], &seq, &kf_frame].concat()
        ));
        assert!(!is_self_contained_av1_keyframe(
            &[&seq[..], &tile_group, &kf_hdr, &tile_group].concat()
        ));
        // Multiple frame headers, empty payload, or missing size field.
        assert!(!is_self_contained_av1_keyframe(
            &[&seq[..], &kf_frame, &kf_frame].concat()
        ));
        assert!(!is_self_contained_av1_keyframe(&[]));
        assert!(!is_self_contained_av1_keyframe(&[0x08, 0x00]));
    }
}
