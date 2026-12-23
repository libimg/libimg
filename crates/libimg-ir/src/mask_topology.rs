use libimg_core::{ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::mask::{
    AlphaPrecision, AlphaSlab, AlphaSlabVec, BinaryTile, MASK_TILE_EDGE, MASK_TILE_PIXELS, Mask,
    MaskBuilder, RectU32, TileState, TileTag, row_valid_mask,
};

/// Pixel neighborhood connectivity for topology operations (`P3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Connectivity {
    Four,
    Eight,
}

/// Summary statistics for a single connected component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentStats {
    pub id: u32,
    pub area: u64,
    pub bbox: RectU32,
}

#[derive(Debug, Clone, Copy)]
struct TileRun {
    ly: u8,
    x0: u8,
    x1: u8,
    node: u32,
}

#[derive(Debug, Clone)]
enum TileCclEntry {
    Empty,
    Full { node: u32 },
    Runs { runs: Vec<TileRun> },
}

struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new() -> Self {
        Self {
            parent: Vec::new(),
            rank: Vec::new(),
        }
    }

    fn push(&mut self) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        self.rank.push(0);
        id
    }

    fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let rka = self.rank[ra as usize];
        let rkb = self.rank[rb as usize];
        if rka < rkb {
            self.parent[ra as usize] = rb;
        } else if rka > rkb {
            self.parent[rb as usize] = ra;
        } else {
            self.parent[rb as usize] = ra;
            self.rank[ra as usize] = rka.saturating_add(1);
        }
    }
}

/// Connected-component labeling result collapsing `Full` tiles to single super-nodes.
#[derive(Debug, Clone)]
pub struct ConnectedComponents {
    dims: (u32, u32),
    grid: (u32, u32),
    entries: Vec<TileCclEntry>,
    node_to_component: Vec<u32>,
    pub components: Vec<ComponentStats>,
}

impl ConnectedComponents {
    #[inline]
    pub const fn dims(&self) -> (u32, u32) {
        self.dims
    }

    #[inline]
    pub const fn count(&self) -> usize {
        self.components.len()
    }

    /// Lookup 1-based component ID at `(x, y)` (`None` if inactive/out-of-bounds).
    pub fn label_at(&self, x: u32, y: u32) -> Option<u32> {
        if x >= self.dims.0 || y >= self.dims.1 {
            return None;
        }
        let tx = x / MASK_TILE_EDGE;
        let ty = y / MASK_TILE_EDGE;
        let lx = (x % MASK_TILE_EDGE) as u8;
        let ly = (y % MASK_TILE_EDGE) as u8;
        let tidx = (ty as usize) * (self.grid.0 as usize) + (tx as usize);
        match &self.entries[tidx] {
            TileCclEntry::Empty => None,
            TileCclEntry::Full { node, .. } => Some(self.node_to_component[*node as usize]),
            TileCclEntry::Runs { runs } => {
                for r in runs {
                    if r.ly == ly && lx >= r.x0 && lx <= r.x1 {
                        return Some(self.node_to_component[r.node as usize]);
                    }
                }
                None
            }
        }
    }

    /// Materialize a new [`Mask`] keeping only components matching `predicate`.
    pub fn filter_to_mask(
        &self,
        source: &Mask,
        mut keep: impl FnMut(&ComponentStats) -> bool,
        budget: &ResourceBudget,
    ) -> ImgResult<Mask> {
        let mut keep_comp = vec![false; self.components.len() + 1];
        for c in &self.components {
            if keep(c) {
                keep_comp[c.id as usize] = true;
            }
        }
        let mut builder = MaskBuilder::new(self.dims, source.alpha_precision(), budget)?;
        let (cols, rows) = self.grid;
        for ty in 0..rows {
            for tx in 0..cols {
                let tidx = (ty as usize) * (cols as usize) + (tx as usize);
                match &self.entries[tidx] {
                    TileCclEntry::Empty => {}
                    TileCclEntry::Full { node, .. } => {
                        let cid = self.node_to_component[*node as usize];
                        if keep_comp[cid as usize] {
                            builder.set_full(tx, ty);
                        }
                    }
                    TileCclEntry::Runs { runs } => {
                        let src_tag = source.tile_tag(tx, ty);
                        let mut bin = BinaryTile::EMPTY;
                        let mut any = false;
                        for r in runs {
                            let cid = self.node_to_component[r.node as usize];
                            if keep_comp[cid as usize] {
                                any = true;
                                let width = u32::from(r.x1 - r.x0) + 1;
                                let mask_bits = row_valid_mask(width) << u32::from(r.x0);
                                bin.rows[r.ly as usize] |= mask_bits;
                            }
                        }
                        if any {
                            match src_tag.state() {
                                TileState::PartialAlpha => match source.alpha_slab() {
                                    AlphaSlab::U8(slab) => {
                                        let mut out = [0u8; MASK_TILE_PIXELS];
                                        let src_tile = &slab[src_tag.slab_index()];
                                        for ly in 0..64 {
                                            let w = bin.rows[ly];
                                            if w != 0 {
                                                for lx in 0..64 {
                                                    if (w >> lx) & 1 != 0 {
                                                        out[ly * 64 + lx] = src_tile[ly * 64 + lx];
                                                    }
                                                }
                                            }
                                        }
                                        builder.set_alpha_u8(tx, ty, out)?;
                                    }
                                    AlphaSlab::U16(slab) => {
                                        let mut out = [0u16; MASK_TILE_PIXELS];
                                        let src_tile = &slab[src_tag.slab_index()];
                                        for ly in 0..64 {
                                            let w = bin.rows[ly];
                                            if w != 0 {
                                                for lx in 0..64 {
                                                    if (w >> lx) & 1 != 0 {
                                                        out[ly * 64 + lx] = src_tile[ly * 64 + lx];
                                                    }
                                                }
                                            }
                                        }
                                        builder.set_alpha_u16(tx, ty, out)?;
                                    }
                                },
                                _ => builder.set_binary(tx, ty, bin)?,
                            }
                        }
                    }
                }
            }
        }
        builder.build(budget)
    }
}

/// P3: Run/super-node 4- or 8-connected components collapsing `Full` tiles to 1 super-node.
pub fn connected_components(mask: &Mask, conn: Connectivity) -> ConnectedComponents {
    let dims = mask.dims();
    let grid = mask.grid_dims();
    let (cols, rows) = grid;
    let total_tiles = (cols as usize) * (rows as usize);
    let mut uf = UnionFind::new();
    let mut entries = Vec::with_capacity(total_tiles);

    // Track per-node area and bbox before union-find reduction.
    let mut node_area: Vec<u64> = Vec::new();
    let mut node_bbox: Vec<RectU32> = Vec::new();

    for ty in 0..rows {
        let y0 = ty * MASK_TILE_EDGE;
        for tx in 0..cols {
            let x0 = tx * MASK_TILE_EDGE;
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            let tag = mask.tile_tag(tx, ty);
            match tag.state() {
                TileState::Empty => entries.push(TileCclEntry::Empty),
                TileState::Full => {
                    let node = uf.push();
                    let area = (vw as u64) * (vh as u64);
                    let bbox = RectU32 {
                        x: x0,
                        y: y0,
                        width: vw,
                        height: vh,
                    };
                    node_area.push(area);
                    node_bbox.push(bbox);
                    entries.push(TileCclEntry::Full { node });
                }
                TileState::PartialBinary | TileState::PartialAlpha => {
                    let bin = tile_to_binary(mask, tag, vw, vh);
                    let mut runs = Vec::new();
                    let mut prev_row_start = 0usize;
                    let mut prev_row_end = 0usize;

                    for ly in 0..vh {
                        let row_start = runs.len();
                        let mut w = bin.rows[ly as usize];
                        while w != 0 {
                            let start = w.trailing_zeros() as u8;
                            let shifted = w >> start;
                            let len = shifted.trailing_ones() as u8;
                            let end = start + len - 1;
                            let node = uf.push();
                            let r_area = u64::from(len);
                            let r_bbox = RectU32 {
                                x: x0 + u32::from(start),
                                y: y0 + ly,
                                width: u32::from(len),
                                height: 1,
                            };
                            node_area.push(r_area);
                            node_bbox.push(r_bbox);
                            runs.push(TileRun {
                                ly: ly as u8,
                                x0: start,
                                x1: end,
                                node,
                            });
                            let clear = if len >= 64 {
                                u64::MAX
                            } else {
                                ((1u64 << len) - 1) << start
                            };
                            w &= !clear;
                        }
                        let row_end = runs.len();

                        // Union with previous row inside tile.
                        if ly > 0 {
                            for cur in &runs[row_start..row_end] {
                                for prev in &runs[prev_row_start..prev_row_end] {
                                    if runs_touch(prev.x0, prev.x1, cur.x0, cur.x1, conn) {
                                        uf.union(prev.node, cur.node);
                                    }
                                }
                            }
                        }
                        prev_row_start = row_start;
                        prev_row_end = row_end;
                    }
                    entries.push(TileCclEntry::Runs { runs });
                }
            }
        }
    }

    // Stitch across tile seams.
    let diag = matches!(conn, Connectivity::Eight);
    for ty in 0..rows {
        for tx in 0..cols {
            let tidx = (ty as usize) * (cols as usize) + (tx as usize);
            if matches!(entries[tidx], TileCclEntry::Empty) {
                continue;
            }
            // Left neighbor (tx - 1, ty)
            if tx > 0 {
                let lidx = tidx - 1;
                stitch_horizontal(&entries[lidx], &entries[tidx], diag, &mut uf);
            }
            // Top neighbor (tx, ty - 1)
            if ty > 0 {
                let uidx = tidx - (cols as usize);
                stitch_vertical(&entries[uidx], &entries[tidx], diag, &mut uf);
            }
            // Diagonal corners (only for 8-connectivity)
            if diag && ty > 0 {
                if tx > 0 {
                    let ul = (ty as usize - 1) * (cols as usize) + (tx as usize - 1);
                    stitch_corner_br_tl(&entries[ul], &entries[tidx], &mut uf);
                }
                if tx + 1 < cols {
                    let ur = (ty as usize - 1) * (cols as usize) + (tx as usize + 1);
                    stitch_corner_bl_tr(&entries[ur], &entries[tidx], &mut uf);
                }
            }
        }
    }

    // Collapse union-find roots into dense 1-based component IDs.
    let num_nodes = uf.parent.len();
    let mut root_to_cid = vec![0u32; num_nodes];
    let mut node_to_component = vec![0u32; num_nodes];
    let mut components: Vec<ComponentStats> = Vec::new();

    for n in 0..num_nodes {
        let root = uf.find(n as u32) as usize;
        let cid = if root_to_cid[root] == 0 {
            let next_id = (components.len() as u32) + 1;
            root_to_cid[root] = next_id;
            components.push(ComponentStats {
                id: next_id,
                area: 0,
                bbox: RectU32::EMPTY,
            });
            next_id
        } else {
            root_to_cid[root]
        };
        node_to_component[n] = cid;
        let comp = &mut components[(cid - 1) as usize];
        comp.area += node_area[n];
        comp.bbox = comp.bbox.union(node_bbox[n]);
    }

    ConnectedComponents {
        dims,
        grid,
        entries,
        node_to_component,
        components,
    }
}

#[inline]
fn runs_touch(ax0: u8, ax1: u8, bx0: u8, bx1: u8, conn: Connectivity) -> bool {
    match conn {
        Connectivity::Four => ax0 <= bx1 && bx0 <= ax1,
        Connectivity::Eight => {
            u16::from(ax0) <= u16::from(bx1) + 1 && u16::from(bx0) <= u16::from(ax1) + 1
        }
    }
}

fn stitch_horizontal(left: &TileCclEntry, right: &TileCclEntry, diag: bool, uf: &mut UnionFind) {
    match (left, right) {
        (TileCclEntry::Empty, _) | (_, TileCclEntry::Empty) => {}
        (TileCclEntry::Full { node: a, .. }, TileCclEntry::Full { node: b, .. }) => {
            uf.union(*a, *b);
        }
        (TileCclEntry::Full { node: full_n, .. }, TileCclEntry::Runs { runs }) => {
            for r in runs {
                if r.x0 == 0 {
                    uf.union(*full_n, r.node);
                }
            }
        }
        (TileCclEntry::Runs { runs }, TileCclEntry::Full { node: full_n, .. }) => {
            for r in runs {
                if r.x1 == 63 {
                    uf.union(r.node, *full_n);
                }
            }
        }
        (TileCclEntry::Runs { runs: lruns }, TileCclEntry::Runs { runs: rruns }) => {
            for l in lruns {
                if l.x1 != 63 {
                    continue;
                }
                for r in rruns {
                    if r.x0 != 0 {
                        continue;
                    }
                    let dy = l.ly.abs_diff(r.ly);
                    if dy == 0 || (diag && dy == 1) {
                        uf.union(l.node, r.node);
                    }
                }
            }
        }
    }
}

fn stitch_vertical(top: &TileCclEntry, bottom: &TileCclEntry, diag: bool, uf: &mut UnionFind) {
    match (top, bottom) {
        (TileCclEntry::Empty, _) | (_, TileCclEntry::Empty) => {}
        (TileCclEntry::Full { node: a, .. }, TileCclEntry::Full { node: b, .. }) => {
            uf.union(*a, *b);
        }
        (TileCclEntry::Full { node: full_n, .. }, TileCclEntry::Runs { runs }) => {
            for r in runs {
                if r.ly == 0 {
                    uf.union(*full_n, r.node);
                }
            }
        }
        (TileCclEntry::Runs { runs }, TileCclEntry::Full { node: full_n, .. }) => {
            for r in runs {
                if r.ly == 63 {
                    uf.union(r.node, *full_n);
                }
            }
        }
        (TileCclEntry::Runs { runs: truns }, TileCclEntry::Runs { runs: bruns }) => {
            let conn = if diag {
                Connectivity::Eight
            } else {
                Connectivity::Four
            };
            for t in truns {
                if t.ly != 63 {
                    continue;
                }
                for b in bruns {
                    if b.ly != 0 {
                        continue;
                    }
                    if runs_touch(t.x0, t.x1, b.x0, b.x1, conn) {
                        uf.union(t.node, b.node);
                    }
                }
            }
        }
    }
}

fn stitch_corner_br_tl(top_left: &TileCclEntry, cur: &TileCclEntry, uf: &mut UnionFind) {
    let n_tl = match top_left {
        TileCclEntry::Full { node, .. } => Some(*node),
        TileCclEntry::Runs { runs } => runs
            .iter()
            .find(|r| r.ly == 63 && r.x1 == 63)
            .map(|r| r.node),
        TileCclEntry::Empty => None,
    };
    let n_cur = match cur {
        TileCclEntry::Full { node, .. } => Some(*node),
        TileCclEntry::Runs { runs } => runs.iter().find(|r| r.ly == 0 && r.x0 == 0).map(|r| r.node),
        TileCclEntry::Empty => None,
    };
    if let (Some(a), Some(b)) = (n_tl, n_cur) {
        uf.union(a, b);
    }
}

fn stitch_corner_bl_tr(top_right: &TileCclEntry, cur: &TileCclEntry, uf: &mut UnionFind) {
    let n_tr = match top_right {
        TileCclEntry::Full { node, .. } => Some(*node),
        TileCclEntry::Runs { runs } => runs
            .iter()
            .find(|r| r.ly == 63 && r.x0 == 0)
            .map(|r| r.node),
        TileCclEntry::Empty => None,
    };
    let n_cur = match cur {
        TileCclEntry::Full { node, .. } => Some(*node),
        TileCclEntry::Runs { runs } => runs
            .iter()
            .find(|r| r.ly == 0 && r.x1 == 63)
            .map(|r| r.node),
        TileCclEntry::Empty => None,
    };
    if let (Some(a), Some(b)) = (n_tr, n_cur) {
        uf.union(a, b);
    }
}

pub(crate) fn tile_to_binary(mask: &Mask, tag: TileTag, vw: u32, vh: u32) -> BinaryTile {
    match tag.state() {
        TileState::Empty => BinaryTile::EMPTY,
        TileState::Full => {
            let mut b = BinaryTile::FULL;
            b.mask_to_bounds(vw, vh);
            b
        }
        TileState::PartialBinary => {
            let mut b = mask.binary_slab()[tag.slab_index()];
            b.mask_to_bounds(vw, vh);
            b
        }
        TileState::PartialAlpha => {
            let mut b = BinaryTile::EMPTY;
            let row_mask = row_valid_mask(vw);
            match mask.alpha_slab() {
                AlphaSlab::U8(slab) => {
                    let tile = &slab[tag.slab_index()];
                    for ly in 0..(vh as usize) {
                        let mut bits = 0u64;
                        for lx in 0..(vw as usize) {
                            if tile[ly * 64 + lx] > 0 {
                                bits |= 1u64 << lx;
                            }
                        }
                        b.rows[ly] = bits & row_mask;
                    }
                }
                AlphaSlab::U16(slab) => {
                    let tile = &slab[tag.slab_index()];
                    for ly in 0..(vh as usize) {
                        let mut bits = 0u64;
                        for lx in 0..(vw as usize) {
                            if tile[ly * 64 + lx] > 0 {
                                bits |= 1u64 << lx;
                            }
                        }
                        b.rows[ly] = bits & row_mask;
                    }
                }
            }
            b
        }
    }
}

/// P3: Retain only connected components whose pixel area lies within `[min_area, max_area]`.
pub fn filter_islands(
    mask: &Mask,
    conn: Connectivity,
    min_area: u64,
    max_area: u64,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    let ccl = connected_components(mask, conn);
    ccl.filter_to_mask(mask, |c| c.area >= min_area && c.area <= max_area, budget)
}

/// P3: Split connected components into one [`Mask`] per island.
pub fn split_islands(
    mask: &Mask,
    conn: Connectivity,
    budget: &ResourceBudget,
) -> ImgResult<Vec<Mask>> {
    let ccl = connected_components(mask, conn);
    let mut out = Vec::with_capacity(ccl.components.len());
    for comp in &ccl.components {
        let target_id = comp.id;
        out.push(ccl.filter_to_mask(mask, |c| c.id == target_id, budget)?);
    }
    Ok(out)
}

/// P3: Fill enclosed interior holes using background CCL against image boundaries.
pub fn fill_holes(mask: &Mask, conn: Connectivity, budget: &ResourceBudget) -> ImgResult<Mask> {
    if mask.is_empty() {
        return Ok(mask.clone());
    }
    let bg_conn = match conn {
        Connectivity::Four => Connectivity::Eight,
        Connectivity::Eight => Connectivity::Four,
    };
    let inv = crate::mask_ops::invert(mask, budget)?;
    let bg_ccl = connected_components(&inv, bg_conn);
    let (w, h) = mask.dims();
    let exterior = bg_ccl.filter_to_mask(
        &inv,
        |c| {
            c.bbox.x == 0
                || c.bbox.y == 0
                || c.bbox.right_saturating() == w
                || c.bbox.bottom_saturating() == h
        },
        budget,
    )?;
    // Filled mask = invert(exterior) — wait: for PartialAlpha, keep original alpha on active pixels
    // and set interior holes (where !exterior && mask == 0) to Full!
    let filled_support = crate::mask_ops::invert(&exterior, budget)?;
    crate::mask_ops::union(mask, &filled_support, budget)
}

/// P3: Extract the 1-pixel inner boundary of active regions (`support & !erode(support, 1, 1)`).
pub fn boundary(mask: &Mask, conn: Connectivity, budget: &ResourceBudget) -> ImgResult<Mask> {
    if mask.is_empty() {
        return Mask::new_empty(mask.dims(), mask.alpha_precision(), budget);
    }
    // 4-connected boundary checks 4 neighbors (erode binary support with 4-connected cross);
    // 8-connected boundary checks 8 neighbors (erode binary support with 3x3 box).
    let support = crate::mask_ops::threshold(mask, 1, budget)?;
    let eroded = match conn {
        Connectivity::Four => erode_cross1(&support, budget)?,
        Connectivity::Eight => erode(&support, 1, 1, budget)?,
    };
    crate::mask_ops::difference(&support, &eroded, budget)
}

fn erode_cross1(mask: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    let (w, h) = mask.dims();
    let (cols, rows) = mask.grid_dims();
    let mut builder = MaskBuilder::new((w, h), AlphaPrecision::U8, budget)?;
    for ty in 0..rows {
        for tx in 0..cols {
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            let center = mask.tile_tag(tx, ty);
            if center.is_empty() {
                continue;
            }
            let c = tile_to_binary(mask, center, vw, vh);
            let l = if tx > 0 {
                tile_to_binary(mask, mask.tile_tag(tx - 1, ty), 64, vh)
            } else {
                BinaryTile::EMPTY
            };
            let r = if tx + 1 < cols {
                let (rw, _) = mask.tile_valid_dims(tx + 1, ty);
                tile_to_binary(mask, mask.tile_tag(tx + 1, ty), rw, vh)
            } else {
                BinaryTile::EMPTY
            };
            let u = if ty > 0 {
                tile_to_binary(mask, mask.tile_tag(tx, ty - 1), vw, 64)
            } else {
                BinaryTile::EMPTY
            };
            let d = if ty + 1 < rows {
                let (_, dh) = mask.tile_valid_dims(tx, ty + 1);
                tile_to_binary(mask, mask.tile_tag(tx, ty + 1), vw, dh)
            } else {
                BinaryTile::EMPTY
            };

            let mut out = BinaryTile::EMPTY;
            let row_mask = row_valid_mask(vw);
            for ly in 0..(vh as usize) {
                let cur = c.rows[ly];
                let left_bit = (l.rows[ly] >> 63) & 1;
                let right_bit = (r.rows[ly] & 1) << 63;
                let sh_left = (cur << 1) | left_bit;
                let sh_right = (cur >> 1) | right_bit;
                let up_row = if ly > 0 { c.rows[ly - 1] } else { u.rows[63] };
                let dn_row = if ly + 1 < vh as usize {
                    c.rows[ly + 1]
                } else if ty + 1 < rows && ly == 63 {
                    d.rows[0]
                } else {
                    0
                };
                out.rows[ly] = cur & sh_left & sh_right & up_row & dn_row & row_mask;
            }
            builder.set_binary(tx, ty, out)?;
        }
    }
    builder.build(budget)
}

/// P4: Expand binary support of `mask` by structuring box `[-rx, rx] x [-ry, ry]`.
/// Bit-parallel `u64` dilation used for both morphological `dilate` and backward stencil halo.
pub fn halo_expand(mask: &Mask, rx: u32, ry: u32, budget: &ResourceBudget) -> ImgResult<Mask> {
    let support = crate::mask_ops::threshold(mask, 1, budget)?;
    if support.is_empty() || (rx == 0 && ry == 0) {
        return Ok(support);
    }
    let h_pass = if rx > 0 {
        morph_binary_h(&support, rx, true, budget)?
    } else {
        support
    };
    if ry > 0 {
        morph_binary_v(&h_pass, ry, true, budget)
    } else {
        Ok(h_pass)
    }
}

/// P4: Morphological dilation (`dilate` — bit-parallel `u64` on binary masks,
/// separable van Herk–Gil–Werman sliding max on `PartialAlpha` masks).
pub fn dilate(mask: &Mask, rx: u32, ry: u32, budget: &ResourceBudget) -> ImgResult<Mask> {
    if mask.is_empty() || (rx == 0 && ry == 0) {
        return Ok(mask.clone());
    }
    if mask.tile_counts().partial_alpha == 0 {
        return halo_expand(mask, rx, ry, budget);
    }
    morph_alpha_vhgw(mask, rx, ry, true, budget)
}

/// P4: Morphological erosion (`erode` — bit-parallel `u64` on binary masks,
/// separable van Herk–Gil–Werman sliding min on `PartialAlpha` masks).
pub fn erode(mask: &Mask, rx: u32, ry: u32, budget: &ResourceBudget) -> ImgResult<Mask> {
    if mask.is_empty() || (rx == 0 && ry == 0) {
        return Ok(mask.clone());
    }
    if mask.tile_counts().partial_alpha == 0 {
        let h_pass = if rx > 0 {
            morph_binary_h(mask, rx, false, budget)?
        } else {
            mask.clone()
        };
        if ry > 0 {
            morph_binary_v(&h_pass, ry, false, budget)
        } else {
            Ok(h_pass)
        }
    } else {
        morph_alpha_vhgw(mask, rx, ry, false, budget)
    }
}

/// P4: Morphological opening (`dilate(erode(mask))`).
pub fn open(mask: &Mask, rx: u32, ry: u32, budget: &ResourceBudget) -> ImgResult<Mask> {
    let e = erode(mask, rx, ry, budget)?;
    dilate(&e, rx, ry, budget)
}

/// P4: Morphological closing (`erode(dilate(mask))`).
pub fn close(mask: &Mask, rx: u32, ry: u32, budget: &ResourceBudget) -> ImgResult<Mask> {
    let d = dilate(mask, rx, ry, budget)?;
    erode(&d, rx, ry, budget)
}

/// P4: Morphological gradient (`dilate - erode`).
pub fn morph_gradient(mask: &Mask, rx: u32, ry: u32, budget: &ResourceBudget) -> ImgResult<Mask> {
    let d = dilate(mask, rx, ry, budget)?;
    let e = erode(mask, rx, ry, budget)?;
    crate::mask_ops::difference(&d, &e, budget)
}

#[inline]
fn stamp_row_range(tiles: &mut [BinaryTile], ly: usize, start: u32, end: u32) {
    if start >= end {
        return;
    }
    let tx0 = (start / MASK_TILE_EDGE) as usize;
    let tx1 = ((end - 1) / MASK_TILE_EDGE) as usize;
    for (tx, tile) in tiles.iter_mut().enumerate().take(tx1 + 1).skip(tx0) {
        let a = if tx == tx0 { start % MASK_TILE_EDGE } else { 0 };
        let b = if tx == tx1 {
            (end - 1) % MASK_TILE_EDGE + 1
        } else {
            MASK_TILE_EDGE
        };
        let len = b - a;
        let bits = if len >= MASK_TILE_EDGE {
            u64::MAX
        } else {
            ((1u64 << len) - 1) << a
        };
        tile.rows[ly] |= bits;
    }
}

fn morph_binary_h(
    mask: &Mask,
    rx: u32,
    is_dilate: bool,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    if rx == 0 || mask.is_empty() {
        return Ok(mask.clone());
    }
    let (w, _) = mask.dims();
    if is_dilate && w <= 1 {
        return Ok(mask.clone());
    }
    if !is_dilate && rx >= w.div_ceil(2) {
        return Mask::new_empty(mask.dims(), mask.alpha_precision(), budget);
    }
    let rx = if is_dilate { rx.min(w - 1) } else { rx };

    let (cols, rows) = mask.grid_dims();
    let scratch_bytes = (cols as u64)
        .checked_mul(std::mem::size_of::<BinaryTile>() as u64)
        .ok_or_else(|| ImgError::overflow("morph_h_scratch", Some(u64::from(cols)), None))?;
    if scratch_bytes > budget.max_live_bytes {
        return Err(ImgError::budget_exceeded(
            libimg_core::BudgetKind::LiveBytes,
            budget.max_live_bytes,
            scratch_bytes,
        ));
    }

    let mut builder = MaskBuilder::new(mask.dims(), mask.alpha_precision(), budget)?;
    let mut row_tiles = vec![BinaryTile::EMPTY; cols as usize];

    for ty in 0..rows {
        let (_, vh) = mask.tile_valid_dims(0, ty);
        let any_active = (0..cols).any(|tx| mask.tile_tag(tx, ty).is_active());
        if !any_active {
            continue;
        }
        if is_dilate && (0..cols).all(|tx| mask.tile_tag(tx, ty).is_full()) {
            for tx in 0..cols {
                builder.set_full(tx, ty);
            }
            continue;
        }

        row_tiles.fill(BinaryTile::EMPTY);
        for ly in 0..(vh as usize) {
            let mut cur_run: Option<(u32, u32)> = None;
            for tx in 0..cols {
                let tag = mask.tile_tag(tx, ty);
                if tag.is_empty() {
                    continue;
                }
                let (vw, _) = mask.tile_valid_dims(tx, ty);
                let x_base = tx * MASK_TILE_EDGE;
                if tag.is_full() {
                    let ra = x_base;
                    let rb = x_base + vw;
                    let (ea, eb) = if is_dilate {
                        (ra.saturating_sub(rx), rb.saturating_add(rx).min(w))
                    } else {
                        (ra, rb)
                    };
                    match cur_run {
                        Some((ca, cb)) if (is_dilate && ea <= cb) || (!is_dilate && ea == cb) => {
                            cur_run = Some((ca, cb.max(eb)));
                        }
                        Some((ca, cb)) => {
                            if is_dilate {
                                stamp_row_range(&mut row_tiles, ly, ca, cb);
                            } else if cb - ca > 2 * rx {
                                stamp_row_range(&mut row_tiles, ly, ca + rx, cb - rx);
                            }
                            cur_run = Some((ea, eb));
                        }
                        None => cur_run = Some((ea, eb)),
                    }
                    continue;
                }

                let mut rem = row_word(mask, tag, ly, vw);
                while rem != 0 {
                    let s = rem.trailing_zeros();
                    let len = (rem >> s).trailing_ones();
                    let ra = x_base + s;
                    let rb = ra + len;
                    let (ea, eb) = if is_dilate {
                        (ra.saturating_sub(rx), rb.saturating_add(rx).min(w))
                    } else {
                        (ra, rb)
                    };
                    match cur_run {
                        Some((ca, cb)) if (is_dilate && ea <= cb) || (!is_dilate && ea == cb) => {
                            cur_run = Some((ca, cb.max(eb)));
                        }
                        Some((ca, cb)) => {
                            if is_dilate {
                                stamp_row_range(&mut row_tiles, ly, ca, cb);
                            } else if cb - ca > 2 * rx {
                                stamp_row_range(&mut row_tiles, ly, ca + rx, cb - rx);
                            }
                            cur_run = Some((ea, eb));
                        }
                        None => cur_run = Some((ea, eb)),
                    }
                    let clear = if len >= MASK_TILE_EDGE {
                        u64::MAX
                    } else {
                        ((1u64 << len) - 1) << s
                    };
                    rem &= !clear;
                }
            }
            if let Some((ca, cb)) = cur_run {
                if is_dilate {
                    stamp_row_range(&mut row_tiles, ly, ca, cb);
                } else if cb - ca > 2 * rx {
                    stamp_row_range(&mut row_tiles, ly, ca + rx, cb - rx);
                }
            }
        }

        for (tx, tile) in row_tiles.iter().enumerate() {
            let (vw, _) = mask.tile_valid_dims(tx as u32, ty);
            if !tile.is_empty_bounded(vw, vh) {
                builder.set_binary(tx as u32, ty, *tile)?;
            }
        }
    }
    builder.build(budget)
}

fn morph_binary_v(
    mask: &Mask,
    ry: u32,
    is_dilate: bool,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    if ry == 0 || mask.is_empty() {
        return Ok(mask.clone());
    }
    let (_, h) = mask.dims();
    if is_dilate && h <= 1 {
        return Ok(mask.clone());
    }
    if !is_dilate && ry >= h.div_ceil(2) {
        return Mask::new_empty(mask.dims(), mask.alpha_precision(), budget);
    }
    let ry = if is_dilate { ry.min(h - 1) } else { ry };
    let ry_i = i64::from(ry);

    let (cols, rows) = mask.grid_dims();
    let scratch_bytes = (rows as u64)
        .checked_mul(std::mem::size_of::<BinaryTile>() as u64)
        .ok_or_else(|| ImgError::overflow("morph_v_scratch", Some(u64::from(rows)), None))?;
    if scratch_bytes > budget.max_live_bytes {
        return Err(ImgError::budget_exceeded(
            libimg_core::BudgetKind::LiveBytes,
            budget.max_live_bytes,
            scratch_bytes,
        ));
    }

    let mut builder = MaskBuilder::new(mask.dims(), mask.alpha_precision(), budget)?;
    let mut col_tiles = vec![BinaryTile::EMPTY; rows as usize];

    for tx in 0..cols {
        let any_active = (0..rows).any(|ty| mask.tile_tag(tx, ty).is_active());
        if !any_active {
            continue;
        }
        if is_dilate && (0..rows).all(|ty| mask.tile_tag(tx, ty).is_full()) {
            for ty in 0..rows {
                builder.set_full(tx, ty);
            }
            continue;
        }

        col_tiles.fill(BinaryTile::EMPTY);
        if is_dilate {
            let mut last_one_y = [i64::MIN / 4; 64];
            for ty in 0..rows {
                let (vw, vh) = mask.tile_valid_dims(tx, ty);
                let tag = mask.tile_tag(tx, ty);
                for ly in 0..vh {
                    let gy = i64::from(ty * MASK_TILE_EDGE + ly);
                    if tag.is_full() {
                        last_one_y[..(vw as usize)].fill(gy);
                    } else if !tag.is_empty() {
                        let mut rem = row_word(mask, tag, ly as usize, vw);
                        while rem != 0 {
                            let b = rem.trailing_zeros() as usize;
                            last_one_y[b] = gy;
                            rem &= rem - 1;
                        }
                    }
                    let mut fwd = 0u64;
                    for (b, &ly_seen) in last_one_y.iter().enumerate().take(vw as usize) {
                        if gy - ly_seen <= ry_i {
                            fwd |= 1u64 << b;
                        }
                    }
                    col_tiles[ty as usize].rows[ly as usize] = fwd;
                }
            }

            let mut next_one_y = [i64::MAX / 4; 64];
            for ty in (0..rows).rev() {
                let (vw, vh) = mask.tile_valid_dims(tx, ty);
                let tag = mask.tile_tag(tx, ty);
                for ly in (0..vh).rev() {
                    let gy = i64::from(ty * MASK_TILE_EDGE + ly);
                    if tag.is_full() {
                        next_one_y[..(vw as usize)].fill(gy);
                    } else if !tag.is_empty() {
                        let mut rem = row_word(mask, tag, ly as usize, vw);
                        while rem != 0 {
                            let b = rem.trailing_zeros() as usize;
                            next_one_y[b] = gy;
                            rem &= rem - 1;
                        }
                    }
                    let mut bwd = 0u64;
                    for (b, &ny_seen) in next_one_y.iter().enumerate().take(vw as usize) {
                        if ny_seen - gy <= ry_i {
                            bwd |= 1u64 << b;
                        }
                    }
                    col_tiles[ty as usize].rows[ly as usize] |= bwd;
                }
            }
        } else {
            let mut last_zero_y = [-1i64; 64];
            for ty in 0..rows {
                let (vw, vh) = mask.tile_valid_dims(tx, ty);
                let row_mask = row_valid_mask(vw);
                let tag = mask.tile_tag(tx, ty);
                for ly in 0..vh {
                    let gy = i64::from(ty * MASK_TILE_EDGE + ly);
                    if tag.is_empty() {
                        last_zero_y[..(vw as usize)].fill(gy);
                    } else if !tag.is_full() {
                        let word = row_word(mask, tag, ly as usize, vw);
                        let mut rem = (!word) & row_mask;
                        while rem != 0 {
                            let b = rem.trailing_zeros() as usize;
                            last_zero_y[b] = gy;
                            rem &= rem - 1;
                        }
                    }
                    let mut fwd = 0u64;
                    for (b, &lz) in last_zero_y.iter().enumerate().take(vw as usize) {
                        if gy - lz > ry_i {
                            fwd |= 1u64 << b;
                        }
                    }
                    col_tiles[ty as usize].rows[ly as usize] = fwd;
                }
            }

            let mut next_zero_y = [i64::from(h); 64];
            for ty in (0..rows).rev() {
                let (vw, vh) = mask.tile_valid_dims(tx, ty);
                let row_mask = row_valid_mask(vw);
                let tag = mask.tile_tag(tx, ty);
                for ly in (0..vh).rev() {
                    let gy = i64::from(ty * MASK_TILE_EDGE + ly);
                    if tag.is_empty() {
                        next_zero_y[..(vw as usize)].fill(gy);
                    } else if !tag.is_full() {
                        let word = row_word(mask, tag, ly as usize, vw);
                        let mut rem = (!word) & row_mask;
                        while rem != 0 {
                            let b = rem.trailing_zeros() as usize;
                            next_zero_y[b] = gy;
                            rem &= rem - 1;
                        }
                    }
                    let mut bwd = 0u64;
                    for (b, &nz) in next_zero_y.iter().enumerate().take(vw as usize) {
                        if nz - gy > ry_i {
                            bwd |= 1u64 << b;
                        }
                    }
                    col_tiles[ty as usize].rows[ly as usize] &= bwd;
                }
            }
        }

        for (ty, tile) in col_tiles.iter().enumerate() {
            let (vw, vh) = mask.tile_valid_dims(tx, ty as u32);
            if !tile.is_empty_bounded(vw, vh) {
                builder.set_binary(tx, ty as u32, *tile)?;
            }
        }
    }
    builder.build(budget)
}

#[inline]
fn row_word(mask: &Mask, tag: TileTag, ly: usize, vw: u32) -> u64 {
    let row_mask = row_valid_mask(vw);
    match tag.state() {
        TileState::Empty => 0,
        TileState::Full => row_mask,
        TileState::PartialBinary => mask.binary_slab()[tag.slab_index()].rows[ly] & row_mask,
        TileState::PartialAlpha => {
            let mut bits = 0u64;
            match mask.alpha_slab() {
                AlphaSlab::U8(slab) => {
                    let row = &slab[tag.slab_index()][ly * 64..ly * 64 + vw as usize];
                    for (lx, &v) in row.iter().enumerate() {
                        if v > 0 {
                            bits |= 1u64 << lx;
                        }
                    }
                }
                AlphaSlab::U16(slab) => {
                    let row = &slab[tag.slab_index()][ly * 64..ly * 64 + vw as usize];
                    for (lx, &v) in row.iter().enumerate() {
                        if v > 0 {
                            bits |= 1u64 << lx;
                        }
                    }
                }
            }
            bits & row_mask
        }
    }
}

/// O(1)/px 1D van Herk–Gil–Werman sliding min/max over `u16` buffer (supports arbitrary `radius`).
fn vhgw_1d(src: &[u16], dst: &mut [u16], radius: usize, is_max: bool, border: u16) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if radius == 0 {
        dst.copy_from_slice(src);
        return;
    }
    if !is_max && border == 0 && radius >= n.div_ceil(2) {
        dst.fill(0);
        return;
    }
    if is_max && radius >= n.saturating_sub(1) {
        let gmax = src.iter().copied().fold(border, u16::max);
        dst.fill(gmax);
        return;
    }
    let k = radius.saturating_mul(2).saturating_add(1);
    if k >= n {
        // Fallback when kernel covers most of the line.
        for (i, d) in dst.iter_mut().enumerate() {
            let mut acc = if i < radius || i.saturating_add(radius) >= n {
                border
            } else {
                src[i]
            };
            let lo = i.saturating_sub(radius);
            let hi = i.saturating_add(radius).min(n - 1);
            for &v in &src[lo..=hi] {
                acc = if is_max { acc.max(v) } else { acc.min(v) };
            }
            *d = acc;
        }
        return;
    }

    // Standard van Herk–Gil–Werman on padded buffer of length `n + 2 * radius`.
    let pad_len = n + 2 * radius;
    let mut padded = vec![border; pad_len];
    padded[radius..radius + n].copy_from_slice(src);

    let blocks = pad_len.div_ceil(k);
    let total = blocks * k;
    padded.resize(total, border);

    let mut prefix = vec![border; total];
    let mut suffix = vec![border; total];

    for b in 0..blocks {
        let start = b * k;
        let end = start + k;
        prefix[start] = padded[start];
        for i in (start + 1)..end {
            prefix[i] = if is_max {
                prefix[i - 1].max(padded[i])
            } else {
                prefix[i - 1].min(padded[i])
            };
        }
        suffix[end - 1] = padded[end - 1];
        for i in (start..(end - 1)).rev() {
            suffix[i] = if is_max {
                suffix[i + 1].max(padded[i])
            } else {
                suffix[i + 1].min(padded[i])
            };
        }
    }

    for (i, d) in dst.iter_mut().enumerate() {
        let c = i + radius;
        let left = c - radius;
        let right = c + radius;
        *d = if is_max {
            suffix[left].max(prefix[right])
        } else {
            suffix[left].min(prefix[right])
        };
    }
}

fn morph_alpha_vhgw(
    mask: &Mask,
    rx: u32,
    ry: u32,
    is_dilate: bool,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    // Evaluate over active_bbox expanded by (rx, ry) so sparse regions don't materialize empty space.
    let bbox = mask.active_bbox();
    if bbox.is_empty() {
        return Ok(mask.clone());
    }
    let (w, h) = mask.dims();
    if !is_dilate && (rx >= bbox.width.div_ceil(2) || ry >= bbox.height.div_ceil(2)) {
        return Mask::new_empty(mask.dims(), mask.alpha_precision(), budget);
    }
    let rx = if is_dilate {
        rx.min(w.saturating_sub(1))
    } else {
        rx
    };
    let ry = if is_dilate {
        ry.min(h.saturating_sub(1))
    } else {
        ry
    };

    let pad_x = if is_dilate { rx } else { 0 };
    let pad_y = if is_dilate { ry } else { 0 };
    let x0 = bbox.x.saturating_sub(pad_x);
    let y0 = bbox.y.saturating_sub(pad_y);
    let x1 = bbox.right_saturating().saturating_add(pad_x).min(w);
    let y1 = bbox.bottom_saturating().saturating_add(pad_y).min(h);
    let rw = (x1 - x0) as usize;
    let rh = (y1 - y0) as usize;
    if rw == 0 || rh == 0 {
        return Mask::new_empty(mask.dims(), mask.alpha_precision(), budget);
    }

    let roi_bytes = (rw as u64)
        .checked_mul(rh as u64)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| ImgError::overflow("vhgw_roi", Some(rw as u64), Some(rh as u64)))?;
    // Account for 1D VHGW line scratch (~3 * 3 * 2 bytes per max dimension).
    let line_scratch = (rw.max(rh) as u64).saturating_mul(18);
    let total_scratch = roi_bytes
        .checked_add(line_scratch)
        .ok_or_else(|| ImgError::overflow("vhgw_scratch", Some(roi_bytes), Some(line_scratch)))?;
    if total_scratch > budget.max_live_bytes {
        return Err(ImgError::budget_exceeded(
            libimg_core::BudgetKind::LiveBytes,
            budget.max_live_bytes,
            total_scratch,
        ));
    }

    let mut tmp = vec![0u16; rw * rh];
    let mut row_src = vec![0u16; rw];
    for ly in 0..rh {
        let gy = y0 + ly as u32;
        for (lx, cell) in row_src.iter_mut().enumerate() {
            *cell = mask.pixel_alpha_u16(x0 + lx as u32, gy);
        }
        vhgw_1d(
            &row_src,
            &mut tmp[ly * rw..(ly + 1) * rw],
            rx as usize,
            is_dilate,
            0,
        );
    }

    let mut col_src = vec![0u16; rh];
    let mut col_dst = vec![0u16; rh];
    let mut builder = MaskBuilder::new(mask.dims(), mask.alpha_precision(), budget)?;
    let precision = mask.alpha_precision();
    // Write vertical pass directly into tile slabs.
    let mut out_roi = vec![0u16; rw * rh];
    for lx in 0..rw {
        for ly in 0..rh {
            col_src[ly] = tmp[ly * rw + lx];
        }
        vhgw_1d(&col_src, &mut col_dst, ry as usize, is_dilate, 0);
        for ly in 0..rh {
            out_roi[ly * rw + lx] = col_dst[ly];
        }
    }

    let tx0 = x0 / MASK_TILE_EDGE;
    let ty0 = y0 / MASK_TILE_EDGE;
    let tx1 = (x1 - 1) / MASK_TILE_EDGE;
    let ty1 = (y1 - 1) / MASK_TILE_EDGE;
    for ty in ty0..=ty1 {
        let tile_y0 = ty * MASK_TILE_EDGE;
        let (_, vh) = mask.tile_valid_dims(0, ty);
        for tx in tx0..=tx1 {
            let tile_x0 = tx * MASK_TILE_EDGE;
            let (vw, _) = mask.tile_valid_dims(tx, ty);
            match precision {
                AlphaPrecision::U8 => {
                    let mut tile = [0u8; MASK_TILE_PIXELS];
                    for ly in 0..vh {
                        let gy = tile_y0 + ly;
                        if gy < y0 || gy >= y1 {
                            continue;
                        }
                        let ry_i = (gy - y0) as usize;
                        for lx in 0..vw {
                            let gx = tile_x0 + lx;
                            if gx >= x0 && gx < x1 {
                                let v = out_roi[ry_i * rw + (gx - x0) as usize];
                                tile[(ly as usize) * 64 + (lx as usize)] = (v >> 8) as u8;
                            }
                        }
                    }
                    builder.set_alpha_u8(tx, ty, tile)?;
                }
                AlphaPrecision::U16 => {
                    let mut tile = [0u16; MASK_TILE_PIXELS];
                    for ly in 0..vh {
                        let gy = tile_y0 + ly;
                        if gy < y0 || gy >= y1 {
                            continue;
                        }
                        let ry_i = (gy - y0) as usize;
                        for lx in 0..vw {
                            let gx = tile_x0 + lx;
                            if gx >= x0 && gx < x1 {
                                let v = out_roi[ry_i * rw + (gx - x0) as usize];
                                tile[(ly as usize) * 64 + (lx as usize)] = v;
                            }
                        }
                    }
                    builder.set_alpha_u16(tx, ty, tile)?;
                }
            }
        }
    }
    let _ = AlphaSlabVec::empty(precision);
    builder.build(budget)
}
