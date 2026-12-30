//! Capped, deterministic scoped-thread dispatch for `libimg-ai`.
//!
//! Mirrors `libimg-ops` worker capping (`1..=12`) with zero external thread-pool
//! dependency, inline fallback on `wasm32` or thread-spawn failure, and
//! deterministic disjoint partitioning so `1T` and `12T` outputs are bit-exact.

use libimg_core::{ImgError, ImgResult};

use crate::{DEFAULT_AI_WORKERS, MAX_AI_WORKERS};

/// Minimum estimated multiply-add / element work units before spawning scoped
/// worker threads.
pub(crate) const DEFAULT_AI_PARALLEL_WORK: u64 = 262_144;

/// Return the default worker count: `available_parallelism()` clamped to
/// `1..=DEFAULT_AI_WORKERS` on native targets, and `1` on `wasm32`.
#[inline]
pub fn default_ai_workers() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, DEFAULT_AI_WORKERS)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = DEFAULT_AI_WORKERS;
        1
    }
}

/// Validate and clamp a caller-supplied worker cap.
///
/// - `Some(0)` fails closed with [`ImgError::MalformedContainer`].
/// - `Some(n)` clamps to `MAX_AI_WORKERS` (`1` on `wasm32`).
/// - `None` returns [`default_ai_workers`].
pub(crate) fn resolve_workers(max_workers: Option<usize>) -> ImgResult<usize> {
    match max_workers {
        Some(0) => Err(ImgError::malformed_bounds(
            "max_workers must be at least 1",
            None,
            1,
            0,
        )),
        Some(n) => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                Ok(n.min(MAX_AI_WORKERS))
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = (n, MAX_AI_WORKERS);
                Ok(1)
            }
        }
        None => Ok(default_ai_workers()),
    }
}

/// Execute `f(start_row, row_slice)` over disjoint contiguous groups of rows
/// in `buf` (each row having `row_stride` elements, `buf.len() == rows * row_stride`).
///
/// Returns the number of participating workers (`1` when run inline).
pub(crate) fn for_each_row_group_parallel<T, F>(
    buf: &mut [T],
    row_stride: usize,
    total_work: u64,
    max_workers: Option<usize>,
    f: F,
) -> ImgResult<usize>
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let requested = resolve_workers(max_workers)?;
    if buf.is_empty() || row_stride == 0 {
        return Ok(1);
    }
    let rows = buf.len() / row_stride;
    if requested <= 1 || rows <= 1 || total_work < DEFAULT_AI_PARALLEL_WORK {
        f(0, buf);
        return Ok(1);
    }

    #[cfg(target_arch = "wasm32")]
    {
        f(0, buf);
        Ok(1)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::Mutex;

        let workers = requested.min(rows).min(MAX_AI_WORKERS);
        let rows_per_chunk = rows.div_ceil(workers);
        let chunk_elems = rows_per_chunk * row_stride;
        if chunk_elems >= buf.len() {
            f(0, buf);
            return Ok(1);
        }

        let f_ref = &f;
        let mut chunks = buf.chunks_mut(chunk_elems).enumerate();
        let Some((_, first)) = chunks.next() else {
            return Ok(1);
        };

        type Slot<'a, T> = Mutex<Option<(usize, &'a mut [T])>>;
        let slots: [Slot<'_, T>; MAX_AI_WORKERS - 1] =
            [const { Mutex::new(None) }; MAX_AI_WORKERS - 1];
        let mut extra_len = 0usize;
        for (idx, chunk) in chunks {
            let start_row = idx * rows_per_chunk;
            if extra_len < slots.len() {
                if let Ok(mut guard) = slots[extra_len].lock() {
                    *guard = Some((start_row, chunk));
                    extra_len += 1;
                } else {
                    f_ref(start_row, chunk);
                }
            } else {
                f_ref(start_row, chunk);
            }
        }
        if extra_len == 0 {
            f_ref(0, first);
            return Ok(1);
        }

        let active_slots = &slots[..extra_len];
        let spawned = std::thread::scope(|scope| {
            let mut count = 0usize;
            for slot in active_slots {
                let res = std::thread::Builder::new()
                    .name(String::from("libimg-ai"))
                    .spawn_scoped(scope, move || {
                        let work = slot.lock().ok().and_then(|mut g| g.take());
                        if let Some((start_row, chunk)) = work {
                            f_ref(start_row, chunk);
                        }
                    });
                if res.is_ok() {
                    count += 1;
                }
            }
            f_ref(0, first);
            // Run any slot whose worker thread failed to spawn inline.
            if count < extra_len {
                for slot in active_slots {
                    let work = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some((start_row, chunk)) = work {
                        f_ref(start_row, chunk);
                    }
                }
            }
            count
        });
        Ok(1 + spawned)
    }
}

/// Partition `0..total_items` into up to `max_workers` (`<= MAX_AI_WORKERS`)
/// disjoint contiguous ranges, run `f(start, end)` on each, and return the
/// collected outputs in ascending range order.
pub(crate) fn map_ranges_parallel<R, F>(
    total_items: usize,
    total_work: u64,
    max_workers: Option<usize>,
    f: F,
) -> ImgResult<Vec<R>>
where
    R: Send,
    F: Fn(usize, usize) -> R + Sync,
{
    let requested = resolve_workers(max_workers)?;
    if total_items == 0 {
        return Ok(Vec::new());
    }
    if requested <= 1 || total_items <= 1 || total_work < DEFAULT_AI_PARALLEL_WORK {
        return Ok(vec![f(0, total_items)]);
    }

    #[cfg(target_arch = "wasm32")]
    {
        Ok(vec![f(0, total_items)])
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let workers = requested.min(total_items).min(MAX_AI_WORKERS);
        let chunk = total_items.div_ceil(workers);
        let num_chunks = total_items.div_ceil(chunk);
        if num_chunks <= 1 {
            return Ok(vec![f(0, total_items)]);
        }

        let mut results: Vec<Option<R>> = (0..num_chunks).map(|_| None).collect();
        let f_ref = &f;
        let _ = for_each_row_group_parallel(
            &mut results,
            1,
            total_work,
            Some(num_chunks),
            |start_idx, slice| {
                for (off, slot) in slice.iter_mut().enumerate() {
                    let ci = start_idx + off;
                    let lo = ci * chunk;
                    let hi = (lo + chunk).min(total_items);
                    *slot = Some(f_ref(lo, hi));
                }
            },
        )?;
        Ok(results.into_iter().flatten().collect())
    }
}
