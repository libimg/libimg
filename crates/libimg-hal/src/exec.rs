use libimg_core::{ImgError, ImgResult};

/// Portable tile/band execution scheduler (`SequentialExecutor` on native & `wasm32`,
/// plus bounded `RayonExecutor` behind the optional `parallel` Cargo feature).
pub trait TileExecutor: Send + Sync {
    /// Maximum worker concurrency used by this executor.
    fn max_workers(&self) -> usize;

    /// Execute `f(tile_row_index)` over `0..tile_rows`.
    fn for_each_tile_row(&self, tile_rows: u32, f: &(dyn Fn(u32) + Send + Sync));

    /// Execute `f(index, item)` over disjoint mutable bands/tiles.
    fn for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) + Send + Sync),
    );

    /// Fallible execution over disjoint mutable bands/tiles, propagating the first error.
    fn try_for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) -> ImgResult<()> + Send + Sync),
    ) -> ImgResult<()>;
}

/// Deterministic single-threaded executor (`wasm32-unknown-unknown` default and `(M=C, N=1)` server mode).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SequentialExecutor;

impl SequentialExecutor {
    pub const fn new() -> Self {
        Self
    }
}

impl TileExecutor for SequentialExecutor {
    #[inline]
    fn max_workers(&self) -> usize {
        1
    }

    fn for_each_tile_row(&self, tile_rows: u32, f: &(dyn Fn(u32) + Send + Sync)) {
        for ty in 0..tile_rows {
            f(ty);
        }
    }

    fn for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) + Send + Sync),
    ) {
        for (idx, band) in bands.iter_mut().enumerate() {
            f(idx, band);
        }
    }

    fn try_for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) -> ImgResult<()> + Send + Sync),
    ) -> ImgResult<()> {
        for (idx, band) in bands.iter_mut().enumerate() {
            f(idx, band)?;
        }
        Ok(())
    }
}

/// Bounded parallel native executor powered by `rayon` (`feature = "parallel"`).
#[cfg(feature = "parallel")]
#[derive(Debug)]
pub struct RayonExecutor {
    pool: rayon::ThreadPool,
    threads: usize,
}

#[cfg(feature = "parallel")]
impl RayonExecutor {
    /// Construct a bounded `RayonExecutor` (`threads >= 1`).
    pub fn new(threads: usize) -> ImgResult<Self> {
        if threads == 0 {
            return Err(ImgError::malformed(
                "RayonExecutor threads must be >= 1",
                None,
            ));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|err| {
                ImgError::unsupported(format!("failed to build rayon pool: {err}"), None)
            })?;
        Ok(Self { pool, threads })
    }

    /// Construct a bounded `RayonExecutor` sized to `profile.preferred_cpu_threads`.
    pub fn from_profile(profile: &crate::profile::TuningProfile) -> ImgResult<Self> {
        profile.validate()?;
        Self::new(profile.preferred_cpu_threads)
    }
}

#[cfg(feature = "parallel")]
impl TileExecutor for RayonExecutor {
    #[inline]
    fn max_workers(&self) -> usize {
        self.threads
    }

    fn for_each_tile_row(&self, tile_rows: u32, f: &(dyn Fn(u32) + Send + Sync)) {
        use rayon::prelude::*;
        self.pool.install(|| {
            (0..tile_rows).into_par_iter().for_each(f);
        });
    }

    fn for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) + Send + Sync),
    ) {
        use rayon::prelude::*;
        self.pool.install(|| {
            bands
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, band)| f(idx, band));
        });
    }

    fn try_for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) -> ImgResult<()> + Send + Sync),
    ) -> ImgResult<()> {
        use rayon::prelude::*;
        self.pool.install(|| {
            bands
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(idx, band)| f(idx, band))
        })
    }
}

// Silence unused import warning when `parallel` feature is disabled.
const _: fn() -> ImgError = || ImgError::Cancelled {
    reason: String::new(),
};
