//! One LRU per rendering context. Entries contain IDs only, so dropping
//! the last CPU source still immediately releases the cached GPU resource.
use crate::{
    Pass, WCx,
    mesh::{Color, Mesh, MeshStreamId, Normal},
    resource::{ResId, ResourceManager},
};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Copy, Debug, Default)]
pub struct PointCacheStats {
    pub budget_bytes: u64,
    /// Cached vertex payloads. Driver allocations and staging are excluded.
    pub resident_bytes: u64,
    /// Cumulative mesh evictions, including resized prefixes.
    pub evictions: u64,
    /// Draws reduced in the last pass containing a cloud.
    pub limited_clouds: usize,
}

struct Entry {
    streams: [Option<ResId>; 3],
    bytes: u64,
    stamp: u64,
    pass: u64,
}

pub(crate) struct PointCache {
    entries: HashMap<ResId, Entry>,
    lru: BTreeSet<(u64, ResId)>,
    clock: u64,
    pass: u64,
    pinned: u64,
    uploaded: u64,
    stats: PointCacheStats,
}

impl Default for PointCache {
    fn default() -> Self {
        Self {
            entries: Default::default(),
            lru: Default::default(),
            clock: 0,
            pass: 0,
            pinned: 0,
            uploaded: 0,
            stats: PointCacheStats {
                budget_bytes: 1 << 30,
                ..Default::default()
            },
        }
    }
}

impl WCx {
    /// Set the shared PcLod point stream budget in bytes between render passes.
    /// This excludes other GPU resources and buffers still in flight.
    pub fn set_point_cloud_budget(&mut self, bytes: u64) {
        self.point_cache.prune(&self.resources);
        self.point_cache.stats.budget_bytes = bytes;
        self.point_cache.make_room(&self.resources, 0);
    }

    pub fn point_cache_stats(&mut self) -> PointCacheStats {
        self.point_cache.prune(&self.resources);
        self.point_cache.stats
    }

    pub(crate) fn point_allowance(&mut self, pass: &Pass) -> u64 {
        let cache = &mut self.point_cache;
        if cache.pass != pass.id {
            // A large upload can temporarily cost a second copy of every
            // stream. Let the previous submission retire its staging buffers
            // before another heavy pass. Normal cache hits never force a wait.
            #[cfg(not(target_arch = "wasm32"))]
            if cache.uploaded >= 128 << 20
                && let Err(error) = self.device.poll(wgpu::PollType::wait_indefinitely())
            {
                self.errors.push(error.into());
            }
            cache.uploaded = 0;
            cache.pass = pass.id;
            cache.pinned = 0;
            cache.stats.limited_clouds = 0;
            cache.prune(&self.resources);
        }
        let budget = cache.stats.budget_bytes;
        (budget / pass.point_cloud_count as u64).min(budget.saturating_sub(cache.pinned))
    }

    pub(crate) fn reserve_points(&mut self, mesh: &Mesh, count: u32) {
        let position = mesh.positions().id();
        let normal = mesh.stream::<Normal>(MeshStreamId::NORMAL).unwrap().id();
        let color = mesh
            .stream::<Color>(MeshStreamId::COLOR)
            .map(|buf| buf.id());
        let bytes = u64::from(count) * if color.is_some() { 40 } else { 24 };
        self.point_cache.reserve(
            &self.resources,
            [Some(position), Some(normal), color],
            bytes,
        );
    }
}

impl PointCache {
    pub(crate) fn limited(&mut self) {
        self.stats.limited_clouds += 1;
    }

    fn prune(&mut self, resources: &ResourceManager) {
        self.entries.retain(|id, entry| {
            if resources.contains(*id) {
                return true;
            }
            self.lru.remove(&(entry.stamp, *id));
            self.stats.resident_bytes -= entry.bytes;
            false
        });
    }

    fn release(&mut self, resources: &ResourceManager, entry: Entry) {
        for id in entry.streams.into_iter().flatten() {
            resources.evict(id);
        }
        self.stats.resident_bytes -= entry.bytes;
        self.stats.evictions += 1;
    }

    fn make_room(&mut self, resources: &ResourceManager, bytes: u64) {
        while self.stats.resident_bytes + bytes > self.stats.budget_bytes {
            let (_, id) = self
                .lru
                .pop_first()
                .expect("point selection must fit its allowance");
            let entry = self.entries.remove(&id).unwrap();
            self.release(resources, entry);
        }
    }

    fn reserve(&mut self, resources: &ResourceManager, streams: [Option<ResId>; 3], bytes: u64) {
        let id = streams[0].unwrap();
        self.clock += 1;
        let mut upload = true;
        if let Some(old) = self.entries.remove(&id) {
            self.lru.remove(&(old.stamp, id));
            if old.pass == self.pass {
                self.pinned -= old.bytes;
            }
            if old.bytes != bytes {
                self.release(resources, old);
            } else {
                upload = false;
                self.stats.resident_bytes -= bytes;
            }
        }
        // All meshes drawn in this pass are at the newest end of the LRU.
        // Selection is capped before binding, so only older passes need eviction.
        self.make_room(resources, bytes);
        if upload {
            self.uploaded += bytes;
        }
        self.pinned += bytes;
        self.stats.resident_bytes += bytes;
        self.lru.insert((self.clock, id));
        self.entries.insert(
            id,
            Entry {
                streams,
                bytes,
                stamp: self.clock,
                pass: self.pass,
            },
        );
    }
}
