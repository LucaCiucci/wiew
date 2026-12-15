//! Construction policy for the point cloud octree.

use super::{Aabb, PcLodConfig, PcLodPoint};

// Avoid creating very small leaves solely because of the distribution check.
const MIN_POINTS_FOR_EXTRA_SPLIT: usize = 2_048;
// Axes shorter than this fraction of the longest axis are negligible. Ignoring
// them prevents small variations in surface thickness from triggering splits.
const NEGLIGIBLE_AXIS_THRESHOLD: f32 = 0.01;
// Approximate the coordinate distribution without sorting the points.
const HISTOGRAM_BINS: usize = 32;
// Ignore this percentage of coordinates at each end for the concentration
// check only. Every point remains in the tree and in the actual bounding box.
const TAIL_PERCENT: usize = 1;
// Split if the retained coordinates span less than this fraction of an axis.
const MIN_RETAINED_SPAN_RATIO: f32 = 0.25;

pub(super) fn should_split<C>(
    config: &PcLodConfig,
    depth: u32,
    points: &[PcLodPoint<C>],
    bounds: Aabb,
) -> bool {
    if depth >= config.max_depth {
        return false;
    }
    if points.len() > config.leaf_point_count {
        return true;
    }
    points.len() > MIN_POINTS_FOR_EXTRA_SPLIT && is_concentrated(points, bounds)
}

// A distant point can inflate the projected area even when the main cluster
// straddles several octants. Check each axis independently before partitioning.
fn is_concentrated<C>(points: &[PcLodPoint<C>], bounds: Aabb) -> bool {
    let extent = bounds.max - bounds.min;
    let longest = extent.x.max(extent.y).max(extent.z);
    let tail = points.len() * TAIL_PERCENT / 100;
    (0..3).any(|axis| {
        let length = extent[axis];
        if length == 0.0 || length < longest * NEGLIGIBLE_AXIS_THRESHOLD {
            return false;
        }

        let mut bins = [0usize; HISTOGRAM_BINS];
        let scale = HISTOGRAM_BINS as f32 / length;
        for point in points {
            let bin = ((point.position[axis] - bounds.min[axis]) * scale) as usize;
            bins[bin.min(HISTOGRAM_BINS - 1)] += 1;
        }

        // Include both boundary bins in full to avoid splitting borderline cases.
        let first = bin_at_rank(&bins, tail);
        let last = bin_at_rank(&bins, points.len() - 1 - tail);
        (last - first + 1) as f32 / (HISTOGRAM_BINS as f32) < MIN_RETAINED_SPAN_RATIO
    })
}

fn bin_at_rank(bins: &[usize; HISTOGRAM_BINS], mut rank: usize) -> usize {
    for (index, &count) in bins.iter().enumerate() {
        if rank < count {
            return index;
        }
        rank -= count;
    }
    unreachable!("rank must be within the histogram")
}
