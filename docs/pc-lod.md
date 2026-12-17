# Understanding PcLod

A 3D scanner describes a surface as a *point cloud*: a collection of measured
positions in space. Each position may also have a normal, which describes the
direction the surface faces, and a color. A detailed scan can contain millions
of these points. Drawing every point on every frame is expensive, especially
when the object occupies only a small part of the screen.

PcLod is wiew's experimental point-cloud renderer for this situation. Its name
means *point-cloud level of detail*. It keeps the original points, but chooses
how many to draw from each region according to the current view. Regions that
look large can use more points; a region that looks tiny can be represented
with very little detail. Regions outside the camera view can be skipped.

For example, imagine looking at a scan of a chair. From across the room, many
points on one chair leg project onto the same few screen pixels. Drawing all of
them cannot show all their individual detail. When you zoom in on that leg, it
covers more pixels and PcLod can draw more of its points. Other parts of the
chair can remain coarse or leave the view altogether. This decision happens on
each draw, so the chosen detail changes as the camera moves.

## Organizing the points

Before it can make those decisions, PcLod builds a spatial tree. Think of a
box just large enough to contain the entire cloud. PcLod divides that box at
its center along the three axes, producing up to eight smaller regions. It puts
each point in one region, draws a new tight box around each nonempty group,
and repeats the process for groups that are still too large. A region and its
box form a *node*. A node with no further subdivisions is a *leaf*.

```text
whole cloud (root node)
├── one region
│   ├── smaller region (leaf)
│   └── smaller region (leaf)
└── another region (leaf)
```

This is called an *octree* because each split can produce up to eight
children. The drawing is only a simplified example. Empty regions do not get
nodes, and an unevenly distributed cloud can have branches of different
depths. Each point belongs to one full-resolution leaf.

The builder normally stops when a region has at most `leaf_point_count`
points. There is one exception. Imagine a small patch of wall and a single
point far to its right. The box spans the whole gap. From the front, the
renderer would count the empty gap as screen space occupied by the wall
and draw the patch much more densely than its neighbors.

To catch this, the builder divides each axis into 32 equal intervals and
counts the points in each interval. It sets aside the outer 1% of coordinates
at each end for this check alone. If the remaining intervals span less than
a quarter of the axis, the builder splits the region again. Each child gets
a fresh box, so the distant point can have its own small box. All points
remain in the cloud.

The check skips axes shorter than 1% of the longest side to avoid reacting
to slight variations in surface thickness. It also skips groups of 2,048
points or fewer. The usual size rule still applies to those groups.
At `max_depth`, splitting always stops, even for oversized leaves.

Each node also gets one *representative point*. Its position and color are
the averages of the points in that region, and its normal is the normalized
sum of their normals. If that sum is zero, the normal points along the positive
Y axis. This representative summarizes the region when it looks very small.
For sufficiently large internal nodes, the builder also stores a few sampled
point sets, which provide an intermediate choice between the single
representative and descending into the children.

## Choosing what to draw

During a draw, PcLod starts at the root and examines its bounding box through
the camera. If the box is outside the view, PcLod skips that node and everything
inside it. Otherwise, it estimates how large the region appears on screen.
PcLod then makes the following choices in order:

1. If the projected diameter is at or below `proxy_diameter_px`, draw the
   node's single representative point.
2. For an internal node, if a stored sampled set has enough points for its
   projected screen area and fits the configured node limit, draw that set.
3. For a leaf, choose a point count for its projected screen area and draw
   that many of its points.
4. Otherwise, visit the node's children and apply the same decisions to each.

Selecting a node stops traversal below that node. Different parts of the cloud
can therefore use different detail in the same frame, without drawing a chosen
node and its descendants on top of each other.

For the multi-point choices, PcLod estimates the screen area of the projected
box and multiplies it by `points_per_pixel`. This gives a desired point count,
not an exact measurement of how many pixels the points cover. The box can
include empty space, and the available counts are discrete. PcLod chooses the
smallest available count that meets the desired count, or uses full detail for
a leaf when no smaller count is sufficient. For example, a leaf with 20,000
points has coarse choices of 512, 2,048 and 8,192 points. A desired count of
3,000 selects 8,192; a desired count above 8,192 selects all 20,000.

The boxes are used for conservative visibility and area estimates, not for
occlusion testing. A box can be considered visible even when another surface
hides its points. When a box crosses the camera's eye plane, PcLod uses the
full viewport as a conservative area estimate.

## How leaf levels share their points

A leaf stores its full set of points once, in a carefully arranged order. Its
first 512 points form one sample. The first 2,048 include that sample and add
more points, and the first 8,192 add more again. Larger leaves can also use
32,768 and 131,072-point prefixes. Targets that are not smaller than the leaf
are skipped. Full detail draws the entire leaf.

```text
512 points    [ first sample ]
2,048 points  [ first sample | additional points ]
full leaf     [ first sample | additional points | remaining points ]
```

The CPU keeps these *prefixes* in a single set of position, normal and
optional color streams. The GPU gets only the selected prefix. For example,
512 uniform points occupy 12 KiB on the GPU even if the leaf holds 32,768
points. When the prefix length changes, PcLod replaces the GPU buffers from
the CPU copy. Internal nodes have separate sampled meshes.

The samples are taken at evenly spaced indices in the input order within each
region. They are nested so the larger prefix contains the smaller one. This is
fast to build, but it does not guarantee even spatial coverage: if input order
has a strong pattern, a coarse sample can show artifacts or miss small
features. A representative point is an average and may not coincide with an
original measurement. PcLod is a visualization technique; retain the source
data when exact measurements are needed.

## Keeping several scans in GPU memory

Imagine zooming in on one chair leg and then moving around to inspect the
others. Keeping the buffers for every region you visited would eventually
fill the graphics card. PcLod shares a cache across all clouds drawn through
one `WCx`. When a new buffer needs space, PcLod releases the least recently
used meshes first. Revisiting one of those regions requires a fresh upload.

The cache defaults to 1 GiB. Set the budget in bytes between render passes.
When several clouds share a pass, tell the renderer how many you will draw
before drawing the first one. This reserves equal shares so that the last
cloud still gets a chance to draw. Without a count, each draw can use the
remaining space in the pass.

```rust
view.cx.set_point_cloud_budget(512 * 1024 * 1024);
view.render_drawables(|cx, pass| {
    pass.set_point_cloud_count(clouds.len());
    for cloud in &clouds {
        pass.draw(cx, cloud);
    }
});
```

If a cloud needs more than its share, PcLod keeps small requests and divides
the remaining space among the larger regions. It shortens leaf prefixes and
selects coarser internal samples or single representatives. The renderer
rounds the limit down in steps to avoid resizing many buffers for tiny camera
movements. If even one point per region would exceed the share, it draws the
root representative when possible. A zero budget disables point drawing.

The example's **GPU budget** control shows the same statistics as
`view.cx.point_cache_stats()`. Cached bytes include positions, normals and
optional colors for leaves, internal samples and representatives. Evictions
include replacements when prefix lengths change. A high count during motion
can mean repeated uploads. The cache excludes debug lines, render targets,
other geometry, driver overhead and buffers still in use by submitted frames.
Leave room for those allocations when choosing a budget. A large upload
can temporarily require another copy of the data. On native systems, after
uploading at least 128 MiB of new or resized streams in a pass, wiew waits
for submitted GPU work to finish before the next point cloud pass. This can
cause a pause during a large change of view.

## Using PcLod

When every point has the same color, pass the RGBA value once to
`PcLod::from_uniform_points(points, color, config)`. Build the points as
`PcLodPoint { position, normal, color: () }`. The empty tuple takes no space.
Each point needs 24 bytes for its position and normal during construction
and in the leaf buffers. The renderer multiplies the shared color by the
material’s front and back tints, including alpha.

For varying colors, supply a position, normal and color for every point. `from_points` accepts a
vector of `PcLodPoint`; `from_streams` accepts three vectors and returns an
error if their lengths differ. Both consume their input. An empty cloud is
allowed and draws nothing. Construction builds the tree and its samples, so
avoid reconstructing it on every frame for unchanged geometry.

```rust
use wiew::provided::{PcLod, PcLodConfig, PcLodPoint};

let points = vec![PcLodPoint {
    position: [0.0, 0.0, 0.0],
    normal: [0.0, 1.0, 0.0],
    color: [1.0, 0.5, 0.2, 1.0],
}];
let lod = PcLod::from_points(points, PcLodConfig::default());
// Inside a wiew render pass: pass.draw(cx, &lod);
```

The render pass needs a camera for the splat pipeline, and a trackball camera
for adaptive selection. Without a trackball attached to the pass, PcLod draws
all full-resolution leaves without adaptive selection or view culling. Each
selected point is drawn as a small lit splat: a camera-facing quad rather than
a single screen pixel. The material controls its appearance and point size.
See the `egui_points_file` example for a complete interactive view and
`docs/point-cloud-rendering.md` for more background on splats.

## Configuration and inspection

The default configuration targets up to 32,768 points per leaf and limits
the tree to depth 14. It uses a 2.5-pixel proxy diameter, requests one point per pixel of
projected box area, and allows internal sampled sets of up to 8,192 points.
Smaller `points_per_pixel` values generally favor fewer drawn points; a larger
`proxy_diameter_px` lets more small regions use their representative. These are
quality and performance controls, not fixed limits on the total points drawn.

`leaf_point_count`, `max_depth`, and the availability of internal sampled sets
are determined during construction. Changing them through `config_mut()` does
not rebuild the tree. `node_lod_point_count` is also checked during selection,
so lowering it can restrict already-built internal samples, while raising it
cannot create samples that were not built. Reconstruct PcLod to apply build-time
changes. The proxy diameter and points-per-pixel settings are read when drawing.

After a draw, `stats()` reports counts from the most recent selection,
including visited and culled nodes and the selected proxy, internal and leaf
points. `drawn_points()` sums those selected points; it is not the number of
points stored in all LOD meshes or the number of visible pixels. Before the
first draw the statistics are empty. `set_draw_bounds(true)` draws the selected
boxes, which can help explain why a particular region was chosen. The boxes
are diagnostic overlays and do not change the LOD selection.
