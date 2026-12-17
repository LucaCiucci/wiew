//! Experimental hierarchical point-cloud LOD.
//!
//! This is a CPU-side proof of concept for adaptive point-cloud rendering:
//! internal octree nodes are rendered as representative surfels, while leaves
//! draw a prefix of one progressively ordered mesh based on their projected
//! screen coverage.

use std::cell::RefCell;

use cgmath::{EuclideanSpace, InnerSpace, Matrix4, Point3, Vector3, Vector4};

use crate::{
    Pass, WCx,
    drawable::Drawable,
    mesh::{Color, Mesh, MeshStreamId, Normal, Position},
    provided::pipelines::{ColoredSplatPipeline, FlatPipeline, LitMaterial, SplatPipeline},
};

mod config;
mod point;
mod split;

pub use config::*;
pub use point::*;

/// Hierarchical point-cloud renderer.
pub struct PcLod {
    config: PcLodConfig,
    nodes: Vec<PcLodNode>,
    root: Option<usize>,
    total_points: usize,
    leaf_meshes: Vec<Mesh>,
    node_lods: Vec<Vec<Mesh>>,
    proxy_mesh: RefCell<Mesh>,
    bounds_mesh: RefCell<Mesh>,
    uniform: Option<(Color, LitMaterial)>,
    bounds_pipeline: FlatPipeline,
    material: LitMaterial,
    last_stats: RefCell<PcLodStats>,
    draw_bounds: bool,
}

impl PcLod {
    pub fn from_points(points: Vec<PcLodPoint>, config: PcLodConfig) -> Self {
        Self::build(points, None, config)
    }

    /// Build a cloud with a single RGBA color multiplied by the material tints.
    /// The unit field in PcLodPoint<()> takes no space during construction.
    pub fn from_uniform_points(
        points: Vec<PcLodPoint<()>>,
        color: Color,
        config: PcLodConfig,
    ) -> Self {
        Self::build(points, Some(color), config)
    }

    pub fn uniform_color(&self) -> Option<Color> {
        self.uniform.as_ref().map(|(color, _)| *color)
    }

    fn build<C: PointColor>(
        points: Vec<PcLodPoint<C>>,
        uniform: Option<Color>,
        config: PcLodConfig,
    ) -> Self {
        let total_points = points.len();
        let mut builder = PcLodBuilder {
            config: config.clone(),
            nodes: Vec::new(),
            leaf_meshes: Vec::new(),
            node_lods: Vec::new(),
        };
        let root = if points.is_empty() {
            None
        } else {
            Some(builder.build_node(points, 0))
        };

        Self {
            config,
            nodes: builder.nodes,
            root,
            total_points,
            leaf_meshes: builder.leaf_meshes,
            node_lods: builder.node_lods,
            proxy_mesh: RefCell::new(dynamic_proxy_mesh(uniform.is_none())),
            bounds_mesh: RefCell::new(dynamic_bounds_mesh()),
            uniform: uniform.map(|color| (color, LitMaterial::default())),
            bounds_pipeline: FlatPipeline::depthless_line_list(),
            material: LitMaterial::leios_blue().with_front_color([1.0, 1.0, 1.0, 1.0]),
            last_stats: RefCell::new(PcLodStats::default()),
            draw_bounds: false,
        }
    }

    /// A convenience constructor for building a [`PcLod`] from separate point streams.
    ///
    /// This simply combines [`PcLodPoint::from_streams`] and [`PcLod::from_points`].
    pub fn from_streams(
        positions: Vec<Position>,
        normals: Vec<Normal>,
        colors: Vec<Color>,
        config: PcLodConfig,
    ) -> Result<Self, PcLodBuildError> {
        let points = PcLodPoint::from_streams(positions, normals, colors)?.collect();
        Ok(Self::from_points(points, config))
    }

    pub fn set_material(&mut self, material: LitMaterial) {
        self.material = material;
    }

    pub fn material(&self) -> &LitMaterial {
        &self.material
    }

    pub fn material_mut(&mut self) -> &mut LitMaterial {
        &mut self.material
    }

    pub fn config(&self) -> &PcLodConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut PcLodConfig {
        &mut self.config
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn leaf_count(&self) -> usize {
        self.leaf_meshes.len()
    }

    pub fn stats(&self) -> PcLodStats {
        *self.last_stats.borrow()
    }

    pub fn draw_bounds(&self) -> bool {
        self.draw_bounds
    }

    pub fn set_draw_bounds(&mut self, draw_bounds: bool) {
        self.draw_bounds = draw_bounds;
    }

    fn select(&self, pass: &Pass) -> PcLodSelection {
        let mut selection = PcLodSelection::default();
        selection.stats.total_points = self.total_points;
        selection.stats.total_nodes = self.nodes.len();
        selection.stats.total_leaf_chunks = self.leaf_meshes.len();

        let Some(root) = self.root else {
            return selection;
        };
        let Some(trackball) = pass.trackball else {
            self.collect_leaves(root, &mut selection.leaf_meshes);
            return selection;
        };

        let size = pass.target().size();
        let viewport = [size.width.max(1) as f32, size.height.max(1) as f32];
        let view = trackball.view_matrix();
        let proj = trackball.projection_matrix(viewport[0] / viewport[1]);
        let view_proj = proj * view;
        self.select_node(
            root,
            view,
            view_proj,
            viewport,
            trackball.fov_y_deg,
            &mut selection,
        );
        selection
    }

    fn collect_leaves(&self, node_id: usize, leaves: &mut Vec<SelectedLeafMesh>) {
        let node = &self.nodes[node_id];
        if let Some(leaf_mesh) = node.leaf_mesh {
            leaves.push(SelectedLeafMesh {
                leaf: leaf_mesh,
                point_count: node.point_count,
            });
            return;
        }

        for child in node.children.iter().flatten() {
            self.collect_leaves(*child, leaves);
        }
    }

    fn select_node(
        &self,
        node_id: usize,
        view: Matrix4<f32>,
        view_proj: Matrix4<f32>,
        viewport: [f32; 2],
        fov_y_deg: f32,
        selection: &mut PcLodSelection,
    ) {
        selection.stats.visited_nodes += 1;
        let node = &self.nodes[node_id];
        let Some(screen_rect) = node.projected_screen_rect(view_proj, viewport) else {
            selection.stats.culled_nodes += 1;
            return;
        };

        let diameter_px = node.projected_diameter_px(view, viewport[1], fov_y_deg);
        if diameter_px <= self.config.proxy_diameter_px {
            selection.proxies.push(node.representative);
            selection.bounds.push((node.bounds, PcLodBoundsKind::Proxy));
            selection.stats.selected_proxy_points += 1;
            return;
        }

        if node.leaf_mesh.is_none()
            && let Some(lod) = self.node_lod_for(node, screen_rect)
        {
            selection.node_lods.push(lod);
            selection
                .bounds
                .push((node.bounds, PcLodBoundsKind::NodeLod));
            return;
        }

        if let Some(leaf_mesh) = node.leaf_mesh {
            let point_count = self.leaf_draw_count(node.point_count, screen_rect);
            selection.leaf_meshes.push(SelectedLeafMesh {
                leaf: leaf_mesh,
                point_count,
            });
            selection.bounds.push((node.bounds, PcLodBoundsKind::Leaf));
            return;
        }

        for child in node.children.iter().flatten() {
            self.select_node(*child, view, view_proj, viewport, fov_y_deg, selection);
        }
    }

    fn node_lod_for(&self, node: &PcLodNode, screen_rect: ScreenRect) -> Option<SelectedNodeLod> {
        let node_lods = node.node_lods?;
        let lods = self.node_lods.get(node_lods)?;
        let desired_points = (screen_rect.area() * self.config.points_per_pixel)
            .ceil()
            .clamp(1.0, node.point_count as f32) as usize;

        lods.iter().enumerate().find_map(|(index, mesh)| {
            let count = mesh.vertex_count().unwrap_or_default();
            (count <= self.config.node_lod_point_count
                && count >= desired_points
                && count < node.point_count)
                .then_some(SelectedNodeLod {
                    node_lods,
                    lod: index,
                    representative: node.representative,
                })
        })
    }

    fn leaf_draw_count(&self, full_count: usize, screen_rect: ScreenRect) -> usize {
        let desired = (screen_rect.area() * self.config.points_per_pixel).ceil() as usize;
        LEAF_LOD_TARGETS
            .into_iter()
            .find(|&target| target >= desired && target < full_count)
            .unwrap_or(full_count)
    }
}

impl Drawable for PcLod {
    fn draw(&self, cx: &mut WCx, pass: &mut Pass) {
        let mut selection = self.select(pass);
        let stride = if self.uniform.is_some() { 24 } else { 40 };
        let allowance = (cx.point_allowance(pass) / stride).min(usize::MAX as u64) as usize;
        if selection.fit(self, allowance) {
            cx.point_cache.limited();
        }
        selection.finish_stats(self);
        *self.last_stats.borrow_mut() = selection.stats;

        // Cache the tinted material between frames, including changes made
        // through material_mut or the material's interior-mutable setters.
        let material = if let Some((color, tinted)) = &self.uniform {
            tinted.update_tinted(&self.material, *color);
            tinted
        } else {
            &self.material
        };
        let draw = |cx: &mut WCx, pass: &mut Pass, mesh: &Mesh, limit: u32| {
            let limit = limit.min(mesh.vertex_count().unwrap() as u32);
            cx.reserve_points(mesh, limit);
            if self.uniform.is_some() {
                SplatPipeline::new().draw_mesh_with_limit(cx, pass, mesh, material, limit);
            } else {
                ColoredSplatPipeline::new().draw_mesh_with_limit(cx, pass, mesh, material, limit);
            }
        };
        if !selection.proxies.is_empty() {
            let mut mesh = self.proxy_mesh.borrow_mut();
            mesh.set_positions(selection.proxies.iter().map(|p| p.position).collect());
            mesh.set_normals(selection.proxies.iter().map(|p| p.normal).collect());
            if self.uniform.is_none() {
                mesh.set_colors(selection.proxies.iter().map(|p| p.color).collect());
            }
            draw(cx, pass, &mesh, u32::MAX);
        }
        for selected in selection.node_lods {
            let mesh = &self.node_lods[selected.node_lods][selected.lod];
            draw(cx, pass, mesh, u32::MAX);
        }
        for selected in selection.leaf_meshes {
            draw(
                cx,
                pass,
                &self.leaf_meshes[selected.leaf],
                selected.point_count as u32,
            );
        }

        if self.draw_bounds {
            let (positions, colors) = bounds_lines(&selection.bounds);
            let mut bounds_mesh = self.bounds_mesh.borrow_mut();
            bounds_mesh.set_positions(positions);
            bounds_mesh.set_colors(colors);
            self.bounds_pipeline.draw_mesh(cx, pass, &bounds_mesh);
        }
    }
}

#[derive(Debug)]
pub enum PcLodBuildError {
    LengthMismatch {
        positions: usize,
        normals: usize,
        colors: usize,
    },
}

impl std::fmt::Display for PcLodBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LengthMismatch {
                positions,
                normals,
                colors,
            } => write!(
                f,
                "point-cloud stream length mismatch: positions={positions}, normals={normals}, colors={colors}"
            ),
        }
    }
}

impl std::error::Error for PcLodBuildError {}

#[derive(Debug, Clone, Copy, Default)]
pub struct PcLodStats {
    pub total_points: usize,
    pub total_nodes: usize,
    pub total_leaf_chunks: usize,
    pub visited_nodes: usize,
    pub culled_nodes: usize,
    pub selected_proxy_points: usize,
    pub selected_node_lod_chunks: usize,
    pub selected_node_lod_points: usize,
    pub selected_leaf_chunks: usize,
    pub selected_leaf_points: usize,
    pub selected_leaf_lod_chunks: usize,
    pub selected_full_leaf_chunks: usize,
}

impl PcLodStats {
    pub fn drawn_points(self) -> usize {
        self.selected_proxy_points + self.selected_node_lod_points + self.selected_leaf_points
    }
}

#[derive(Default)]
struct PcLodSelection {
    proxies: Vec<PcLodPoint>,
    node_lods: Vec<SelectedNodeLod>,
    leaf_meshes: Vec<SelectedLeafMesh>,
    bounds: Vec<(Aabb, PcLodBoundsKind)>,
    stats: PcLodStats,
}

#[derive(Debug, Clone, Copy)]
struct SelectedNodeLod {
    node_lods: usize,
    lod: usize,
    representative: PcLodPoint,
}

#[derive(Debug, Clone, Copy)]
struct SelectedLeafMesh {
    leaf: usize,
    point_count: usize,
}

#[derive(Debug, Clone, Copy)]
enum PcLodBoundsKind {
    Proxy,
    NodeLod,
    Leaf,
}

impl PcLodSelection {
    // Give small regions their requested detail first. Cap larger regions
    // equally so that traversal order cannot leave a hole in the cloud.
    fn fit(&mut self, lod: &PcLod, allowance: usize) -> bool {
        let node_count =
            |n: &SelectedNodeLod| lod.node_lods[n.node_lods][n.lod].vertex_count().unwrap();
        let requested = self.proxies.len()
            + self.node_lods.iter().map(node_count).sum::<usize>()
            + self
                .leaf_meshes
                .iter()
                .map(|leaf| leaf.point_count)
                .sum::<usize>();
        if requested <= allowance {
            return false;
        }
        let regions = self.node_lods.len() + self.leaf_meshes.len();
        if allowance < self.proxies.len() + regions {
            // Even one point per selected region would exceed this share.
            self.proxies.clear();
            self.node_lods.clear();
            self.leaf_meshes.clear();
            self.bounds.clear();
            if allowance > 0
                && let Some(root) = lod.root
            {
                self.proxies.push(lod.nodes[root].representative);
                self.bounds
                    .push((lod.nodes[root].bounds, PcLodBoundsKind::Proxy));
            }
            return true;
        }

        let mut counts: Vec<_> = self
            .node_lods
            .iter()
            .map(node_count)
            .chain(self.leaf_meshes.iter().map(|leaf| leaf.point_count))
            .collect();
        counts.sort_unstable();
        let mut left = allowance - self.proxies.len();
        let mut cap = 1;
        for (i, count) in counts.into_iter().enumerate() {
            cap = left / (regions - i);
            if count > cap {
                break;
            }
            left -= count;
        }
        // Quantize the cap to avoid resizing every large leaf when one
        // small region enters or leaves the viewport.
        let step = (cap / 8).max(1).next_power_of_two();
        cap = cap / step * step;
        for leaf in &mut self.leaf_meshes {
            leaf.point_count = leaf.point_count.min(cap);
        }
        self.node_lods.retain_mut(|node| {
            while node_count(node) > cap {
                if node.lod == 0 {
                    self.proxies.push(node.representative);
                    return false;
                }
                node.lod -= 1;
            }
            true
        });
        true
    }

    fn finish_stats(&mut self, lod: &PcLod) {
        self.stats.selected_leaf_lod_chunks = self
            .leaf_meshes
            .iter()
            .filter(|leaf| leaf.point_count < lod.leaf_meshes[leaf.leaf].vertex_count().unwrap())
            .count();
        self.stats.selected_proxy_points = self.proxies.len();
        self.stats.selected_node_lod_chunks = self.node_lods.len();
        self.stats.selected_node_lod_points = self
            .node_lods
            .iter()
            .filter_map(|selected| {
                lod.node_lods
                    .get(selected.node_lods)
                    .and_then(|node_lods| node_lods.get(selected.lod))
            })
            .filter_map(|mesh| mesh.positions().len())
            .sum();
        self.stats.selected_leaf_chunks = self.leaf_meshes.len();
        self.stats.selected_full_leaf_chunks =
            self.leaf_meshes.len() - self.stats.selected_leaf_lod_chunks;
        self.stats.selected_leaf_points =
            self.leaf_meshes.iter().map(|leaf| leaf.point_count).sum();
    }
}

struct PcLodBuilder {
    config: PcLodConfig,
    nodes: Vec<PcLodNode>,
    leaf_meshes: Vec<Mesh>,
    node_lods: Vec<Vec<Mesh>>,
}

impl PcLodBuilder {
    fn build_node<C: PointColor>(&mut self, points: Vec<PcLodPoint<C>>, depth: u32) -> usize {
        let bounds = Aabb::from_points(&points);
        let representative = representative_point(&points);
        let point_count = points.len();
        let is_leaf = !split::should_split(&self.config, depth, &points, bounds);
        let node_lods = if is_leaf {
            None
        } else {
            self.node_lods_from_points(&points)
        };
        let node_id = self.nodes.len();
        self.nodes.push(PcLodNode {
            bounds,
            representative,
            point_count,
            node_lods,
            children: [None; 8],
            leaf_mesh: None,
        });

        if is_leaf {
            let leaf_mesh = self.leaf_meshes.len();
            let ordered = progressive_leaf_points(points);
            self.leaf_meshes.push(mesh_from_points(ordered));
            self.nodes[node_id].leaf_mesh = Some(leaf_mesh);
            return node_id;
        }

        let center = bounds.center();
        let mut children: [Vec<PcLodPoint<C>>; 8] = std::array::from_fn(|_| Vec::new());
        for point in points {
            let child = octant(point.position, center);
            children[child].push(point);
        }

        for (child_index, child_points) in children.into_iter().enumerate() {
            if child_points.is_empty() {
                continue;
            }
            self.nodes[node_id].children[child_index] =
                Some(self.build_node(child_points, depth + 1));
        }

        node_id
    }

    fn node_lods_from_points<C: PointColor>(&mut self, points: &[PcLodPoint<C>]) -> Option<usize> {
        let min_source_points = self.config.leaf_point_count.saturating_mul(4).max(1);
        if points.len() < min_source_points || self.config.node_lod_point_count == 0 {
            return None;
        }

        let max_target = self.config.node_lod_point_count.min(points.len() / 2);
        let lods = point_lods_from_targets(points, &NODE_LOD_TARGETS, max_target);
        if lods.is_empty() {
            return None;
        }

        let index = self.node_lods.len();
        self.node_lods.push(lods);
        Some(index)
    }
}

struct PcLodNode {
    bounds: Aabb,
    representative: PcLodPoint,
    point_count: usize,
    node_lods: Option<usize>,
    children: [Option<usize>; 8],
    leaf_mesh: Option<usize>,
}

impl PcLodNode {
    fn projected_diameter_px(
        &self,
        view: Matrix4<f32>,
        viewport_height: f32,
        fov_y_deg: f32,
    ) -> f32 {
        let center = self.bounds.center();
        let view_center = view * Vector4::new(center.x, center.y, center.z, 1.0);
        let radius = self.bounds.radius().max(0.0001);
        let depth = (-view_center.z - radius).max(0.0001);
        let focal_px = viewport_height * 0.5 / (fov_y_deg.to_radians() * 0.5).tan();
        radius * 2.0 * focal_px / depth
    }

    fn projected_screen_rect(
        &self,
        view_proj: Matrix4<f32>,
        viewport: [f32; 2],
    ) -> Option<ScreenRect> {
        let mut all_left = true;
        let mut all_right = true;
        let mut all_below = true;
        let mut all_above = true;
        let mut all_before_near = true;
        let mut all_after_far = true;
        let mut crosses_eye = false;
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        let mut visible_corner_count = 0usize;

        for corner in self.bounds.corners() {
            let clip = view_proj * Vector4::new(corner.x, corner.y, corner.z, 1.0);

            all_left &= clip.x < -clip.w;
            all_right &= clip.x > clip.w;
            all_below &= clip.y < -clip.w;
            all_above &= clip.y > clip.w;
            all_before_near &= clip.z < 0.0;
            all_after_far &= clip.z > clip.w;

            if clip.w <= 0.0 {
                crosses_eye = true;
                continue;
            }

            let ndc = [clip.x / clip.w, clip.y / clip.w];
            let screen = [
                ((ndc[0] * 0.5 + 0.5) * viewport[0]).clamp(0.0, viewport[0]),
                ((1.0 - (ndc[1] * 0.5 + 0.5)) * viewport[1]).clamp(0.0, viewport[1]),
            ];
            for axis in 0..2 {
                min[axis] = min[axis].min(screen[axis]);
                max[axis] = max[axis].max(screen[axis]);
            }
            visible_corner_count += 1;
        }

        if all_left || all_right || all_below || all_above || all_before_near || all_after_far {
            return None;
        }

        if visible_corner_count == 0 || crosses_eye {
            return Some(ScreenRect::full(viewport));
        }

        Some(ScreenRect { min, max })
    }
}

#[derive(Debug, Clone, Copy)]
struct ScreenRect {
    min: [f32; 2],
    max: [f32; 2],
}

impl ScreenRect {
    fn full(viewport: [f32; 2]) -> Self {
        Self {
            min: [0.0, 0.0],
            max: viewport,
        }
    }

    fn area(self) -> f32 {
        let width = (self.max[0] - self.min[0]).abs().max(1.0);
        let height = (self.max[1] - self.min[1]).abs().max(1.0);
        width * height
    }
}

#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: Point3<f32>,
    max: Point3<f32>,
}

impl Aabb {
    fn from_points<C: PointColor>(points: &[PcLodPoint<C>]) -> Self {
        let mut min = Point3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut max = Point3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for point in points {
            for axis in 0..3 {
                min[axis] = min[axis].min(point.position[axis]);
                max[axis] = max[axis].max(point.position[axis]);
            }
        }
        Self { min, max }
    }

    fn center(self) -> Point3<f32> {
        Point3::from_vec((self.min.to_vec() + self.max.to_vec()) * 0.5)
    }

    fn radius(self) -> f32 {
        (self.max - self.center()).magnitude()
    }

    fn corners(self) -> [Point3<f32>; 8] {
        [
            Point3::new(self.min.x, self.min.y, self.min.z),
            Point3::new(self.max.x, self.min.y, self.min.z),
            Point3::new(self.min.x, self.max.y, self.min.z),
            Point3::new(self.max.x, self.max.y, self.min.z),
            Point3::new(self.min.x, self.min.y, self.max.z),
            Point3::new(self.max.x, self.min.y, self.max.z),
            Point3::new(self.min.x, self.max.y, self.max.z),
            Point3::new(self.max.x, self.max.y, self.max.z),
        ]
    }
}

fn representative_point<C: PointColor>(points: &[PcLodPoint<C>]) -> PcLodPoint {
    let mut position = Vector3::new(0.0, 0.0, 0.0);
    let mut normal = Vector3::new(0.0, 0.0, 0.0);
    let mut color = [0.0; 4];
    let inv_len = 1.0 / points.len().max(1) as f32;

    for point in points {
        position += Vector3::new(point.position[0], point.position[1], point.position[2]);
        normal += Vector3::new(point.normal[0], point.normal[1], point.normal[2]);
        if let Some(rgba) = point.color.rgba() {
            for (dst, src) in color.iter_mut().zip(rgba) {
                *dst += src;
            }
        }
    }

    position *= inv_len;
    normal = if normal.magnitude2() > 0.0 {
        normal.normalize()
    } else {
        Vector3::unit_y()
    };
    for channel in &mut color {
        *channel *= inv_len;
    }

    PcLodPoint {
        position: position.into(),
        normal: normal.into(),
        color,
    }
}

// The two construction formats share partitioning and sampling. The compiler
// can eliminate color work for the zero-sized uniform case.
trait PointColor: Copy {
    fn rgba(self) -> Option<Color>;
}
impl PointColor for Color {
    fn rgba(self) -> Option<Color> {
        Some(self)
    }
}
impl PointColor for () {
    fn rgba(self) -> Option<Color> {
        None
    }
}

fn mesh_from_points<C: PointColor>(points: Vec<PcLodPoint<C>>) -> Mesh {
    let mut positions = Vec::with_capacity(points.len());
    let mut normals = Vec::with_capacity(points.len());
    let mut colors = points
        .first()
        .and_then(|p| p.color.rgba())
        .map(|_| Vec::with_capacity(points.len()));
    for point in points {
        positions.push(point.position);
        normals.push(point.normal);
        if let (Some(colors), Some(color)) = (&mut colors, point.color.rgba()) {
            colors.push(color);
        }
    }

    let mesh = Mesh::new(positions).with_normals(normals);
    match colors {
        Some(colors) => mesh.with_colors(colors),
        None => mesh,
    }
}

// Each target is a multiple of the previous one, so evenly spaced samples
// are nested. Append only new indices, then the remaining full-resolution
// points. The temporary mask is local to this leaf.
fn progressive_leaf_points<C: PointColor>(points: Vec<PcLodPoint<C>>) -> Vec<PcLodPoint<C>> {
    let count = points.len();
    if count <= LEAF_LOD_TARGETS[0] {
        return points;
    }

    let mut ordered = Vec::with_capacity(count);
    let mut used = vec![false; count];
    for target in LEAF_LOD_TARGETS {
        if target >= count {
            break;
        }
        for index in sample_indices(count, target) {
            if !used[index] {
                ordered.push(points[index]);
                used[index] = true;
            }
        }
        debug_assert_eq!(ordered.len(), target);
    }
    for (point, sampled) in points.into_iter().zip(used) {
        if !sampled {
            ordered.push(point);
        }
    }
    ordered
}

fn point_lods_from_targets<C: PointColor>(
    points: &[PcLodPoint<C>],
    targets: &[usize],
    max_target: usize,
) -> Vec<Mesh> {
    let mut lods = Vec::new();
    let mut last_count = 0usize;

    for target in targets {
        let target = (*target).min(max_target);
        if target == 0 || target >= points.len() {
            break;
        }

        let sampled = sample_points(points, target);
        if sampled.len() == last_count || sampled.len() >= points.len() {
            continue;
        }
        last_count = sampled.len();
        lods.push(mesh_from_points(sampled));
    }

    lods
}

fn sample_points<C: PointColor>(
    points: &[PcLodPoint<C>],
    target_count: usize,
) -> Vec<PcLodPoint<C>> {
    if target_count >= points.len() {
        return points.to_vec();
    }

    sample_indices(points.len(), target_count)
        .map(|index| points[index])
        .collect()
}

fn sample_indices(count: usize, target: usize) -> impl Iterator<Item = usize> {
    // The product can exceed usize on 32-bit targets.
    (0..target).map(move |i| (i as u64 * count as u64 / target as u64) as usize)
}

fn dynamic_proxy_mesh(colored: bool) -> Mesh {
    let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
    let mesh = Mesh::new_with_usage(usage, Vec::new()).with_stream_usage(
        MeshStreamId::NORMAL,
        usage,
        Vec::<Normal>::new(),
    );
    if colored {
        mesh.with_stream_usage(MeshStreamId::COLOR, usage, Vec::<Color>::new())
    } else {
        mesh
    }
}

fn dynamic_bounds_mesh() -> Mesh {
    let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
    Mesh::new_with_usage(usage, Vec::new()).with_stream_usage(
        MeshStreamId::COLOR,
        usage,
        Vec::<Color>::new(),
    )
}

fn bounds_lines(bounds: &[(Aabb, PcLodBoundsKind)]) -> (Vec<Position>, Vec<Color>) {
    let mut positions = Vec::with_capacity(bounds.len() * 24);
    let mut colors = Vec::with_capacity(bounds.len() * 24);

    for (bounds, kind) in bounds {
        let color = match kind {
            PcLodBoundsKind::Proxy => [0.15, 0.95, 1.0, 0.95],
            PcLodBoundsKind::NodeLod => [1.0, 0.45, 0.0, 0.85],
            PcLodBoundsKind::Leaf => [1.0, 0.85, 0.10, 0.75],
        };
        let corners = bounds.corners();
        for (a, b) in AABB_EDGES {
            positions.push(point_to_position(corners[a]));
            positions.push(point_to_position(corners[b]));
            colors.push(color);
            colors.push(color);
        }
    }

    (positions, colors)
}

const AABB_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 3),
    (3, 2),
    (2, 0),
    (4, 5),
    (5, 7),
    (7, 6),
    (6, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

fn point_to_position(point: Point3<f32>) -> Position {
    [point.x, point.y, point.z]
}

fn octant(position: Position, center: Point3<f32>) -> usize {
    let mut index = 0;
    if position[0] >= center.x {
        index |= 1;
    }
    if position[1] >= center.y {
        index |= 2;
    }
    if position[2] >= center.z {
        index |= 4;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(count: usize) -> Vec<PcLodPoint> {
        (0..count)
            .map(|i| PcLodPoint {
                position: [i as f32, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 4],
            })
            .collect()
    }

    #[test]
    fn small_allowances_keep_coverage_and_never_exceed_budget() {
        let lod = PcLod::from_points(
            points(8192),
            PcLodConfig {
                leaf_point_count: 1024,
                ..Default::default()
            },
        );
        for allowance in [0, 1, 7, 8, 1024, 8000, 8192] {
            let mut selected = PcLodSelection::default();
            lod.collect_leaves(lod.root.unwrap(), &mut selected.leaf_meshes);
            assert_eq!(selected.fit(&lod, allowance), allowance < 8192);
            selected.finish_stats(&lod);
            assert!(selected.stats.drawn_points() <= allowance);
            if allowance >= 8 {
                assert_eq!(selected.leaf_meshes.len(), 8);
                assert!(selected.leaf_meshes.iter().all(|l| l.point_count > 0));
            } else {
                assert_eq!(selected.proxies.len(), allowance.min(1));
            }
        }
        let root = &lod.nodes[lod.root.unwrap()];
        for allowance in [1, 512, 2048] {
            let mut selected = PcLodSelection::default();
            selected.node_lods.push(
                lod.node_lod_for(root, ScreenRect::full([2048., 1.]))
                    .unwrap(),
            );
            selected.fit(&lod, allowance);
            selected.finish_stats(&lod);
            assert_eq!(selected.stats.drawn_points(), allowance);
        }
    }

    #[test]
    #[ignore = "requires a wgpu adapter"]
    fn gpu_budget_across_clouds_and_passes() {
        let cx = pollster::block_on(WCx::new_headless()).unwrap();
        let mut view = crate::view::View3d::new(cx.device, cx.queue, 64, 64, 5.);
        let colored = PcLod::from_points(points(4096), Default::default());
        let uniform = PcLod::from_uniform_points(
            points(4096)
                .into_iter()
                .map(|p| PcLodPoint {
                    position: p.position,
                    normal: p.normal,
                    color: (),
                })
                .collect(),
            [1.; 4],
            Default::default(),
        );
        let render = |view: &mut crate::view::View3d, clouds: &[&PcLod]| {
            view.render_drawables(|cx, pass| {
                pass.trackball = None;
                pass.set_point_cloud_count(clouds.len());
                for cloud in clouds {
                    pass.draw(cx, *cloud);
                }
            });
            assert!(view.cx.errors.is_empty());
            let stats = view.cx.point_cache_stats();
            assert!(stats.resident_bytes <= stats.budget_bytes);
            stats
        };
        view.cx.set_point_cloud_budget(2 * 40 * 512);
        let first = render(&mut view, &[&uniform, &colored]);
        assert_eq!(first.limited_clouds, 2);
        assert_eq!(colored.stats().drawn_points(), 512);
        assert_eq!(
            colored.leaf_meshes[0]
                .positions()
                .get(&mut view.cx)
                .buffer
                .size(),
            512 * 12
        );
        assert_eq!(
            first.resident_bytes,
            512 * 40 + uniform.stats().drawn_points() as u64 * 24
        );
        assert_eq!(render(&mut view, &[&uniform, &colored]).evictions, 0);
        view.cx.set_point_cloud_budget(40 * 512);
        assert_eq!(view.cx.point_cache_stats().resident_bytes, 40 * 512);
        assert_eq!(render(&mut view, &[&colored]).evictions, 1);
        assert!(render(&mut view, &[&uniform]).evictions > 1);
        view.cx.set_point_cloud_budget(1 << 20);
        render(&mut view, &[&uniform, &colored]);
        assert_eq!(
            colored.leaf_meshes[0]
                .positions()
                .get(&mut view.cx)
                .buffer
                .size(),
            4096 * 12
        );
        drop(colored);
        drop(uniform);
        assert_eq!(view.cx.point_cache_stats().resident_bytes, 0);
    }

    #[test]
    fn uniform_cloud_omits_color_streams_at_every_level() {
        assert_eq!(std::mem::size_of::<PcLodPoint<()>>(), 24);
        let config = PcLodConfig {
            leaf_point_count: 1024,
            ..Default::default()
        };
        let source = points(8192);
        let compact = source
            .iter()
            .map(|p| PcLodPoint {
                position: p.position,
                normal: p.normal,
                color: (),
            })
            .collect();
        let uniform = PcLod::from_uniform_points(compact, [0.5; 4], config.clone());
        let colored = PcLod::from_points(source, config);
        assert_eq!(uniform.node_count(), colored.node_count());
        for (lod, has_colors) in [(&uniform, false), (&colored, true)] {
            assert!(!lod.node_lods.is_empty());
            let proxies = lod.proxy_mesh.borrow();
            for mesh in lod
                .leaf_meshes
                .iter()
                .chain(lod.node_lods.iter().flatten())
                .chain([&*proxies])
            {
                assert_eq!(
                    mesh.stream::<Color>(MeshStreamId::COLOR).is_some(),
                    has_colors
                );
            }
        }
        let (color, tinted) = uniform.uniform.as_ref().unwrap();
        tinted.update_tinted(uniform.material(), *color);
        assert_eq!(tinted.get_front_color(), [0.5; 4]);
        uniform.material().set_back_color([1., 0.5, 0., 0.25]);
        tinted.update_tinted(uniform.material(), *color);
        assert_eq!(tinted.get_back_color(), [0.5, 0.25, 0., 0.125]);
    }

    #[test]
    fn distant_point_gets_its_own_leaf_without_losing_points() {
        let mut source = points(4097);
        source[4096].position[0] = 100_000.0;
        let lod = PcLod::from_points(source, PcLodConfig::default());
        let root = &lod.nodes[lod.root.unwrap()];
        assert_eq!(lod.leaf_count(), 2);
        let cluster = &lod.nodes[root.children[6].unwrap()];
        let isolated = &lod.nodes[root.children[7].unwrap()];
        assert_eq!(cluster.bounds.max.x, 4095.0);
        assert_eq!(isolated.bounds.min.x, 100_000.0);
        assert_eq!(
            lod.leaf_meshes[cluster.leaf_mesh.unwrap()].vertex_count(),
            Some(4096)
        );
        assert_eq!(
            lod.leaf_meshes[isolated.leaf_mesh.unwrap()].vertex_count(),
            Some(1)
        );
    }

    #[test]
    fn distribution_check_ignores_flat_surface_noise_and_respects_limits() {
        let config = PcLodConfig::default();
        let split = |points: &[PcLodPoint], depth| {
            split::should_split(&config, depth, points, Aabb::from_points(points))
        };
        let mut source = points(4096);
        for (i, point) in source.iter_mut().enumerate() {
            point.position = [(i % 64) as f32, (i / 64) as f32, 0.0];
        }
        assert!(!split(&source, 0));
        source[0].position[2] = 0.1;
        assert!(!split(&source, 0));
        source[0].position[1] = -1000.0;
        assert!(split(&source, 0));
        assert!(!split(&source[..2048], 0));
        assert!(!split(&source, config.max_depth));
    }

    #[test]
    fn leaf_prefixes_preserve_samples_and_full_resolution() {
        let source = points(131_079);
        let ordered = progressive_leaf_points(source.clone());
        assert_eq!(ordered.len(), source.len());
        let positions = |points: &[PcLodPoint]| {
            points
                .iter()
                .map(|p| p.position[0] as usize)
                .collect::<Vec<_>>()
        };
        for target in LEAF_LOD_TARGETS {
            let mut prefix = positions(&ordered[..target]);
            prefix.sort_unstable();
            assert_eq!(prefix, positions(&sample_points(&source, target)));
        }
        let mut full = positions(&ordered);
        full.sort_unstable();
        assert_eq!(full, positions(&source));
    }

    #[test]
    fn depth_limited_leaf_uses_full_mesh_above_last_coarse_level() {
        let lod = PcLod::from_points(
            points(3000),
            PcLodConfig {
                max_depth: 0,
                leaf_point_count: 512,
                ..Default::default()
            },
        );
        assert!(lod.node_lods.is_empty());
        assert_eq!(lod.leaf_meshes[0].vertex_count(), Some(3000));
        let draw_count = |pixels| lod.leaf_draw_count(3000, ScreenRect::full([pixels, 1.0]));
        assert_eq!(draw_count(512.0), 512);
        assert_eq!(draw_count(512.1), 2048);
        assert_eq!(draw_count(2049.0), 3000);
    }
}
