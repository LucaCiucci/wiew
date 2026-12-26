mod buf;
pub mod camera;
mod context;
pub mod drawable;
pub mod id;
pub mod instance;
pub mod mesh;
mod pass;
mod point_cache;
pub use point_cache::PointCacheStats;
pub mod provided;
pub mod readback;
pub mod render_target;
pub mod resource;
pub mod view;

pub use buf::*;
pub use context::*;
pub use pass::*;

// Wiew uses dense vertex slots in wgpu's sparse layout array.
fn vertex_layouts<const N: usize>(
    layouts: [wgpu::VertexBufferLayout<'static>; N],
) -> [Option<wgpu::VertexBufferLayout<'static>>; N] {
    layouts.map(Some)
}

#[cfg(feature = "egui")]
pub mod egui_view;

#[cfg(feature = "egui")]
pub use egui_wgpu;
