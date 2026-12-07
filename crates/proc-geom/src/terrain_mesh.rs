use bytemuck::{Pod, Zeroable};
use glam::{IVec2, Vec3};

/// World-space width/depth of one sculpted terrain chunk in metres.
pub const TERRAIN_CHUNK_SIZE: f32 = 32.0;
/// Number of quads along each axis per terrain chunk (1.0m vertex spacing).
pub const TERRAIN_CHUNK_SUBDIVS: usize = 32;

/// Input sample at a world `(x, z)` coordinate used to construct a `TerrainVertex`.
#[derive(Debug, Clone, Copy)]
pub struct TerrainPoint {
    pub height: f32,
    pub normal: Vec3,
    pub moisture: f32,
    pub mineral_mix: f32,
    pub cavity_ao: f32,
}

/// GPU-ready smooth terrain vertex layout (`#[repr(C)]`, 40 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// `[moisture, elevation_norm, mineral_mix, cavity_ao]`
    pub terrain_data: [f32; 4],
}

/// Smooth indexed triangle mesh for one terrain chunk.
#[derive(Debug, Clone, Default)]
pub struct TerrainChunkMesh {
    pub chunk_coord: IVec2,
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
}

/// Builds a seamless, contour-aligned smooth triangle mesh for terrain chunk `chunk_coord`.
///
/// Adjacent chunks share identical boundary vertex coordinates and central-difference normals,
/// producing zero cracks or normal seams across chunk borders.
pub fn build_terrain_chunk_mesh<F>(chunk_coord: IVec2, sample_fn: F) -> TerrainChunkMesh
where
    F: Fn(f32, f32) -> TerrainPoint,
{
    let n = TERRAIN_CHUNK_SUBDIVS;
    let verts_per_side = n + 1;
    let step = TERRAIN_CHUNK_SIZE / n as f32;
    let origin_x = chunk_coord.x as f32 * TERRAIN_CHUNK_SIZE;
    let origin_z = chunk_coord.y as f32 * TERRAIN_CHUNK_SIZE;

    let mut vertices = Vec::with_capacity(verts_per_side * verts_per_side);
    for gz in 0..verts_per_side {
        let wz = origin_z + gz as f32 * step;
        for gx in 0..verts_per_side {
            let wx = origin_x + gx as f32 * step;
            let s = sample_fn(wx, wz);
            let elev_norm = (s.height / 50.0).clamp(-0.5, 1.5);
            vertices.push(TerrainVertex {
                position: [wx, s.height, wz],
                normal: s.normal.into(),
                terrain_data: [s.moisture, elev_norm, s.mineral_mix, s.cavity_ao],
            });
        }
    }

    let mut indices = Vec::with_capacity(n * n * 6);
    let stride = verts_per_side as u32;
    for gz in 0..n as u32 {
        for gx in 0..n as u32 {
            let i00 = gz * stride + gx;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;

            // Split quad along the diagonal with smaller height delta to avoid ridge sawtooths
            let h00 = vertices[i00 as usize].position[1];
            let h10 = vertices[i10 as usize].position[1];
            let h01 = vertices[i01 as usize].position[1];
            let h11 = vertices[i11 as usize].position[1];

            // Counter-clockwise winding viewed from +Y up
            if (h00 - h11).abs() <= (h10 - h01).abs() {
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            } else {
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }
    }

    TerrainChunkMesh {
        chunk_coord,
        vertices,
        indices,
    }
}
