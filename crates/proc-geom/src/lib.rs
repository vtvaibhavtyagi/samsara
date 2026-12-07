//! Procedural geometry and smooth sculpted terrain meshing.

pub mod terrain_mesh;

pub use terrain_mesh::{
    build_terrain_chunk_mesh, TerrainChunkMesh, TerrainPoint, TerrainVertex, TERRAIN_CHUNK_SIZE,
    TERRAIN_CHUNK_SUBDIVS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{IVec2, Vec3};

    #[test]
    fn terrain_chunk_mesh_has_expected_counts_and_seamless_edges() {
        let sample = |x: f32, z: f32| TerrainPoint {
            height: (x * 0.1).sin() * 4.0 + (z * 0.1).cos() * 3.0,
            normal: Vec3::Y,
            moisture: 0.5,
            mineral_mix: 0.5,
            cavity_ao: 1.0,
        };

        let m0 = build_terrain_chunk_mesh(IVec2::new(0, 0), sample);
        let m1 = build_terrain_chunk_mesh(IVec2::new(1, 0), sample);

        let expected_verts = (TERRAIN_CHUNK_SUBDIVS + 1) * (TERRAIN_CHUNK_SUBDIVS + 1);
        let expected_indices = TERRAIN_CHUNK_SUBDIVS * TERRAIN_CHUNK_SUBDIVS * 6;
        assert_eq!(m0.vertices.len(), expected_verts);
        assert_eq!(m0.indices.len(), expected_indices);

        // Shared border along x = TERRAIN_CHUNK_SIZE must match identically
        let stride = TERRAIN_CHUNK_SUBDIVS + 1;
        for gz in 0..stride {
            let right_edge = m0.vertices[gz * stride + TERRAIN_CHUNK_SUBDIVS];
            let left_edge = m1.vertices[gz * stride];
            assert_eq!(right_edge.position, left_edge.position);
        }
    }
}
