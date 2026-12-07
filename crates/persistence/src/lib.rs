//! World seed generation, sculpted terrain fields, and persistence.

pub mod terrain;

pub use terrain::{TerrainField, TerrainSample};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_field_is_deterministic_and_varied() {
        let f1 = TerrainField::new(42);
        let f2 = TerrainField::new(42);
        assert_eq!(f1.height_at(12.5, -34.0), f2.height_at(12.5, -34.0));

        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for z in (-120..=120).step_by(12) {
            for x in (-120..=120).step_by(12) {
                let h = f1.height_at(x as f32, z as f32);
                min_h = min_h.min(h);
                max_h = max_h.max(h);
            }
        }
        assert!(
            max_h - min_h > 10.0,
            "expected varied terrain relief, got range [{min_h}, {max_h}]"
        );
    }

    #[test]
    fn terrain_normals_are_unit_and_upward() {
        let field = TerrainField::new(1337);
        let n = field.normal_at(18.0, -9.0);
        assert!((n.length() - 1.0).abs() < 1e-4);
        assert!(n.y > 0.0);
    }
}
