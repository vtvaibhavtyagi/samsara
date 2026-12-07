# Native Rust 3D Elemental Simulation World

A native Rust **3D open-world simulation** built around procedural geometry, a **five-element physics and field layer** (**Rocks, Water, Air, Fire, and Ether**), rock mineral variants, and an authoritative off-chain simulation loop with an optional asynchronous settlement layer.

## Core Design Principles

* **Geometry-First, Tiny Assets:** Terrain, structures, grass clusters, and trees are generated procedurally in code and shaded in WGSL rather than relying on heavy external 3D asset packs.
* **Full 3D Simulation:** Spatial state lives in 3D chunks (`x, y, z` using `glam::IVec3` / `Vec3`, `+Y` up) with fixed-timestep ticks (`20–30 Hz`) for diffusion, reactions, and physics, paired with slower (`1–5 Hz`) ticks for climate, wear, and ecological succession.
* **Five Base Elements + Mineral Variants:** Keep the core physics set focused on **Rocks, Water, Air, Fire, and Ether**, and model rock mineral sub-types (such as `Basalt`, `Granite`, `Quartz`, `Clay`, and `OreVein`) plus crafted/derived materials on top.
* **Off-Chain Authority, Optional Settlement:** Gameplay, terrain edits, crafting, and world evolution run authoritatively off-chain; any blockchain ownership or transfer integration sits behind an asynchronous background boundary.

## Tech Stack

* **Windowing & Input:** `winit`
* **3D Rendering & Compute:** `wgpu` (targeting Metal on macOS, Vulkan, and DirectX 12) + WGSL shaders
* **3D Math:** `glam` (`1 unit = 1 metre`, `+Y` up)
* **Rigid-Body & Character Physics:** `rapier3d` (with greedy 3D box merging for static chunk colliders and a kinematic character controller)
* **UI Overlay:** `egui` (`egui-wgpu`, `egui-winit`)
* **Serialization & Math/Noise Helpers:** `serde`, `bytemuck`, `noise`

## Workspace Structure

```text
world-sim/
├── Cargo.toml
└── crates/
    ├── sim-core/          # Pure Rust: 5 elements, minerals, 3D chunks, solver, commands/events
    ├── proc-geom/         # Pure Rust: face-culled chunk meshes, flora, #[repr(C)] GPU layouts
    ├── persistence/       # Seed terrain/veins, snapshots, delta logs, optional async settlement
    ├── render-wgpu/       # winit + wgpu + glam + egui: window, camera, buffers, passes, shaders
    └── sim-cli-or-server/ # Headless runner for simulation tests, benchmarks, or hosting
```

## Key Architecture & Patterns

* **Command Queue & Event Bus:** Player edits, crafting, and world mutations enter as `SimCommand`s on a fixed tick and emit `SimEvent`s (`ChunkMeshDirty`, `ChunkBuffersDirty`, etc.) to decoupled consumers.
* **Chunk Tiers & Dirty Flags:** Classify chunks into `Active`, `Warm`, and `Cold` tiers and track dirty flags so idle regions skip unnecessary simulation, collider rebuilds, or remeshing.
* **GPU State Buffers:** Use instance buffers (`VertexStepMode::Instance`) for repeated 3D objects/flora and storage buffers (`wgpu::BufferUsages::STORAGE`, double-buffered for compute diffusion) for spatial fields.

## Getting Started Roadmap

1. **Bootstrap Workspace & Window:** Set up the Cargo workspace, `winit` event loop, `wgpu` surface/depth pipeline, and a `glam` 3D camera.
2. **Build `sim-core` & 3D Chunks:** Implement `ElementId`, `RockMineral`, `CellState`, `Chunk`, and fixed-timestep heat/ether/fluid/reaction ticks.
3. **Add `proc-geom` & `rapier3d` Sync:** Generate face-culled 3D meshes and merged cuboid colliders from solid chunk cells, wired to a kinematic player controller.
4. **Layer Flora, Crafting & Persistence:** Add procedural grass/trees, material combination rules, and seed + snapshot/delta-log persistence.