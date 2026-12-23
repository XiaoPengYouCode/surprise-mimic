//! Procedural terrain generator configuration and compiled terrain representations.

pub mod terrain_generator_cfg;

pub use terrain_generator_cfg::{
    GeneratedTerrain, MeshInvertedPyramidStairsTerrainCfg, MeshPyramidStairsTerrainCfg,
    SubTerrainCfg, SubTerrainEntry, TerrainBox, TerrainCfg, TerrainGeneratorCfg, TerrainGeometry,
};
