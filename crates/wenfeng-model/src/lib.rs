//! `wenfeng-model`: Ultra-Lightweight 40-Layer TP4/SP4 DeepSeek-V4.1-Flash-1214 Inference Engine.
//! Loads unmodified Hugging Face `*.safetensors` directly on Rank 0 and streams TP4 shards over
//! 200GbE to Workers (`0 GiB` local disk on Ranks 1..3).

pub mod hf_loader;
pub mod kv_store;
pub mod plugins;
pub mod resident;
pub mod resident_engine;

pub const NUM_LAYERS: usize = 40;
pub const HIDDEN_SIZE: usize = 5120;
pub const VOCAB_LOCAL: usize = 32_320;
