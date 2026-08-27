#![deny(rustdoc::broken_intra_doc_links)]

pub mod error;
#[cfg(feature = "engine")]
mod onnx;
#[cfg(feature = "engine")]
pub mod separate;
pub mod stft;

pub use error::{Error, Result};
#[cfg(feature = "engine")]
pub use separate::{DIM_F, HOP, N_FFT, SR, Separator, TRAINED_FRAMES};
pub use stft::Stft;
