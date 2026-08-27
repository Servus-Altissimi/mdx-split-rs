use std::path::Path;
use std::sync::Mutex;

use ort::session::{Session, SessionInputValue, builder::GraphOptimizationLevel};

use crate::error::{Error, Result};

#[allow(clippy::vec_init_then_push)]
pub(crate) fn open(path: &Path, stage: &'static str) -> Result<Mutex<Session>> {
    if !path.exists() {
        return Err(Error::ModelNotFound(path.to_path_buf()));
    }
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    #[cfg(feature = "xnnpack")]
    let session_threads = 1;
    #[cfg(not(feature = "xnnpack"))]
    let session_threads = threads;
    let mut builder = Session::builder()
        .map_err(Error::onnx(stage))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(Error::onnx(stage))?
        .with_memory_pattern(false)
        .map_err(Error::onnx(stage))?
        .with_intra_threads(session_threads)
        .map_err(Error::onnx(stage))?;
    #[cfg(feature = "xnnpack")]
    {
        builder = builder.with_intra_op_spinning(false).map_err(Error::onnx(stage))?;
    }
    #[cfg(not(feature = "xnnpack"))]
    let _ = threads;
    builder = builder
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(Error::onnx(stage))?;

    #[cfg(any(
        feature = "tensorrt",
        feature = "cuda",
        feature = "directml",
        feature = "coreml",
        feature = "nnapi",
        feature = "xnnpack"
    ))]
    {
        use ort::ep;
        let mut eps = Vec::new();
        #[cfg(feature = "tensorrt")]
        eps.push(ep::TensorRT::default().build());
        #[cfg(feature = "cuda")]
        eps.push(ep::CUDA::default().build());
        #[cfg(feature = "directml")]
        eps.push(ep::DirectML::default().build());
        #[cfg(feature = "coreml")]
        eps.push(ep::CoreML::default().build());
        #[cfg(feature = "nnapi")]
        eps.push(ep::NNAPI::default().build());
        #[cfg(feature = "xnnpack")]
        eps.push(
            ep::XNNPACK::default()
                .with_intra_op_num_threads(std::num::NonZeroUsize::new(threads).unwrap_or(std::num::NonZeroUsize::MIN))
                .build(),
        );
        builder = builder.with_execution_providers(eps).map_err(Error::onnx(stage))?;
    }
    let session = builder.commit_from_file(path).map_err(Error::onnx(stage))?;
    Ok(Mutex::new(session))
}

pub(crate) fn run_f32(
    session: &Mutex<Session>,
    stage: &'static str,
    output: &str,
    build: impl FnOnce() -> ort::Result<Vec<(&'static str, SessionInputValue<'static>)>>,
) -> Result<(Vec<i64>, Vec<f32>)> {
    let mut guard = session.lock().map_err(|_| Error::Onnx {
        stage,
        message: "session mutex poisoned".into(),
    })?;
    (|| -> ort::Result<_> {
        let outputs = guard.run(build()?)?;
        let (shape, data) = outputs[output].try_extract_tensor::<f32>()?;
        Ok((shape.to_vec(), data.to_vec()))
    })()
    .map_err(Error::onnx(stage))
}
