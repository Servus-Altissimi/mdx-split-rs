use std::path::PathBuf;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("onnx {stage}: {message}")]
    Onnx { stage: &'static str, message: String },

    #[error("model not found: {0}")]
    ModelNotFound(PathBuf),

    #[error("invalid model: {0}")]
    InvalidModel(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("cancelled")]
    Cancelled,
}

#[cfg(feature = "engine")]
impl Error {
    pub(crate) fn onnx<E: std::fmt::Display>(stage: &'static str) -> impl Fn(E) -> Error {
        move |e| Error::Onnx {
            stage,
            message: e.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_their_layer() {
        let cases = [
            (
                Error::Onnx {
                    stage: "separator",
                    message: "boom".into(),
                },
                "onnx separator: boom",
            ),
            (
                Error::ModelNotFound(PathBuf::from("/m/k.onnx")),
                "model not found: /m/k.onnx",
            ),
            (Error::InvalidModel("shape".into()), "invalid model: shape"),
            (Error::InvalidInput("empty".into()), "invalid input: empty"),
            (Error::Cancelled, "cancelled"),
        ];
        for (err, want) in cases {
            assert_eq!(err.to_string(), want);
        }
    }
}
