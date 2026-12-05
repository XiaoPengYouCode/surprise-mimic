use std::path::Path;

use burn::tensor::{DType, Device, Tensor, TensorData};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};

use crate::{Error, Result, State};

/// Independent forward physics for the G1 nominal-origin evaluation protocol.
pub struct WarpOracle {
    model: Py<PyAny>,
    data: Py<PyAny>,
    step: Py<PyAny>,
    numpy: Py<PyAny>,
    worlds: usize,
}

impl WarpOracle {
    pub fn new(model_path: &Path, worlds: usize) -> Result<Self> {
        if worlds == 0 || i32::try_from(worlds).is_err() {
            return Err(Error::Invalid("invalid Warp world count".into()));
        }
        Python::attach(|py| -> Result<_> {
            if let Some(venv) = std::env::var_os("VIRTUAL_ENV") {
                let sys = py.import("sys")?;
                let version = sys.getattr("version_info")?;
                let major: u8 = version.getattr("major")?.extract()?;
                let minor: u8 = version.getattr("minor")?.extract()?;
                let site =
                    Path::new(&venv).join(format!("lib/python{major}.{minor}/site-packages"));
                if !site.is_dir() {
                    return Err(Error::Invalid(format!(
                        "the active venv does not contain Python {major}.{minor} packages"
                    )));
                }
                py.import("site")?
                    .call_method1("addsitedir", (site.as_os_str(),))?;
                sys.getattr("path")?
                    .call_method1("insert", (0, site.as_os_str()))?;
            }
            let mj = py.import("mujoco")?;
            let wp = py.import("warp")?;
            let mj_version: String = mj.getattr("__version__")?.extract()?;
            let wp_version: String = wp.getattr("__version__")?.extract()?;
            if mj_version != "3.17.0" || wp_version.split('+').next() != Some("1.18.0") {
                return Err(Error::Invalid(format!(
                    "expected MuJoCo 3.17.0 and Warp 1.18.0, found {mj_version} and {wp_version}"
                )));
            }
            wp.getattr("config")?.setattr("quiet", true)?;
            wp.call_method0("init")?;
            wp.call_method1("set_device", ("cpu",))?;
            let mw = py.import("mujoco_warp")?;
            let m = mj
                .getattr("MjModel")?
                .call_method1("from_binary_path", (model_path.as_os_str(),))?;
            for (name, want) in [
                ("nq", 36),
                ("nv", 35),
                ("nu", 29),
                ("npair", 502),
                ("nbody", 31),
            ] {
                if m.getattr(name)?.extract::<usize>()? != want {
                    return Err(Error::Invalid(format!(
                        "expected the tracking G1 model ({name}={want})"
                    )));
                }
            }
            m.getattr("opt")?.setattr("iterations", 10)?;
            let d = mj.getattr("MjData")?.call1((&m,))?;
            mj.call_method1("mj_forward", (&m, &d))?;
            let sizes = PyDict::new(py);
            sizes.set_item("pair_friction", worlds)?;
            sizes.set_item("body_ipos", worlds)?;
            let model_args = PyDict::new(py);
            model_args.set_item("batch_sizes", sizes)?;
            let model = mw.call_method("put_model", (&m,), Some(&model_args))?;
            model.getattr("opt")?.setattr("warn_overflow", 0)?;
            let data_args = PyDict::new(py);
            data_args.set_item("nworld", worlds)?;
            data_args.set_item("nconmax", 1066)?;
            data_args.set_item("njmax", 3398)?;
            let data = mw.call_method("put_data", (&m, &d), Some(&data_args))?;
            Ok(Self {
                model: model.unbind(),
                data: data.unbind(),
                step: mw.getattr("step")?.unbind(),
                numpy: py.import("numpy")?.into_any().unbind(),
                worlds,
            })
        })
    }

    /// Advance the G1 state by four nominal-domain MuJoCo Warp substeps.
    pub fn forward(&mut self, state: &State, ctrl: &Tensor<2>) -> Result<State> {
        let n = self.worlds;
        let device = state.qpos.device();
        Python::attach(|py| -> Result<_> {
            let data = self.data.bind(py);
            let np = self.numpy.bind(py);
            for (field, tensor, width) in [
                ("qpos", &state.qpos, 36),
                ("qvel", &state.qvel, 35),
                ("qacc_warmstart", &state.warm, 35),
                ("ctrl", ctrl, 29),
            ] {
                if tensor.dtype() != DType::F32 || tensor.dims() != [n, width] {
                    return Err(Error::Invalid(format!(
                        "Warp input {field} must be f32 [{n},{width}]"
                    )));
                }
                let host = tensor.clone().try_into_data().map_err(|err| {
                    Error::Invalid(format!("cannot read Warp input {field}: {err}"))
                })?;
                let array = np
                    .call_method1("frombuffer", (PyBytes::new(py, host.as_bytes()), "float32"))?
                    .call_method1("reshape", ((n, width),))?;
                data.getattr(field)?.call_method1("assign", (array,))?;
            }
            for _ in 0..4 {
                self.step.bind(py).call1((self.model.bind(py), data))?;
            }
            Ok(State {
                qpos: read(data, "qpos", n, 36, &device)?,
                qvel: read(data, "qvel", n, 35, &device)?,
                warm: read(data, "qacc_warmstart", n, 35, &device)?,
            })
        })
    }
}

fn read(
    data: &Bound<'_, PyAny>,
    name: &str,
    n: usize,
    width: usize,
    d: &Device,
) -> Result<Tensor<2>> {
    let bytes = data
        .getattr(name)?
        .call_method0("numpy")?
        .call_method0("tobytes")?;
    let bytes = bytes.extract::<&[u8]>().map_err(PyErr::from)?;
    if bytes.len() != n * width * 4 {
        return Err(Error::Invalid(format!(
            "unexpected Warp {name} output size"
        )));
    }
    let values = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_ne_bytes)
        .collect::<Vec<_>>();
    Ok(Tensor::from_data(TensorData::new(values, [n, width]), d))
}
