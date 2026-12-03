use crate::graph::{Graph, Value, dimensions, shape};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, MetalStorage, Storage, Tensor, op::BackpropOp};
use objc2::{AnyThread, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSDictionary, NSNumber};
use objc2_metal::{MTLCommandQueue, MTLDevice};
use objc2_metal_performance_shaders::MPSDataType;
use objc2_metal_performance_shaders_graph::{
    MPSGraphCompilationDescriptor, MPSGraphDevice, MPSGraphExecutable, MPSGraphOptimization,
    MPSGraphReducedPrecisionFastMath, MPSGraphShapedType, MPSGraphTensor, MPSGraphTensorData,
};
use std::collections::BTreeMap;

pub(crate) type Symbols = BTreeMap<String, Value>;

pub(crate) struct Runtime {
    device: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    gpu: Retained<MPSGraphDevice>,
}

impl Runtime {
    pub(crate) fn new(device: &Device, coord: &mimic_gencoord::GenCoord) -> Result<Self> {
        ensure!(
            coord.joint_count() == 29,
            "compiled G1 models require 29 joints"
        );
        let metal = device.as_metal_device()?;
        let raw = metal.metal_device().as_ref();
        let queue = raw
            .newCommandQueue()
            .context("cannot create a Metal command queue")?;
        // SAFETY: The MPS device and execution queue use the same physical device as Candle.
        let gpu = unsafe { MPSGraphDevice::deviceWithMTLDevice(raw) };
        Ok(Self {
            device: device.clone(),
            queue,
            gpu,
        })
    }
}

struct Slot {
    key: String,
    dims: Vec<usize>,
    shape: Retained<NSArray<NSNumber>>,
}

impl Slot {
    fn new(key: String, dims: Vec<usize>) -> Self {
        Self {
            key,
            shape: shape(&dims),
            dims,
        }
    }

    fn data(&self, owner: &Tensor) -> Result<Retained<MPSGraphTensorData>> {
        let (storage, layout) = owner.storage_and_layout();
        let Storage::Metal(storage) = &*storage else {
            anyhow::bail!("{} must be on Metal", self.key)
        };
        ensure!(
            layout.is_contiguous() && layout.start_offset() == 0,
            "invalid storage for {}",
            self.key
        );
        // SAFETY: The caller retains the contiguous Candle owner until synchronous execution finishes.
        Ok(unsafe {
            MPSGraphTensorData::initWithMTLBuffer_shape_dataType(
                MPSGraphTensorData::alloc(),
                storage.buffer().as_ref(),
                &self.shape,
                MPSDataType::Float32,
            )
        })
    }

    fn output(&self, device: &Device) -> Result<Tensor> {
        let count = self
            .dims
            .iter()
            .try_fold(1usize, |n, &x| n.checked_mul(x))
            .context("Metal tensor size overflow")?;
        let metal = device.as_metal_device()?;
        let buffer = metal.new_buffer(count, DType::F32, "SuperMimic segment output")?;
        let storage = MetalStorage::new(buffer, metal.clone(), count, DType::F32);
        Ok(Tensor::from_storage(
            Storage::Metal(storage),
            self.dims.as_slice(),
            BackpropOp::none(),
            false,
        ))
    }
}

pub(crate) struct Executable {
    handle: Retained<MPSGraphExecutable>,
    inputs: Vec<Slot>,
    outputs: Vec<Slot>,
}

fn ordered(values: &Symbols, order: Retained<NSArray<MPSGraphTensor>>) -> Result<Vec<Slot>> {
    order
        .iter()
        .map(|node| {
            let (name, value) = values
                .iter()
                .find(|(_, v)| **v == node)
                .context("unknown compiled MPSGraph tensor")?;
            Ok(Slot::new(name.clone(), dimensions(value)?))
        })
        .collect()
}

impl Executable {
    pub(crate) fn compile(
        runtime: &Runtime,
        graph: &Graph,
        inputs: &Symbols,
        outputs: &Symbols,
    ) -> Result<Self> {
        let mut types = Vec::with_capacity(inputs.len());
        for tensor in inputs.values() {
            // SAFETY: The descriptor exactly matches its float32 placeholder.
            let ty = unsafe {
                MPSGraphShapedType::initWithShape_dataType(
                    MPSGraphShapedType::alloc(),
                    Some(&shape(&dimensions(tensor)?)),
                    MPSDataType::Float32,
                )
            };
            types.push(ty);
        }
        let feeds = NSDictionary::from_slices(
            &inputs.values().map(|x| &**x).collect::<Vec<_>>(),
            &types.iter().map(|x| &**x).collect::<Vec<_>>(),
        );
        let targets = NSArray::from_retained_slice(&outputs.values().cloned().collect::<Vec<_>>());
        // SAFETY: All named feeds and results belong to this graph; Level0 uses the supplied GPU.
        unsafe {
            let options = MPSGraphCompilationDescriptor::new();
            options.setOptimizationLevel(MPSGraphOptimization::Level0);
            if objc2::available!(macos = 26.0) {
                options.setReducedPrecisionFastMath(MPSGraphReducedPrecisionFastMath::None);
            }
            let handle = graph
                .0
                .compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor(
                    Some(&runtime.gpu),
                    &feeds,
                    &targets,
                    None,
                    Some(&options),
                );
            let input_order = handle
                .feedTensors()
                .context("compiled graph has no feeds")?;
            let output_order = handle
                .targetTensors()
                .context("compiled graph has no outputs")?;
            Ok(Self {
                inputs: ordered(inputs, input_order)?,
                outputs: ordered(outputs, output_order)?,
                handle,
            })
        }
    }

    pub(crate) fn run<'a>(
        &self,
        runtime: &Runtime,
        get: impl Fn(&str) -> Option<&'a Tensor>,
    ) -> Result<BTreeMap<String, Tensor>> {
        let mut owners = Vec::with_capacity(self.inputs.len());
        let mut feeds = Vec::with_capacity(self.inputs.len());
        for slot in &self.inputs {
            let input =
                get(&slot.key).with_context(|| format!("missing segment input {}", slot.key))?;
            ensure!(
                input.dtype() == DType::F32
                    && input.dims() == slot.dims
                    && input.device().same_device(&runtime.device),
                "invalid shape, dtype or device for {}",
                slot.key
            );
            let tensor = if input.is_contiguous() && input.layout().start_offset() == 0 {
                input.clone()
            } else {
                input.detach().force_contiguous()?
            };
            feeds.push(slot.data(&tensor)?);
            owners.push(tensor);
        }
        let mut outputs = BTreeMap::new();
        let mut targets = Vec::with_capacity(self.outputs.len());
        for slot in &self.outputs {
            let output = slot.output(&runtime.device)?;
            targets.push(slot.data(&output)?);
            outputs.insert(slot.key.clone(), output);
        }
        let feeds = NSArray::from_retained_slice(&feeds);
        let targets = NSArray::from_retained_slice(&targets);
        runtime.device.synchronize()?;
        // SAFETY: The executable supplies both array orders. Its synchronous entry point finishes every write before the Candle tensors are returned or the input owners drop.
        unsafe {
            self.handle
                .runWithMTLCommandQueue_inputsArray_resultsArray_executionDescriptor(
                    &runtime.queue,
                    &feeds,
                    Some(&targets),
                    None,
                )
        };
        Ok(outputs)
    }
}
