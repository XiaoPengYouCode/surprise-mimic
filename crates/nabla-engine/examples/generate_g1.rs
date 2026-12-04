use pyo3::prelude::*;
use std::env;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const ENGINE: &str = "8050a65daa71fbbcfe84b1b74d85443c2db960fa";
const RECIPE: &str = "55ba53a86121ddcceec908cc233bd3335ce92a48";
const MENAGERIE: &str = "f3b6013629c7b94f8ee93fd977b161fa8350f9bc";

fn revision(repo: &Path, expected: &str) -> Result<(), Box<dyn Error>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "HEAD"])
        .output()?;
    if !out.status.success() || std::str::from_utf8(&out.stdout)?.trim() != expected {
        return Err(format!("{} must be at {expected}", repo.display()).into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    let [engine, recipe, menagerie, python, dst] = args.as_slice() else {
        return Err("usage: generate_g1 ENGINE_CHECKOUT NABLAPO_CHECKOUT MENAGERIE_CHECKOUT PYTHON OUTPUT_DIRECTORY".into());
    };
    let engine = fs::canonicalize(engine)?;
    let recipe = fs::canonicalize(recipe)?;
    let menagerie = fs::canonicalize(menagerie)?;
    revision(&engine, ENGINE)?;
    revision(&recipe, RECIPE)?;
    revision(&menagerie, MENAGERIE)?;
    let dst = PathBuf::from(dst);
    fs::create_dir_all(&dst)?;
    let pkg = Command::new(python)
        .args([
            "-c",
            "import sysconfig;print(sysconfig.get_path('purelib'))",
        ])
        .output()?;
    if !pkg.status.success() {
        return Err("cannot locate upstream Python packages".into());
    }
    let site = std::str::from_utf8(&pkg.stdout)?.trim();
    let defines = Python::attach(|py| -> PyResult<Vec<String>> {
        py.import("site")?.call_method1("addsitedir", (site,))?;
        let sys = py.import("sys")?.getattr("path")?;
        for p in [engine.join("src"), recipe.join("src/nablapo/tasks")] {
            sys.call_method1("insert", (0, p.as_os_str()))?;
        }
        let model = py
            .import("g1.model")?
            .call_method1(
                "build_model",
                (menagerie.join("unitree_g1/scene_mjx.xml").as_os_str(), 10),
            )?
            .get_item(0)?;
        let opt = model.getattr("opt")?;
        let mask: i32 = py
            .import("mujoco")?
            .getattr("mjtDisableBit")?
            .getattr("mjDSBL_SENSOR")?
            .extract()?;
        opt.setattr(
            "disableflags",
            opt.getattr("disableflags")?.extract::<i32>()? | mask,
        )?;
        py.import("nablaengine.engines")?
            .call_method1("prefer_tree", (&model,))?;
        py.import("nablaengine.metal.ffi")?
            .call_method1("metal_defaults", (false,))?;
        let mut feet = Vec::new();
        for i in 0..model.getattr("npair")?.extract::<usize>()? {
            let name: String = model
                .call_method1("pair", (i,))?
                .getattr("name")?
                .extract()?;
            if name.contains("_foot") && name.ends_with("_floor") {
                feet.push(i);
            }
        }
        let data = py
            .import("nablaengine.metal.ffi_source")?
            .call_method1("metal_source", (model, feet, "torso_link"))?;
        let src: String = data.get_item(0)?.extract()?;
        fs::write(dst.join("g1.cu"), src)?;
        data.get_item(1)?
            .call_method1("tofile", (dst.join("constants.bin").as_os_str(),))?;
        data.get_item(2)?.extract::<Vec<String>>()
    })?;
    let metal = engine.join("src/nablaengine/metal");
    let mut switches = vec!["DK_ADJ_CLAMP_KV=0", "DK_ADJ_NORMAL=3"];
    switches.extend(defines.iter().filter_map(|s| s.strip_prefix("-D")));
    let out = Command::new(python)
        .arg(metal.join("to_metal.py"))
        .arg(dst.join("g1.cu"))
        .arg(dst.join("constants.bin"))
        .arg(dst.join("g1.metal"))
        .env("DK_DEFINES", switches.join(" "))
        .env("DK_METAL_SPLIT_ORDER", "0")
        .status()?;
    if !out.success() {
        return Err("Metal translation failed".into());
    }
    fs::copy(metal.join("prelude.metal"), dst.join("prelude.metal"))?;
    for (name, expected) in [
        (
            "g1.metal",
            include_bytes!(concat!(env!("OUT_DIR"), "/g1.metal")).as_slice(),
        ),
        (
            "prelude.metal",
            include_bytes!("../kernels/prelude.metal").as_slice(),
        ),
    ] {
        if fs::read(dst.join(name))? != expected {
            return Err(format!("regenerated {name} differs from the bundled shader").into());
        }
    }
    println!("Both G1 Metal sources match the bundled kernels.");
    Ok(())
}
