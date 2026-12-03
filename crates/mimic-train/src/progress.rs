use anyhow::Result;
use serde::Serialize;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Serialize)]
struct Status {
    iteration: u64,
    stage: &'static str,
    submitted: usize,
    total: usize,
}

pub struct Progress {
    state: Arc<Mutex<Status>>,
    stop: mpsc::Sender<()>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Progress {
    pub fn start(output: &Path) -> Result<Self> {
        let mut log = BufWriter::new(File::create_new(output.join("progress.jsonl"))?);
        let start = Instant::now();
        let initial = Status {
            iteration: 0,
            stage: "initializing",
            submitted: 0,
            total: 1,
        };
        let mut write = move |status: Status| -> std::io::Result<()> {
            let event = serde_json::json!({"elapsed_s":start.elapsed().as_secs_f64(),"iteration":status.iteration,"stage":status.stage,"submitted":status.submitted,"total":status.total});
            writeln!(log, "{event}")?;
            log.flush()
        };
        write(initial)?;
        let state = Arc::new(Mutex::new(initial));
        let observed = Arc::clone(&state);
        let (stop, rx) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("mimic-progress".into())
            .spawn(move || {
                loop {
                    let done = !matches!(
                        rx.recv_timeout(Duration::from_secs(60)),
                        Err(mpsc::RecvTimeoutError::Timeout)
                    );
                    let current = *observed
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if let Err(e) = write(current) {
                        eprintln!("Could not write training progress: {e}");
                        break;
                    }
                    if done {
                        break;
                    }
                }
            })?;
        Ok(Self {
            state,
            stop,
            worker: Some(worker),
        })
    }
    pub fn set(&self, iteration: u64, stage: &'static str, submitted: usize, total: usize) {
        *self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Status {
            iteration,
            stage,
            submitted,
            total,
        };
    }
}
impl Drop for Progress {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shutdown_flushes_the_last_host_counter() -> Result<()> {
        let path = std::env::temp_dir().join(format!("mimic-progress-{}", std::process::id()));
        std::fs::create_dir(&path)?;
        let progress = Progress::start(&path)?;
        progress.set(10, "actor", 4, 32);
        drop(progress);
        let log = std::fs::read_to_string(path.join("progress.jsonl"))?;
        let events: Vec<serde_json::Value> = log
            .lines()
            .map(serde_json::from_str)
            .collect::<serde_json::Result<_>>()?;
        assert_eq!(events[0]["stage"], "initializing");
        let last = events.last().expect("final heartbeat");
        assert_eq!(last["iteration"], 10);
        assert_eq!(last["submitted"], 4);
        std::fs::remove_dir_all(path)?;
        Ok(())
    }
}
