//! Generation of the map and of its vertices on a worker thread: the window keeps
//! answering meanwhile.

use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::thread;

use math::map::{Map, MapSettings};

use crate::mesh::MapMesh;
use crate::relief::relief_mesh;
use crate::view::View;

/// What the worker is doing, shown to the user.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Work {
    #[default]
    Idle,
    /// Building the vertices of the map for another view or display.
    Drawing,
    /// Generating another map, then building its vertices.
    Generating,
}

/// What is asked to the worker: the vertices of a map in a view and a display.
pub struct Job {
    /// The map to draw, or the one the generated map takes the `Boundary` of.
    pub map: Arc<Map>,
    /// Settings of the map to generate first; `None` to draw `map` as it is.
    pub settings: Option<MapSettings>,
    pub view: View,
    /// Whether the map is drawn in relief (3D) or from above (2D).
    pub in_relief: bool,
}

/// What the worker gives back: the map of a `Job`, generated or not, and its vertices.
pub struct Built {
    pub map: Arc<Map>,
    pub mesh: MapMesh,
    pub view: View,
    pub in_relief: bool,
}

/// Runs one `Job` at a time on its own thread.
#[derive(Default)]
pub struct Worker {
    /// Where the running job leaves its result, and what it is doing.
    running: Option<(Receiver<Built>, Work)>,
}

impl Worker {
    /// Tells what the worker is doing, as a `Work`: it stays busy until `poll` has
    /// given the result back.
    pub fn work(&self) -> Work {
        self.running.as_ref().map_or(Work::Idle, |(_, work)| *work)
    }

    /// Starts a `Job`, unless another one is running: returns `false` then, and the job
    /// is dropped rather than queued. `wake` is called from the worker thread once the
    /// result is ready for `poll`.
    pub fn start(&mut self, job: Job, wake: impl FnOnce() + Send + 'static) -> bool {
        if self.running.is_some() {
            return false;
        }
        let work = match job.settings {
            Some(_) => Work::Generating,
            None => Work::Drawing,
        };
        let (sender, receiver) = channel();
        thread::spawn(move || {
            // Nobody waits for the result once the window is closed.
            let _ = sender.send(build(job));
            wake();
        });
        self.running = Some((receiver, work));
        true
    }

    /// Takes the result of the job, as a `Built`, once it is ready: `None` until then,
    /// and when nothing runs.
    ///
    /// # Panics
    /// When the job panicked, as it would have without a worker.
    pub fn poll(&mut self) -> Option<Built> {
        let (receiver, _) = self.running.as_ref()?;
        match receiver.try_recv() {
            Ok(built) => {
                self.running = None;
                Some(built)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => panic!("the worker failed"),
        }
    }
}

/// Does a `Job` on the current thread.
fn build(job: Job) -> Built {
    let Job {
        map,
        settings,
        view,
        in_relief,
    } = job;
    let map = match settings {
        Some(settings) => Arc::new(map.regenerate(settings)),
        None => map,
    };
    Built {
        mesh: map_mesh(&map, view, in_relief),
        map,
        view,
        in_relief,
    }
}

/// Builds what is drawn for a `Map` in a `View`, as a `MapMesh`: in relief (3D) when
/// `in_relief: bool`, from above (2D) otherwise.
pub fn map_mesh(map: &Map, view: View, in_relief: bool) -> MapMesh {
    if in_relief {
        relief_mesh(map, view)
    } else {
        MapMesh::flat(map, view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::glm::Vec2;
    use math::map::new_map;
    use math::Boundary;
    use std::time::Duration;

    fn map() -> Arc<Map> {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        Arc::new(new_map(boundary, MapSettings::default()))
    }

    /// Starts a job and waits for the worker to wake the caller: `None` when the worker
    /// was busy.
    fn run(worker: &mut Worker, job: Job) -> Option<Built> {
        let (sender, woken) = channel();
        if !worker.start(job, move || sender.send(()).unwrap()) {
            return None;
        }
        woken.recv_timeout(Duration::from_secs(120)).unwrap();
        Some(worker.poll().expect("woken before the result"))
    }

    #[test]
    fn the_worker_generates_the_map_and_its_vertices() {
        let mut worker = Worker::default();
        assert_eq!(worker.work(), Work::Idle);
        assert!(worker.poll().is_none());
        let old = map();
        let settings = MapSettings {
            seed: 77,
            ..MapSettings::default()
        };
        let job = Job {
            map: old.clone(),
            settings: Some(settings),
            view: View::Elevation,
            in_relief: true,
        };
        let (sender, woken) = channel();
        assert!(worker.start(job, move || sender.send(()).unwrap()));
        assert_eq!(worker.work(), Work::Generating);
        woken.recv_timeout(Duration::from_secs(120)).unwrap();
        let built = worker.poll().expect("woken before the result");
        assert_eq!(worker.work(), Work::Idle);
        assert_eq!(built.map.settings(), &settings);
        let corners = |map: &Map| {
            let boundary = map.get_boundary();
            [boundary.top_left(), boundary.bottom_right()]
        };
        assert_eq!(corners(&built.map), corners(&old));
        assert_ne!(built.map.graph(), old.graph());
        assert_eq!((built.view, built.in_relief), (View::Elevation, true));
        let expected = relief_mesh(&built.map, View::Elevation);
        assert!(!built.mesh.ground.indices.is_empty());
        assert_eq!(built.mesh.ground.indices, expected.ground.indices);
        let heights = |mesh: &MapMesh| -> Vec<f32> {
            let vertices = mesh.ground.vertices.iter();
            vertices.map(|vertex| vertex.position[2]).collect()
        };
        assert_eq!(heights(&built.mesh), heights(&expected));
    }

    #[test]
    fn a_job_is_refused_while_another_one_runs() {
        let mut worker = Worker::default();
        let (sender, woken) = channel();
        let job = |settings| Job {
            map: map(),
            settings,
            view: View::Biomes,
            in_relief: false,
        };
        let wake = move || sender.send(()).unwrap();
        assert!(worker.start(job(None), wake));
        assert_eq!(worker.work(), Work::Drawing);
        // Neither queued nor run: the worker would wake this one too.
        assert!(!worker.start(job(None), || panic!("a second job ran")));
        assert!(!worker.start(job(Some(MapSettings::default())), || panic!(
            "a second job ran"
        )));
        woken.recv_timeout(Duration::from_secs(120)).unwrap();
        // Busy until the result is taken, even once it is ready.
        assert_eq!(worker.work(), Work::Drawing);
        assert!(!worker.start(job(None), || panic!("a second job ran")));
        assert!(worker.poll().is_some());
        assert!(worker.poll().is_none());
        assert_eq!(worker.work(), Work::Idle);
    }

    #[test]
    fn drawing_keeps_the_map() {
        let mut worker = Worker::default();
        let map = map();
        let job = Job {
            map: map.clone(),
            settings: None,
            view: View::Plates,
            in_relief: false,
        };
        let built = run(&mut worker, job).unwrap();
        assert!(Arc::ptr_eq(&built.map, &map));
        assert_eq!((built.view, built.in_relief), (View::Plates, false));
        let expected = MapMesh::flat(&map, View::Plates);
        assert!(!built.mesh.layers.is_empty());
        assert_eq!(built.mesh.layers.len(), expected.layers.len());
    }
}
