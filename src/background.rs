//! Generation of the map and of its vertices on a worker thread: the window keeps
//! answering meanwhile.

use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::thread;

use math::map::{Map, MapSettings, MapShape};

use crate::globe::globe_ground;
use crate::mesh::{MapColors, MapMesh};
use crate::view::Look;
use crate::{State, VertexColor};

/// What the worker is doing, shown to the user.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Work {
    /// Nothing.
    #[default]
    Idle,
    /// Building the vertices of the map for another view, season or display.
    Drawing,
    /// Generating another map, then building its vertices.
    Generating,
}

/// What is asked to the worker: the vertices of a map with a given look.
pub struct Job {
    /// The map to draw, or the one the generated map takes the `Boundary` of.
    pub map: Arc<Map>,
    /// Settings of the map to generate first; `None` to draw `map` as it is.
    pub settings: Option<MapSettings>,
    /// The one to draw it with.
    pub look: Look,
    /// What the worker builds of them: it leaves out what stays the same on the map on display.
    pub part: Part,
}

/// What a `Job` changes in the vertices of the map on display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Everything: another map, or another display of a flat one.
    Whole,
    /// The colors of another view, and what lies on the ground.
    Colors,
    /// The colors of the ground alone: another season of a planet in the same view.
    Ground,
}

impl Job {
    /// Returns the `Job` the interface asks for, if any: another map when
    /// `State::regenerate`, taken here, from `State::settings`, or the `shown: &Arc<Map>` with
    /// the look of the `State` when it differs from the `drawn: Look` one. A planet is a globe
    /// in every display.
    pub fn next(state: &mut State, shown: &Arc<Map>, drawn: Look) -> Option<Self> {
        let settings = state.regenerate.then_some(state.settings);
        // The interface only leaves a view the next map does not offer once it is shown.
        let look = state.look(settings.as_ref().unwrap_or(shown.settings()).shape);
        let planet = shown.settings().shape == MapShape::Planet;
        let same_display = planet || look.in_relief == drawn.in_relief;
        if settings.is_none()
            && (look.view, look.season) == (drawn.view, drawn.season)
            && same_display
        {
            return None;
        }
        state.regenerate = false;
        let part = match settings.is_none() && same_display {
            false => Part::Whole,
            true if planet && look.view == drawn.view => Part::Ground,
            true => Part::Colors,
        };
        Some(Self {
            map: shown.clone(),
            part,
            settings,
            look,
        })
    }
}

/// Vertices built by the worker.
pub enum Drawing {
    /// Everything drawn for the map.
    Whole(MapMesh),
    /// What changes in the vertices already drawn, see `Part::Colors`.
    Colors(MapColors),
    /// The vertices of the ground alone, see `Part::Ground`.
    Ground(Vec<VertexColor>),
}

/// What the worker gives back: the map of a `Job`, generated or not, and its vertices.
pub struct Built {
    /// The map of the `Job`, or the one generated from its settings.
    pub map: Arc<Map>,
    pub drawing: Drawing,
    /// What the vertices were built for: the one of the `Job`.
    pub look: Look,
}

impl Built {
    /// Tells whether the result is still to be shown, as a `bool`: another map always
    /// is, but the `shown: &Arc<Map>` drawn again is not once the `State` asks for
    /// another look than the one it was built for.
    pub fn is_wanted(&self, state: &State, shown: &Arc<Map>) -> bool {
        !Arc::ptr_eq(&self.map, shown) || self.look == state.look(shown.settings().shape)
    }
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
        look,
        part,
    } = job;
    let map = match settings {
        Some(settings) => Arc::new(map.regenerate(settings)),
        None => map,
    };
    let drawing = match part {
        Part::Whole => Drawing::Whole(MapMesh::new(&map, look)),
        Part::Colors => Drawing::Colors(MapColors::new(&map, look)),
        Part::Ground => Drawing::Ground(globe_ground(&map, look)),
    };
    Built { map, drawing, look }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::View;
    use math::climate::Season;
    use math::glm::Vec2;
    use math::map::new_map;
    use math::Boundary;
    use std::time::Duration;

    fn map() -> Arc<Map> {
        let boundary = Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
        Arc::new(new_map(boundary, MapSettings::default()))
    }

    /// Asks for a view and a display, as the interface does.
    fn state(view: View, in_relief: bool) -> State {
        State {
            view,
            in_relief,
            ..State::default()
        }
    }

    /// Runs a job until the worker wakes the caller.
    fn run(worker: &mut Worker, job: Job) -> Built {
        let (sender, woken) = channel();
        assert!(worker.start(job, move || sender.send(()).unwrap()));
        woken.recv_timeout(Duration::from_secs(120)).unwrap();
        worker.poll().expect("woken before the result")
    }

    fn whole(built: &Built) -> &MapMesh {
        match &built.drawing {
            Drawing::Whole(mesh) => mesh,
            Drawing::Colors(_) | Drawing::Ground(_) => panic!("only a part was built"),
        }
    }

    fn heights(mesh: &MapMesh) -> Vec<f32> {
        let vertices = mesh.ground.vertices.iter();
        vertices.map(|vertex| vertex.position[2]).collect()
    }

    #[test]
    fn the_worker_generates_the_map_and_its_vertices() {
        for in_relief in [true, false] {
            let mut worker = Worker::default();
            assert_eq!(worker.work(), Work::Idle);
            assert!(worker.poll().is_none());
            let old = map();
            let mut asked = state(View::Elevation, in_relief);
            asked.regenerate = true;
            asked.settings = MapSettings {
                seed: 77,
                ..MapSettings::default()
            };
            let job = Job::next(&mut asked, &old, Look::new(View::Elevation, in_relief)).unwrap();
            assert_eq!(
                job.part,
                Part::Whole,
                "another map keeps nothing of the vertices"
            );
            let (sender, woken) = channel();
            assert!(worker.start(job, move || sender.send(()).unwrap()));
            assert_eq!(worker.work(), Work::Generating);
            woken.recv_timeout(Duration::from_secs(120)).unwrap();
            let built = worker.poll().expect("woken before the result");
            assert_eq!(worker.work(), Work::Idle);

            assert_eq!(built.map.settings(), &asked.settings);
            let corners = |map: &Map| {
                let boundary = map.get_boundary();
                [boundary.top_left(), boundary.bottom_right()]
            };
            assert_eq!(corners(&built.map), corners(&old));
            assert_ne!(built.map.graph(), old.graph());
            assert_eq!(built.look, Look::new(View::Elevation, in_relief));
            let expected = MapMesh::new(&built.map, Look::new(View::Elevation, in_relief));
            let mesh = whole(&built);
            assert!(!mesh.ground.indices.is_empty());
            assert_eq!(mesh.ground.indices, expected.ground.indices);
            assert_eq!(mesh.outlines.indices, expected.outlines.indices);
            assert_eq!(heights(mesh), heights(&expected));
            assert_eq!(heights(mesh).iter().any(|&z| z > 0.), in_relief);
            // A new map is shown even when the user has changed the view meanwhile.
            assert!(built.is_wanted(&state(View::Plates, !in_relief), &old));
        }
    }

    #[test]
    fn a_job_is_refused_while_another_one_runs() {
        let mut worker = Worker::default();
        let (sender, woken) = channel();
        let job = |settings| Job {
            map: map(),
            settings,
            look: Look::default(),
            part: Part::Whole,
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
    fn another_display_draws_the_same_map_again() {
        let mut worker = Worker::default();
        let map = map();
        let mut asked = state(View::Plates, true);
        let job = Job::next(&mut asked, &map, Look::new(View::Plates, false)).unwrap();
        assert!(job.settings.is_none() && job.part == Part::Whole);
        let built = run(&mut worker, job);
        assert!(Arc::ptr_eq(&built.map, &map));
        assert_eq!(built.look, Look::new(View::Plates, true));
        let expected = MapMesh::new(&map, Look::new(View::Plates, true));
        let mesh = whole(&built);
        assert!(!mesh.layers.is_empty());
        assert_eq!(mesh.layers.len(), expected.layers.len());
        assert_eq!(mesh.ground.indices, expected.ground.indices);
        assert_eq!(mesh.outlines.indices, expected.outlines.indices);
        assert_eq!(heights(mesh), heights(&expected));
        assert!(heights(mesh).iter().any(|&z| z > 0.5), "not in relief");
    }

    #[test]
    fn another_view_only_builds_what_changes() {
        let mut worker = Worker::default();
        let map = map();
        for in_relief in [false, true] {
            let mut asked = state(View::Plates, in_relief);
            let job = Job::next(&mut asked, &map, Look::new(View::Biomes, in_relief)).unwrap();
            assert!(job.settings.is_none() && job.part == Part::Colors);
            let built = run(&mut worker, job);
            assert!(Arc::ptr_eq(&built.map, &map));
            let Drawing::Colors(colors) = &built.drawing else {
                panic!("the whole map was built again");
            };
            let expected = MapMesh::new(&map, Look::new(View::Plates, in_relief));
            assert_eq!(colors.ground.len(), expected.ground.vertices.len());
            assert_eq!(colors.layers.len(), expected.layers.len());
            let color = |vertices: &[crate::VertexColor]| -> Vec<_> {
                vertices.iter().map(|v| v.color).collect()
            };
            assert_eq!(color(&colors.ground), color(&expected.ground.vertices));
        }
    }

    #[test]
    fn another_view_of_the_globe_only_sends_its_colours() {
        use math::map::ReliefSource;
        use math::sphere::PLANET_RADIUS;

        let raw = |vertices: &[crate::VertexColor]| -> Vec<_> {
            vertices.iter().map(|v| (v.position, v.color)).collect()
        };
        let mut worker = Worker::default();
        let flat = map();
        // The planet is asked for as in the app, whose relief comes from the plates.
        let mut asked = State::default();
        asked.settings.size = 64;
        asked.settings.shape = MapShape::Planet;
        asked.regenerate = true;
        assert_eq!(asked.settings.relief, ReliefSource::Tectonic);
        let job = Job::next(&mut asked, &flat, Look::new(View::Biomes, false)).unwrap();
        // The plates cover a planet: the worker is given the relief of the interface.
        let settings = job.settings.expect("no generation");
        assert_eq!(settings.shape, MapShape::Planet);
        assert_eq!(settings.relief, ReliefSource::Tectonic);
        assert_eq!(settings, asked.settings);
        assert_eq!(
            asked.settings.relief,
            ReliefSource::Tectonic,
            "setting lost"
        );
        assert!(job.part == Part::Whole);

        // The globe is built by the worker, away from the window.
        let (sender, woken) = channel();
        assert!(worker.start(job, move || sender.send(()).unwrap()));
        assert_eq!(worker.work(), Work::Generating);
        woken.recv_timeout(Duration::from_secs(120)).unwrap();
        let built = worker.poll().expect("woken before the result");
        let planet = built.map.clone();
        assert_eq!(planet.settings().shape, MapShape::Planet);
        assert!(built.is_wanted(&asked, &flat));
        let globe = whole(&built);
        assert_eq!(raw(&globe.ground.vertices).len(), {
            let cells = planet.graph().regions.iter();
            cells
                .map(|region| 1 + 4 * region.corners.len())
                .sum::<usize>()
        });
        for vertex in &globe.ground.vertices {
            let radius = math::glm::Vec3::from(vertex.position).norm();
            assert!(radius > PLANET_RADIUS - 1e-3, "not a globe: {radius}");
        }

        // Another view of it: the colors alone, in the order of the vertices on display.
        let mut colored = 0;
        for (drawn, view) in [
            (View::Biomes, View::Elevation),
            (View::Elevation, View::Plates),
            (View::Plates, View::Biomes),
        ] {
            let mut asked = state(view, false);
            asked.settings = *planet.settings();
            let job = Job::next(&mut asked, &planet, Look::new(drawn, false)).unwrap();
            assert!(
                job.settings.is_none() && job.part == Part::Colors,
                "{view:?}"
            );
            let built = run(&mut worker, job);
            assert!(Arc::ptr_eq(&built.map, &planet));
            let Drawing::Colors(colors) = &built.drawing else {
                panic!("the whole globe was built again");
            };
            let expected = MapMesh::new(&planet, Look::new(view, false));
            assert_eq!(raw(&colors.ground), raw(&expected.ground.vertices));
            assert_eq!(raw(&colors.layers), raw(&expected.layers));
            // There is no flat planet: the display asked for changes nothing.
            let other = MapColors::new(&planet, Look::new(view, true));
            assert_eq!(raw(&other.ground), raw(&colors.ground), "{view:?}");
            assert_eq!(raw(&other.layers), raw(&colors.layers), "{view:?}");
            // The vertices which stay on the graphics card are those of the globe.
            assert_eq!(expected.ground.indices, globe.ground.indices, "{view:?}");
            let places = |mesh: &MapMesh| -> Vec<_> {
                let vertices = mesh.ground.vertices.iter();
                vertices.map(|vertex| vertex.position).collect()
            };
            assert_eq!(places(&expected), places(globe), "{view:?}");
            assert_eq!(expected.outlines.indices, globe.outlines.indices);
            assert_eq!(raw(&expected.sites), raw(&globe.sites));
            let changed = colors.ground.iter().zip(&globe.ground.vertices);
            colored += changed.filter(|(new, old)| new.color != old.color).count();
        }
        assert!(colored > 1000, "the views have the same colors");

        // The display chosen while the planet was generated changes nothing of a globe.
        let mut asked = state(View::Biomes, true);
        asked.settings = *planet.settings();
        let job = Job::next(&mut asked, &planet, Look::new(View::Biomes, false));
        assert!(job.is_none(), "the globe is built again for a display");
        asked.view = View::Elevation;
        let job = Job::next(&mut asked, &planet, Look::new(View::Biomes, false)).unwrap();
        assert!(job.settings.is_none() && job.part == Part::Colors);
        let built = run(&mut worker, job);
        assert!(matches!(built.drawing, Drawing::Colors(_)));
        assert!(built.is_wanted(&asked, &planet));
    }

    #[test]
    fn the_planet_offers_its_climate_by_its_colors_alone() {
        let mut worker = Worker::default();
        let flat = map();
        let settings = MapSettings {
            shape: MapShape::Planet,
            ..MapSettings::default()
        };
        let planet = Arc::new(flat.regenerate(settings));

        // From another view to the temperature: nothing else than colors.
        let mut asked = state(View::Temperature, false);
        asked.settings = settings;
        asked.shown = MapShape::Planet;
        let job = Job::next(&mut asked, &planet, Look::new(View::Biomes, false)).unwrap();
        assert_eq!(job.look.view, View::Temperature);
        assert!(job.settings.is_none() && job.part == Part::Colors);
        let built = run(&mut worker, job);
        assert!(Arc::ptr_eq(&built.map, &planet) && built.is_wanted(&asked, &planet));
        let Drawing::Colors(colors) = &built.drawing else {
            panic!("the whole globe was built again");
        };
        // The middle of each cell, land or water, has the hue of its temperature: the light
        // only changes how bright it is, except on the slopes where it saturates a channel.
        let hue = |[r, g, b]: [f32; 3]| math::glm::vec3(r, g, b).normalize();
        let (mut middle, mut cells, mut land) = (0, vec![], 0);
        for region in &planet.graph().regions {
            let shown = colors.ground[middle].color;
            middle += 1 + 4 * region.corners.len();
            let expected = crate::view::temperature_color(region.temperature);
            assert!(expected != [0.; 3] && shown != [0.; 3], "no color");
            if region.is_land() && shown.contains(&1.) {
                continue;
            }
            let gap = (hue(shown) - hue(expected)).norm();
            assert!(gap < 1e-3, "{shown:?}, not {expected:?}");
            land += usize::from(region.is_land());
            cells.push(region.temperature);
        }
        assert_eq!(middle, colors.ground.len());
        assert!(land > 500, "{land} lands");
        cells.sort_by(f32::total_cmp);
        assert!(cells.len() > 500 && cells[cells.len() - 1] - cells[0] > 0.1);

        // A flat map asked for from this view is drawn with its biomes at once, and nothing
        // follows, even before the interface has gone back to them.
        asked.settings.shape = MapShape::Flat;
        asked.regenerate = true;
        let drawn = Look::new(View::Temperature, false);
        let job = Job::next(&mut asked, &planet, drawn).unwrap();
        assert_eq!(job.look.view, View::Biomes);
        let built = run(&mut worker, job);
        assert_eq!(built.look.view, View::Biomes);
        assert!(built.is_wanted(&asked, &planet));
        assert_eq!(asked.view, View::Temperature, "the planet is still shown");
        assert!(Job::next(&mut asked, &built.map, built.look).is_none());
        // Even when another view was on display meanwhile: its biomes are wanted, not drawn
        // over and over.
        let flat = built.map.clone();
        let job = Job::next(&mut asked, &flat, Look::new(View::Elevation, false)).unwrap();
        assert!(job.look.view == View::Biomes && job.part == Part::Colors);
        let built = run(&mut worker, job);
        assert!(built.is_wanted(&asked, &flat), "the biomes are drawn again");
        // While a planet asked for from this view keeps it.
        asked.settings.shape = MapShape::Planet;
        asked.regenerate = true;
        let job = Job::next(&mut asked, &planet, drawn).unwrap();
        assert_eq!(job.look.view, View::Temperature);
    }

    #[test]
    fn another_season_only_changes_the_colors() {
        const SOLSTICES: [Season; 2] = [Season::NorthernSummer, Season::NorthernWinter];
        let raw = |vertices: &[crate::VertexColor]| -> Vec<_> {
            vertices.iter().map(|v| (v.position, v.color)).collect()
        };
        let mut worker = Worker::default();
        let flat = map();
        let settings = MapSettings {
            shape: MapShape::Planet,
            ..MapSettings::default()
        };
        let planet = Arc::new(flat.regenerate(settings));
        let seen = |view, season| State {
            season,
            settings,
            shown: MapShape::Planet,
            ..state(view, false)
        };
        let year = Look::new(View::Temperature, false);
        let whole_year = MapMesh::new(&planet, year);

        for season in SOLSTICES {
            // Nothing else than colors, neither a planet nor its vertices.
            let mut asked = seen(View::Temperature, season);
            let job = Job::next(&mut asked, &planet, year).expect("the season changes nothing");
            assert!(
                job.settings.is_none() && job.part == Part::Ground,
                "{season:?}"
            );
            let look = Look { season, ..year };
            assert_eq!(job.look, look);
            let built = run(&mut worker, job);
            assert!(Arc::ptr_eq(&built.map, &planet) && built.look == look);
            // Not even what lies on the ground: the rivers and the currents stay.
            let Drawing::Ground(ground) = &built.drawing else {
                panic!("more than the ground was built again");
            };
            let expected = MapMesh::new(&planet, look);
            assert_eq!(raw(ground), raw(&expected.ground.vertices));
            assert_eq!(expected.ground.indices, whole_year.ground.indices);
            let vertices = ground.iter().zip(&whole_year.ground.vertices);
            let mut changed = 0;
            for (new, old) in vertices {
                assert_eq!(new.position, old.position, "another geometry");
                changed += usize::from(new.color != old.color);
            }
            assert!(changed > ground.len() / 2, "{changed} colors");
            // The middle of each water has the color of its temperature at that time, as the
            // light changes nothing there.
            let mut middle = 0;
            for region in &planet.graph().regions {
                let shown = math::glm::Vec3::from(ground[middle].color);
                middle += 1 + 4 * region.corners.len();
                if region.water {
                    let temperature = region.temperature_at(season);
                    let color = crate::view::temperature_color(temperature);
                    let gap = (shown - math::glm::Vec3::from(color)).norm();
                    assert!(gap < 1e-3, "{season:?}: {shown:?}, not {color:?}");
                }
            }

            // Once it is shown, nothing is left to do; the user may also have left it.
            assert!(built.is_wanted(&asked, &planet));
            assert!(Job::next(&mut asked, &planet, look).is_none());
            for other in Season::ALL.into_iter().filter(|&other| other != season) {
                let mut asked = seen(View::Temperature, other);
                assert!(!built.is_wanted(&asked, &planet), "{season:?}, {other:?}");
                assert!(Job::next(&mut asked, &planet, look).is_some());
            }

            // The season waits in the views where it changes nothing.
            for view in [View::Elevation, View::Plates] {
                let mut asked = seen(view, season);
                let drawn = Look::new(view, false);
                assert!(Job::next(&mut asked, &planet, drawn).is_none(), "{view:?}");
                let job = Job::next(&mut asked, &planet, look).unwrap();
                assert!(job.look == drawn && job.part == Part::Colors, "{view:?}");
                let built = run(&mut worker, job);
                assert!(built.is_wanted(&seen(view, Season::Year), &planet));
                asked.view = View::Temperature;
                let back = Job::next(&mut asked, &planet, drawn).unwrap();
                assert_eq!(back.look, look, "the season is lost");
            }

            // The next planet comes at the season asked for, and a flat map has none.
            let mut asked = seen(View::Temperature, season);
            asked.settings.seed = 5;
            asked.regenerate = true;
            let job = Job::next(&mut asked, &planet, look).unwrap();
            let built = run(&mut worker, job);
            assert_eq!(built.look, look);
            let expected = MapMesh::new(&built.map, look);
            let ground = &whole(&built).ground.vertices;
            assert!(raw(ground) == raw(&expected.ground.vertices));
            let of_year = MapMesh::new(&built.map, year).ground.vertices;
            assert!(raw(ground) != raw(&of_year), "at another season");
            assert!(Job::next(&mut asked, &built.map, built.look).is_none());
            asked.settings.shape = MapShape::Flat;
            asked.regenerate = true;
            let job = Job::next(&mut asked, &planet, look).unwrap();
            assert_eq!(job.look, Look::default());
        }
    }

    #[test]
    fn another_season_only_changes_the_colors_of_the_biomes() {
        let settings = MapSettings {
            shape: MapShape::Planet,
            ..MapSettings::default()
        };
        let planet = Arc::new(map().regenerate(settings));
        let year = Look::new(View::Biomes, false);
        for season in [Season::NorthernSummer, Season::NorthernWinter] {
            let mut asked = State {
                season,
                settings,
                shown: MapShape::Planet,
                ..state(View::Biomes, false)
            };
            let job = Job::next(&mut asked, &planet, year).expect("the season changes nothing");
            assert!(
                job.settings.is_none() && job.part == Part::Ground,
                "{season:?}"
            );
            let look = Look { season, ..year };
            assert_eq!(job.look, look);
            let built = run(&mut Worker::default(), job);
            assert!(Arc::ptr_eq(&built.map, &planet), "another planet");
            assert!(matches!(built.drawing, Drawing::Ground(_)), "{season:?}");
            assert!(built.is_wanted(&asked, &planet));
            assert!(Job::next(&mut asked, &planet, look).is_none());
            asked.season = Season::Year;
            assert!(
                !built.is_wanted(&asked, &planet),
                "{season:?} is out of date"
            );
        }
    }

    #[test]
    fn the_planet_offers_its_sunlight_to_the_next_generation() {
        let mut asked = state(View::Temperature, false);
        asked.settings = MapSettings {
            shape: MapShape::Planet,
            sunlight: 0.5,
            ..MapSettings::default()
        };
        asked.regenerate = true;
        let job = Job::next(&mut asked, &map(), Look::new(View::Biomes, false)).unwrap();
        let built = run(&mut Worker::default(), job);
        assert_eq!(built.map.settings().sunlight, 0.5);
        // Its equator is frozen, unlike that of any planet in full sunlight.
        let mut regions = built.map.graph().regions.iter();
        assert!(regions.all(|r| r.temperature < math::climate::FREEZING));
    }

    #[test]
    fn no_wind_no_arrow() {
        let mut worker = Worker::default();
        let mut generated = |shown: &Arc<Map>, shape, wind| {
            let mut asked = state(View::Biomes, false);
            asked.settings = MapSettings {
                shape,
                wind,
                ..MapSettings::default()
            };
            asked.regenerate = true;
            let job = Job::next(&mut asked, shown, Look::new(View::Biomes, false)).unwrap();
            run(&mut worker, job)
        };
        let calm = generated(&map(), MapShape::Planet, 0.);
        assert!(whole(&calm).winds.is_empty(), "arrows without a wind");
        let windy = generated(&calm.map, MapShape::Planet, 0.01);
        let places = |built: &Built| -> Vec<_> {
            let winds = whole(built).winds.iter();
            winds.map(|vertex| vertex.position).collect()
        };
        assert!(!places(&windy).is_empty(), "no arrow of a faint wind");
        // The same ones, whatever the share of the wind.
        let strong = generated(&windy.map, MapShape::Planet, 1.);
        assert!(places(&strong) == places(&windy), "another length");
        let flat = generated(&strong.map, MapShape::Flat, 1.);
        assert!(whole(&flat).winds.is_empty(), "arrows on a flat map");
        for in_relief in [false, true] {
            let mesh = MapMesh::new(&flat.map, Look::new(View::Biomes, in_relief));
            assert!(mesh.winds.is_empty(), "arrows on a flat map");
        }

        // The settings of the next map wait for it: nothing changes on the planet shown.
        let mut asked = state(View::Biomes, false);
        asked.shown = MapShape::Planet;
        asked.show_winds = true;
        for (shown, wind) in [(&windy.map, 0.), (&calm.map, 1.)] {
            asked.settings = MapSettings {
                wind,
                ..*shown.settings()
            };
            assert!(Job::next(&mut asked, shown, Look::new(View::Biomes, false)).is_none());
            let mesh = MapMesh::new(shown, Look::new(View::Plates, false));
            assert_eq!(mesh.winds.is_empty(), wind == 1., "arrows of the settings");
        }
    }

    #[test]
    fn the_interface_asks_for_one_job_at_a_time() {
        let map = map();
        let drawn = Look::default();
        // Nothing to do while the map on display is the one asked for.
        let mut asked = state(View::Biomes, false);
        assert!(Job::next(&mut asked, &map, drawn).is_none());

        // A generation takes the request, with the settings and the display of the moment.
        let mut asked = state(View::Elevation, true);
        asked.regenerate = true;
        asked.settings.seed = 31;
        let job = Job::next(&mut asked, &map, drawn).unwrap();
        assert!(!asked.regenerate, "the same generation would run twice");
        assert_eq!(job.settings, Some(asked.settings));
        assert_eq!(job.look, Look::new(View::Elevation, true));
        assert!(Arc::ptr_eq(&job.map, &map));
        // Once it is shown, nothing is left to do.
        assert!(Job::next(&mut asked, &map, Look::new(View::Elevation, true)).is_none());

        // A generation in the view on display still builds everything.
        let mut asked = state(View::Biomes, false);
        asked.regenerate = true;
        assert!(Job::next(&mut asked, &map, drawn).unwrap().part == Part::Whole);
    }

    #[test]
    fn a_display_the_user_has_left_is_not_shown() {
        let map = map();
        let built = |view, in_relief| Built {
            map: map.clone(),
            drawing: Drawing::Colors(MapColors {
                ground: vec![],
                layers: vec![],
            }),
            look: Look::new(view, in_relief),
        };
        let asked = state(View::Biomes, false);
        assert!(built(View::Biomes, false).is_wanted(&asked, &map));
        // The user went to 3D or to the plates, then back, while the worker drew them.
        assert!(!built(View::Biomes, true).is_wanted(&asked, &map));
        assert!(!built(View::Plates, false).is_wanted(&asked, &map));
        // What is on display then stays the one asked for: no other job follows.
        assert!(Job::next(
            &mut state(View::Biomes, false),
            &map,
            Look::new(View::Biomes, false)
        )
        .is_none());
    }
}
