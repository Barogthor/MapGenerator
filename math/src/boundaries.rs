//! Boundaries of the plates: what happens where two of them meet.

use std::collections::BTreeMap;

use nalgebra_glm::{vec3, Vec3};

use crate::graph::{MapGraph, PlateEdge};
use crate::map::MapShape;
use crate::plates::Plate;
use BoundaryKind::*;

/// What a cell undergoes along the boundary of its plate, from its crust, that of the
/// other side, and the way both plates move. From the weakest to the strongest: a cell
/// facing several of them keeps the last one.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum BoundaryKind {
    /// The plates slide along each other, or go from opening to closing.
    Transform,
    /// Oceanic crust moving away from the other plate.
    Ridge,
    /// Continental crust moving away from the other plate.
    Rift,
    /// Oceanic crust under which a denser one sinks: a row of islands.
    Arc,
    /// Continental crust under which an oceanic one sinks: a mountain range.
    Cordillera,
    /// Oceanic crust sinking under the other plate.
    Trench,
    /// Two continental crusts crashing into each other.
    Collision,
}

impl BoundaryKind {
    /// Every `BoundaryKind`, in the order of the interface.
    pub const ALL: [Self; 7] = [Collision, Cordillera, Arc, Trench, Rift, Ridge, Transform];
}

/// Interaction of a cell with the plate next to its own.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct PlateBoundary {
    pub kind: BoundaryKind,
    /// Speed at which the plates get closer, move apart or slide, a `f32` in the unit
    /// of `Plate::velocity`.
    pub intensity: f32,
}

/// Sets the boundary of every cell of the map next to another plate.
pub(crate) fn assign_boundaries(graph: &mut MapGraph) {
    let boundaries = boundaries_between(graph, &graph.plates);
    for (region, boundary) in graph.regions.iter_mut().zip(boundaries) {
        region.boundary = boundary;
    }
}

/// Boundary of every region of the graph if its plates moved like `plates: &[Plate]`,
/// `None` away from the other plates. A cell facing several interactions keeps the
/// strongest: an arc or a range then always faces a trench, and a collision another one.
pub(crate) fn boundaries_between(graph: &MapGraph, plates: &[Plate]) -> Vec<Option<PlateBoundary>> {
    let mut boundaries = vec![None; graph.regions.len()];
    let mut fronts: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for edge in graph.plate_edges() {
        let plates = edge.regions.map(|id| graph.regions[id].plate);
        let front = fronts.entry(plates).or_default();
        front.push(Contact::new(graph, &edge));
    }
    for (ids, front) in fronts {
        let plates = ids.map(|id| plates[id]);
        for contact in &front {
            let continental = contact.regions.map(|id| graph.regions[id].continental);
            let normal = smooth_normal(&front, contact.middle);
            let normal = level_normal(graph.shape(), normal, contact.middle);
            let sides = interaction(&plates, continental, contact.middle, normal);
            for (id, side) in contact.regions.into_iter().zip(sides) {
                if boundaries[id] < Some(side) {
                    boundaries[id] = Some(side);
                }
            }
        }
    }
    close_lone_openings(graph, &mut boundaries);
    boundaries
}

/// Turns into a `BoundaryKind::Transform` every ridge or rift whose other side only
/// gets closer to something: one cell where a boundary goes from opening to closing,
/// or where three plates meet.
fn close_lone_openings(graph: &MapGraph, boundaries: &mut [Option<PlateBoundary>]) {
    let opening = |id: usize| {
        let boundary: Option<PlateBoundary> = boundaries[id];
        boundary.is_some_and(|b| matches!(b.kind, Ridge | Rift))
    };
    let mut lone: Vec<_> = (0..boundaries.len()).map(opening).collect();
    for edge in graph.plate_edges() {
        if edge.regions.into_iter().all(opening) {
            edge.regions.into_iter().for_each(|id| lone[id] = false);
        }
    }
    for (boundary, _) in boundaries.iter_mut().zip(lone).filter(|(_, lone)| *lone) {
        if let Some(boundary) = boundary {
            boundary.kind = Transform;
        }
    }
}

/// An edge between two plates, seen from the first one.
struct Contact {
    regions: [usize; 2],
    middle: Vec3,
    /// Normal of the edge, towards the second plate, as long as the edge.
    normal: Vec3,
}

impl Contact {
    fn new(graph: &MapGraph, edge: &PlateEdge) -> Self {
        let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
        let along = to - from;
        Self {
            regions: edge.regions,
            middle: (from + to) / 2.,
            normal: match graph.shape() {
                MapShape::Flat => vec3(along.y, -along.x, 0.),
                MapShape::Planet => along.cross(&(from + to).normalize()),
            },
        }
    }
}

/// Unit normal of the boundary between two plates around a `point: Vec3`: the edges
/// zigzag from cell to cell, so that their own normals mean nothing. Null in the
/// unlikely case where they cancel out.
fn smooth_normal(front: &[Contact], point: Vec3) -> Vec3 {
    /// Distance, in map units, at which an edge stops counting.
    const RADIUS: f32 = 4.;

    let weight = |contact: &Contact| (1. - (contact.middle - point).norm() / RADIUS).max(0.);
    let sum: Vec3 = front.iter().map(|c| c.normal * weight(c)).sum();
    sum.try_normalize(f32::EPSILON).unwrap_or_default()
}

/// The part of a unit `normal: Vec3` along the surface of a map at a `point: Vec3`, as a
/// `Vec3` of length 1: all of it on a flat map. The edges around a point of a planet lie on
/// a sphere, and their normals do not all touch it there.
fn level_normal(shape: MapShape, normal: Vec3, point: Vec3) -> Vec3 {
    match shape {
        MapShape::Flat => normal,
        MapShape::Planet => {
            let up = point.normalize();
            let level = normal - up * normal.dot(&up);
            level.try_normalize(f32::EPSILON).unwrap_or_default()
        }
    }
}

/// What two plates, of the given crusts, undergo at a `point: Vec3` they share.
/// `normal: Vec3` goes from the first one to the second one.
fn interaction(
    plates: &[Plate; 2],
    continental: [bool; 2],
    point: Vec3,
    normal: Vec3,
) -> [PlateBoundary; 2] {
    /// Speed of approach or separation, relative to that of the slide, under which
    /// the plates only slide.
    const MIN_CLOSING: f32 = 0.35;

    let [first, second] = plates;
    let velocity = first.velocity_at(point) - second.velocity_at(point);
    let closing = velocity.dot(&normal);
    let slide = match first.shape {
        MapShape::Flat => velocity.xy().perp(&normal.xy()).abs(),
        MapShape::Planet => velocity.cross(&normal).norm(),
    };
    let (kinds, intensity) = if closing.abs() <= MIN_CLOSING * slide {
        ([Transform; 2], slide)
    } else if closing > 0. {
        let first_sinks = first.density > second.density;
        (colliding(continental, first_sinks), closing)
    } else {
        (
            continental.map(|land| if land { Rift } else { Ridge }),
            -closing,
        )
    };
    kinds.map(|kind| PlateBoundary { kind, intensity })
}

/// What two crusts getting closer undergo. A continent never sinks; between two
/// oceans, `first_sinks: bool` tells which one does.
fn colliding(continental: [bool; 2], first_sinks: bool) -> [BoundaryKind; 2] {
    match continental {
        [true, true] => [Collision, Collision],
        [true, false] => [Cordillera, Trench],
        [false, true] => [Trench, Cordillera],
        [false, false] if first_sinks => [Trench, Arc],
        [false, false] => [Arc, Trench],
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::graph::Region;
    use crate::map::{MapSettings, TESTED_SIZES};
    use crate::plates::past_plates;
    use crate::plates::tests::{check_all, generate, planet, small};
    use crate::sphere::PLANET_RADIUS;

    /// Splits the cells of a real map between two plates, by the line through the
    /// origin that `across: Vec3`, a unit vector, crosses from plate 0 to plate 1.
    /// `continental` tells the crust of a cell from its plate and its site.
    pub(crate) fn two_plates(
        map: &MapGraph,
        across: Vec3,
        continental: impl Fn(usize, Vec3) -> bool,
        plates: [Plate; 2],
    ) -> MapGraph {
        split(map, |site| site.dot(&across) > 0., continental, plates)
    }

    /// Same as `two_plates`, plate 1 being wherever `in_second` is `true`.
    fn split(
        map: &MapGraph,
        in_second: impl Fn(Vec3) -> bool,
        continental: impl Fn(usize, Vec3) -> bool,
        plates: [Plate; 2],
    ) -> MapGraph {
        let mut graph = map.clone();
        for region in &mut graph.regions {
            region.plate = usize::from(in_second(region.site));
            region.continental = continental(region.plate, region.site);
            region.boundary = None;
        }
        graph.plates = plates.to_vec();
        assign_boundaries(&mut graph);
        graph
    }

    /// Cells of the map sharing an edge with `region` and lying on another plate.
    fn across<'a>(graph: &'a MapGraph, region: &'a Region) -> impl Iterator<Item = &'a Region> {
        let neighbors = region.neighbors.iter().map(|&j| &graph.regions[j]);
        neighbors.filter(|r| r.in_map && r.plate != region.plate)
    }

    /// Cells with a boundary, which must be those of the map next to another plate.
    fn boundary_cells(graph: &MapGraph) -> Vec<(&Region, PlateBoundary)> {
        let mut cells = vec![];
        for region in &graph.regions {
            let on_boundary = region.in_map && across(graph, region).next().is_some();
            assert_eq!(region.boundary.is_some(), on_boundary, "{region:?}");
            cells.extend(region.boundary.map(|boundary| (region, boundary)));
        }
        cells
    }

    #[test]
    fn boundary_kinds_follow_the_table() {
        const OCEAN: bool = false;
        const LAND: bool = true;
        // Crusts of plates 0 and 1, then what each one undergoes when they get closer
        // and when they move apart. Between two oceans, plate 0 is the denser.
        let table = [
            ([OCEAN, OCEAN], [Trench, Arc], [Ridge, Ridge]),
            ([OCEAN, LAND], [Trench, Cordillera], [Ridge, Rift]),
            ([LAND, OCEAN], [Cordillera, Trench], [Rift, Ridge]),
            ([LAND, LAND], [Collision, Collision], [Rift, Rift]),
        ];
        // Velocity of plate 0 seen from plate 1: towards it, then along the boundary.
        let closer = [(1., 0.), (1., 1.), (0.7, -1.)];
        let sliding = [(0., 1.), (0., -1.), (0.1, 1.), (-0.1, 1.)];
        let drift = vec3(-0.7, 0.4, 0.);

        let map = generate(small(1));
        for across in [(1., 0.), (0., 1.), (0.6, 0.8), (-0.8, 0.6)] {
            let across = vec3(across.0, across.1, 0.);
            let along = vec3(-across.y, across.x, 0.);
            let check = |crusts: [bool; 2], (ahead, aside), densities: [f32; 2], expected| {
                let velocity = ahead * across + aside * along;
                let plate = |velocity, density| Plate {
                    velocity,
                    density,
                    ..Plate::default()
                };
                let plates = [
                    plate(drift + velocity, densities[0]),
                    plate(drift, densities[1]),
                ];
                let graph = two_plates(&map, across, |plate, _| crusts[plate], plates);
                let cells = boundary_cells(&graph);
                assert!(cells.len() > 100, "{} cells", cells.len());
                let expected: [BoundaryKind; 2] = expected;
                for (region, PlateBoundary { kind, intensity }) in cells {
                    let case = format!(
                        "plate {} of {crusts:?}, moving by {ahead}, {aside}, at {:?}",
                        region.plate, region.site
                    );
                    assert_eq!(kind, expected[region.plate], "{case}");
                    let speed: f32 = if kind == Transform { aside } else { ahead };
                    let gap = (intensity - speed.abs()).abs();
                    // By the frame, the boundary goes on one way only: its direction
                    // is less certain.
                    let tolerance = if region.site.amax() < 30. { 0.15 } else { 0.25 };
                    assert!(gap < tolerance, "{case}: intensity {intensity}");
                }
            };
            for (crusts, together, apart) in table {
                for (ahead, aside) in closer {
                    check(crusts, (ahead, aside), [0.9, 0.2], together);
                    check(crusts, (-ahead, aside), [0.9, 0.2], apart);
                }
                for velocity in sliding {
                    check(crusts, velocity, [0.9, 0.2], [Transform; 2]);
                }
            }
            // The density only matters between two oceans.
            check([OCEAN, OCEAN], (1., 0.), [0.2, 0.9], [Arc, Trench]);
            check([LAND, OCEAN], (1., 0.), [0.2, 0.9], [Cordillera, Trench]);
            check([OCEAN, LAND], (1., 0.), [0.2, 0.9], [Trench, Cordillera]);
        }
    }

    #[test]
    fn a_boundary_changes_with_the_crust_along_it() {
        // Plate 0 holds a continent on its upper half only, plate 1 is an ocean.
        let map = generate(small(1));
        let still = Plate::default();
        for (velocity, upper, lower) in [
            (1., [Cordillera, Trench], [Arc, Trench]),
            (-1., [Rift, Ridge], [Ridge, Ridge]),
        ] {
            let moving = Plate {
                velocity: vec3(velocity, 0., 0.),
                ..still
            };
            let denser = Plate {
                density: 0.5,
                ..still
            };
            let continental = |plate, site: Vec3| plate == 0 && site.y > 0.;
            let graph = two_plates(&map, vec3(1., 0., 0.), continental, [moving, denser]);
            for (region, boundary) in boundary_cells(&graph) {
                // The cells of the ocean by the coast face both crusts.
                if region.plate == 0 || region.site.y.abs() > 2. {
                    let expected = if region.site.y > 0. { upper } else { lower };
                    let site = region.site;
                    assert_eq!(boundary.kind, expected[region.plate], "at {site:?}");
                }
            }
        }
    }

    #[test]
    fn a_boundary_changes_where_it_bends() {
        // Plate 1 is the upper right quarter of the map, plate 0 moves to the right:
        // it crashes into the left side of plate 1 and slides along its lower side.
        let map = generate(small(1));
        let moving = Plate {
            velocity: vec3(1., 0., 0.),
            ..Plate::default()
        };
        let quarter = |site: Vec3| site.x > 0. && site.y > 0.;
        let graph = split(&map, quarter, |_, _| true, [moving, Plate::default()]);
        let mut seen = [0; 2];
        for (region, boundary) in boundary_cells(&graph) {
            // The direction is smoothed around the bend.
            if region.site.amax() > 5. {
                let left_side = region.site.y > region.site.x;
                let expected = if left_side { Collision } else { Transform };
                assert_eq!(boundary.kind, expected, "at {:?}", region.site);
                seen[usize::from(left_side)] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n > 40), "{seen:?}");
    }

    #[test]
    fn normals_are_smoothed_over_the_same_distance_at_every_size() {
        for size in TESTED_SIZES {
            let settings = MapSettings { size, ..small(1) };
            let still = [Plate::default(); 2];
            // Plate 1 is the upper right quarter of the map.
            let quarter = |site: Vec3| site.x > 0. && site.y > 0.;
            let graph = split(&generate(settings), quarter, |_, _| true, still);
            let contacts = graph.plate_edges().map(|edge| Contact::new(&graph, &edge));
            let front: Vec<_> = contacts.collect();
            // On its left side, 2 units from the bend: the lower side tilts the normal.
            let normal = smooth_normal(&front, vec3(0., 2., 0.));
            assert!((0.12..0.4).contains(&normal.y), "size {size}: {normal:?}");
            let normal = smooth_normal(&front, vec3(0., 8., 0.));
            assert!(normal.y.abs() < 0.12, "size {size}: {normal:?} far from it");
        }
    }

    #[test]
    fn a_turning_plate_gets_closer_on_one_side_only() {
        const SPIN: f32 = 0.03;
        let center = vec3(-16., 5., 0.);
        let turning = Plate {
            center,
            rotation: SPIN,
            ..Plate::default()
        };
        let map = generate(small(1));
        let plates = [turning, Plate::default()];
        let graph = two_plates(&map, vec3(1., 0., 0.), |_, _| true, plates);
        let mut seen = [0; 3];
        for (region, PlateBoundary { kind, intensity }) in boundary_cells(&graph) {
            // Counterclockwise: the plate moves right below its center, left above it,
            // and up in front of it, 16 units away.
            let below = center.y - region.site.y;
            let (index, expected, speed) = match below {
                8.0.. => (0, Collision, below),
                ..=-8.0 => (1, Rift, -below),
                -3.5..=3.5 => (2, Transform, 16.),
                _ => continue,
            };
            let case = format!("{below} below the center");
            assert_eq!(kind, expected, "{case}");
            let gap = (intensity - SPIN * speed).abs();
            assert!(gap < 0.1, "{case}: intensity {intensity}");
            seen[index] += 1;
        }
        assert!(seen.iter().all(|&n| n > 10), "{seen:?}");
    }

    #[test]
    fn boundaries_are_consistent() {
        let cases: Vec<_> = (1..=20).map(small).collect();
        let checks = check_all(&cases, |settings, graph| {
            let seed = settings.seed;
            // Neighbors of the same plate: pairs, and those of the same kind.
            let (mut pairs, mut same) = (0, 0);
            let mut kinds = vec![];
            for (region, PlateBoundary { kind, intensity }) in boundary_cells(graph) {
                let case = format!("seed {seed}: {kind:?} at {:?}", region.site);
                assert!(intensity.is_finite() && intensity >= 0., "{case}");
                if kind != Transform {
                    let continental = matches!(kind, Collision | Cordillera | Rift);
                    assert_eq!(region.continental, continental, "{case}");
                }
                let other_side: Vec<_> = across(graph, region).collect();
                let faces = |kinds: &[BoundaryKind]| {
                    let mut facing = other_side.iter().filter_map(|r| r.boundary);
                    facing.any(|boundary| kinds.contains(&boundary.kind))
                };
                match kind {
                    Arc | Cordillera => assert!(faces(&[Trench]), "{case}: no trench"),
                    Collision => assert!(faces(&[Collision]), "{case}: alone"),
                    Trench => assert!(faces(&[Arc, Cordillera, Collision, Trench]), "{case}"),
                    Ridge | Rift => assert!(faces(&[Ridge, Rift]), "{case}: alone"),
                    Transform => {}
                }
                for &j in &region.neighbors {
                    let neighbor = &graph.regions[j];
                    if neighbor.plate == region.plate {
                        if let Some(boundary) = neighbor.boundary {
                            pairs += 1;
                            same += usize::from(boundary.kind == kind);
                        }
                    }
                }
                kinds.push(kind);
            }
            (pairs, same, kinds)
        });
        let (pairs, same) = checks.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let share = same as f32 / pairs as f32;
        // A single kind everywhere would be consistent too.
        for kind in BoundaryKind::ALL {
            let cells = checks.iter().flat_map(|check| &check.2);
            let count = cells.filter(|&&k| k == kind).count();
            assert!(count > 100, "{count} cells of {kind:?}");
        }
        assert!(pairs > 10_000, "{pairs} pairs");
        assert!(share >= 0.85, "{share} of the neighbors agree");
    }

    #[test]
    fn plates_turn_around_the_planet() {
        let cases: Vec<_> = (1..=20).map(planet).collect();
        // Sides of the edges between two plates whose kind tells how both plates move
        // there, out of all of them: getting closer, moving apart, sliding.
        let sides = check_all(&cases, |settings, graph| {
            let seed = settings.seed;
            assert_eq!(graph.plates.len(), 12, "seed {seed}");
            // The movements of today and those of the past: rotations around the planet.
            let past = past_plates(&graph.plates, seed, 4);
            for plates in past.iter().chain([&graph.plates]) {
                for plate in plates {
                    let case = format!("seed {seed}: {plate:?}");
                    let center = plate.center;
                    assert!((center.norm() - PLANET_RADIUS).abs() < 1e-3, "{case}");
                    let speed = plate.velocity_at(center).norm();
                    assert!((0.1..=1.0001).contains(&speed), "{case}: speed {speed}");
                    let gap = (plate.velocity_at(center) - plate.velocity).norm();
                    assert!(gap < 1e-4, "{case}: {gap} off its velocity");
                    let places: Vec<_> = graph.regions.iter().map(|r| r.site).collect();
                    let mut fastest = 0f32;
                    for (i, &place) in places.iter().enumerate() {
                        let velocity = plate.velocity_at(place);
                        let rising = velocity.dot(&place.normalize());
                        assert!(
                            rising.abs() < 1e-4,
                            "{case}: leaves the planet by {rising} at {place:?}"
                        );
                        fastest = fastest.max(velocity.norm());
                        // A plate is rigid: no two of its points get closer.
                        let other = places[(31 * i + 7) % places.len()];
                        let closing = (plate.velocity_at(other) - velocity).dot(&(other - place));
                        assert!(closing.abs() < 2e-3, "{case}: bends by {closing}");
                    }
                    // Turning on itself never outruns its drift by far.
                    assert!(fastest < 1.5, "{case}: {fastest}");
                }
            }

            let mut sides = [[0usize; 2]; 3];
            for edge in graph.plate_edges() {
                let [first, second] = edge.regions.map(|id| &graph.regions[id]);
                let [from, to] = edge.corners.map(|id| graph.corners[id].pos);
                let middle = (from + to) / 2.;
                let up = middle.normalize();
                let across = second.site - first.site;
                let across = (across - up * across.dot(&up)).normalize();
                let [a, b] = [first, second].map(|r| graph.plates[r.plate].velocity_at(middle));
                let closing = (a - b).dot(&across);
                let slide = ((a - b) - across * closing).norm();
                for region in [first, second] {
                    let kind = region.boundary.expect("a cell by another plate").kind;
                    let (class, follows) = match kind {
                        Collision | Cordillera | Arc | Trench => (0, closing > 0.),
                        Ridge | Rift => (1, closing < 0.),
                        Transform => (2, closing.abs() < slide),
                    };
                    sides[class][0] += usize::from(follows);
                    sides[class][1] += 1;
                }
            }
            sides
        });
        // The zigzag of the cells and the other plates around blur a few of them.
        let names = ["getting closer", "moving apart", "sliding"];
        for (class, (name, least)) in names.into_iter().zip([0.75, 0.75, 0.6]).enumerate() {
            let [follow, all] = [0, 1].map(|i| sides.iter().map(|s| s[class][i]).sum::<usize>());
            let share = follow as f32 / all as f32;
            println!("{name}: {follow} sides of {all}, {share:.3}");
            assert!(all > 2000, "{all} sides {name}");
            assert!(share >= least, "{name}: {share} of {all} sides");
        }
    }

    #[test]
    fn the_normals_of_a_planet_touch_it() {
        let graph = generate(planet(1));
        let contacts = graph.plate_edges().map(|edge| Contact::new(&graph, &edge));
        let contacts: Vec<_> = contacts.collect();
        let mut leaning = 0;
        for contact in &contacts {
            let up = contact.middle.normalize();
            // Whatever the plates: the edges around turn with the sphere.
            let smooth = smooth_normal(&contacts, contact.middle);
            leaning += usize::from(smooth.dot(&up).abs() > 1e-3);
            let level = level_normal(MapShape::Planet, smooth, contact.middle);
            assert!(level.dot(&up).abs() < 1e-5, "{level:?} leaves the planet");
            let null = level == Vec3::zeros();
            assert!(null || (level.norm() - 1.).abs() < 1e-5, "{level:?}");
            assert_eq!(level_normal(MapShape::Flat, smooth, contact.middle), smooth);
        }
        assert!(leaning > 100, "{leaning} normals to bring back");
    }

    #[test]
    fn every_kind_of_boundary_appears_on_planets() {
        let cases: Vec<_> = (1..=20).map(planet).collect();
        let checks = check_all(&cases, |settings, graph| {
            let seed = settings.seed;
            // Neighbors of the same plate: pairs, and those of the same kind.
            let (mut pairs, mut same) = (0, 0);
            let mut kinds = vec![];
            for (region, PlateBoundary { kind, intensity }) in boundary_cells(graph) {
                let case = format!("seed {seed}: {kind:?} at {:?}", region.site);
                assert!(intensity.is_finite() && intensity >= 0., "{case}");
                if kind != Transform {
                    let continental = matches!(kind, Collision | Cordillera | Rift);
                    assert_eq!(region.continental, continental, "{case}");
                }
                let other_side: Vec<_> = across(graph, region).collect();
                let faces = |kinds: &[BoundaryKind]| {
                    let mut facing = other_side.iter().filter_map(|r| r.boundary);
                    facing.any(|boundary| kinds.contains(&boundary.kind))
                };
                match kind {
                    Arc | Cordillera => assert!(faces(&[Trench]), "{case}: no trench"),
                    Collision => assert!(faces(&[Collision]), "{case}: alone"),
                    Trench => assert!(faces(&[Arc, Cordillera, Collision, Trench]), "{case}"),
                    Ridge | Rift => assert!(faces(&[Ridge, Rift]), "{case}: alone"),
                    Transform => {}
                }
                for &j in &region.neighbors {
                    let neighbor = &graph.regions[j];
                    if neighbor.plate == region.plate {
                        if let Some(boundary) = neighbor.boundary {
                            pairs += 1;
                            same += usize::from(boundary.kind == kind);
                        }
                    }
                }
                kinds.push(kind);
            }
            (pairs, same, kinds)
        });
        for kind in BoundaryKind::ALL {
            let cells = checks.iter().flat_map(|check| &check.2);
            let count = cells.filter(|&&k| k == kind).count();
            println!("{kind:?}: {count} cells");
            assert!(count > 100, "{count} cells of {kind:?}");
        }
        let (pairs, same) = checks.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let share = same as f32 / pairs as f32;
        assert!(pairs > 10_000, "{pairs} pairs");
        assert!(share >= 0.85, "{share} of the neighbors agree");
    }

    #[test]
    fn boundaries_look_alike_at_every_size() {
        let cases: Vec<_> = (1..=5)
            .flat_map(|seed| {
                TESTED_SIZES.map(|size| MapSettings {
                    size,
                    ..small(seed)
                })
            })
            .collect();
        // Plate, site and boundary of every cell with one.
        let maps = check_all(&cases, |_, graph| {
            let cells = boundary_cells(graph).into_iter();
            let cells = cells.map(|(region, boundary)| (region.plate, region.site, boundary));
            cells.collect::<Vec<_>>()
        });
        for (seed, maps) in (1..).zip(maps.chunks(TESTED_SIZES.len())) {
            let (small, larger) = maps.split_first().unwrap();
            for (larger, size) in larger.iter().zip(&TESTED_SIZES[1..]) {
                let (mut near, mut same, mut gap) = (0., 0., 0.);
                for (plate, site, boundary) in small {
                    let distance = |other: &Vec3| (other - site).norm();
                    let cells = larger.iter().filter(|cell| cell.0 == *plate);
                    let nearest = cells.min_by(|a, b| distance(&a.1).total_cmp(&distance(&b.1)));
                    let Some((_, _, other)) = nearest.filter(|cell| distance(&cell.1) < 1.5) else {
                        continue;
                    };
                    near += 1.;
                    if other.kind == boundary.kind {
                        same += 1.;
                        gap += (other.intensity - boundary.intensity).abs();
                    }
                }
                let case = format!("seed {seed}, size {size}");
                assert!(near > 0.95 * small.len() as f32, "{case}: {near} cells");
                assert!(same / near > 0.8, "{case}: {} alike", same / near);
                assert!(gap / same < 0.1, "{case}: {} apart", gap / same);
            }
        }
    }

    #[test]
    fn two_plates_never_have_the_same_density() {
        for seed in 1..=5 {
            let plates = generate(small(seed)).plates;
            for (i, a) in plates.iter().enumerate() {
                assert!((0.0..1.0).contains(&a.density), "seed {seed}: {a:?}");
                assert!(plates[..i].iter().all(|b| a.density != b.density));
            }
        }
    }
}
