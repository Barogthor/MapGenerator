use background::Work;
use egui::{
    Color32, Context, Grid, Layout, Rect, ScrollArea, SidePanel, TopBottomPanel, Ui, Widget,
};
use glium::draw_parameters::PolygonOffset;
use glium::uniforms::{UniformValue, Uniforms};
use glium::DrawParameters;
use globe::DARK;
use math::biomes::Biome;
use math::boundaries::BoundaryKind;
use math::climate::{
    distance_of, sunlight_at, ECCENTRICITIES, FREEZING, SUNLIGHTS, TEMPERATURES, TEMPERATURE_SCALE,
    TILTS,
};
use math::color::PresetColors;
use math::erosion::EROSIONS;
use math::map::{DistanceFn, Map, MapSettings, MapShape, ReliefSource, ReshapingFn, MAP_SIZES};
use math::plates::{CONTINENT_SHARES, PLATE_COUNTS};
use math::tectonics::{EPOCHS, ITERATIONS};
use math::volcanoes::{HOTSPOT_COUNTS, VOLCANO_SHARES};
use math::wind::{LOCAL_WIND_COUNTS, WINDS, WIND_ANGLES};
use std::collections::HashMap;
use std::ops::RangeInclusive;
use view::{
    biome_label, boundary_color, boundary_label, season_label, temperature_color, volcano_color,
    volcano_label, Look, View,
};

pub mod background;
pub mod camera;
pub mod daylight;
pub mod edges;
pub mod globe;
pub mod mesh;
pub mod pipeline;
pub mod relief;
pub mod tick;
pub mod view;

pub fn draw_params() -> DrawParameters<'static> {
    use glium::{BackfaceCullingMode, Depth, DepthTest};
    DrawParameters {
        depth: Depth {
            test: DepthTest::IfLess,
            write: true,
            ..Depth::default()
        },
        point_size: Some(3.),
        backface_culling: BackfaceCullingMode::CullClockwise,
        ..DrawParameters::default()
    }
}

/// `DrawParameters` of the ground of the map in relief: pushed back by more than the
/// depth a pixel spans, it never hides what lies on it.
pub fn relief_ground_params() -> DrawParameters<'static> {
    DrawParameters {
        polygon_offset: PolygonOffset {
            factor: 2.,
            units: 4.,
            fill: true,
            ..PolygonOffset::default()
        },
        ..draw_params()
    }
}

/// `DrawParameters` of what lies on the ground of the map in relief: hidden by the
/// mountains before it, and otherwise covering what was drawn earlier.
pub fn relief_layer_params() -> DrawParameters<'static> {
    let mut params = draw_params();
    params.depth.write = false;
    params
}

#[derive(Copy, Clone, Debug)]
pub struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    tex_coords: [f32; 2],
}

impl Vertex {
    pub fn new(x: f32, y: f32, z: f32, normal: [f32; 3], tex_coords: [f32; 2]) -> Self {
        Self {
            position: [x, y, z],
            normal,
            tex_coords,
        }
    }
}

glium::implement_vertex!(Vertex, position, normal, tex_coords);

#[derive(Copy, Clone, Debug)]
pub struct VertexColor {
    position: [f32; 3],
    color: [f32; 3],
}

impl VertexColor {
    pub fn new(x: f32, y: f32, z: f32, color: [f32; 3]) -> Self {
        Self {
            position: [x, y, z],
            color,
        }
    }
}

glium::implement_vertex!(VertexColor, position, color);

/// A color from 0 to 255 instead of 0 to 1, lighter on the graphics card: its last channel is full.
fn bytes(color: [f32; 3]) -> [u8; 4] {
    let [r, g, b] = color.map(|channel| (255. * channel).round() as u8);
    [r, g, b, 255]
}

/// What a vertex of the ground of a planet follows over the year, beside its `VertexColor`: its
/// color at a date is worked out by the shader of `pipeline::SeasonPipeline`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VertexSeason {
    /// See `Region::seasonal_waves`.
    waves: [f32; 3],
    /// Light on the ground, which multiplies its color.
    light: f32,
    /// Colors of the ground while it is frozen, then thawed, without this light: from 0 to 255.
    /// The last channel of the first one is null on an `uncrossed` ground, the others are unused.
    frozen: [u8; 4],
    thawed: [u8; 4],
    /// What the rain makes of the thawed one at the summer solstice of the north, then at its
    /// winter one.
    summer: [u8; 4],
    winter: [u8; 4],
}

impl VertexSeason {
    /// Returns what a vertex follows, from the `Region::seasonal_waves` of its place, the
    /// `light: f32` on it, and its colors, from 0 to 1.
    pub fn new(
        waves: [f32; 3],
        light: f32,
        frozen: [f32; 3],
        thawed: [f32; 3],
        rains: [[f32; 3]; 2],
    ) -> Self {
        let [summer, winter] = rains;
        let [frozen, thawed, summer, winter] = [frozen, thawed, summer, winter].map(bytes);
        Self {
            waves,
            light,
            frozen,
            thawed,
            summer,
            winter,
        }
    }

    /// The same vertex, on a ground that the limit of the frost does not cross: its colors at a
    /// date, frozen or not, only fade from a vertex to another.
    pub fn uncrossed(mut self) -> Self {
        self.frozen[3] = 0;
        self
    }
}

glium::implement_vertex!(
    VertexSeason,
    waves normalize(false),
    light normalize(false),
    frozen normalize(true),
    thawed normalize(true),
    summer normalize(true),
    winter normalize(true)
);

/// What a vertex of a river of a planet follows over the year, beside its `VertexColor`: where it
/// is at a date, and its color, are worked out by the shader of `pipeline::RiverPipeline`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VertexRiver {
    /// Those of the ground under it, see `Region::seasonal_waves`.
    waves: [f32; 3],
    /// Color of its ice in the light of the ground, from 0 to 255: the last channel is unused.
    ice: [u8; 4],
    /// Point of the middle of the river it moves away from, then what multiplies its distance to
    /// it on the summer solstice of the north, and on its winter one.
    middle: [f32; 3],
    widths: [f32; 2],
}

impl VertexRiver {
    /// Returns what a vertex follows, from the `Region::seasonal_waves` of the ground under it,
    /// the color of its `ice: [f32; 3]`, from 0 to 1, the `middle: Vec3` of its river, and how its
    /// width changes at both solstices.
    pub fn new(waves: [f32; 3], ice: [f32; 3], middle: math::glm::Vec3, widths: [f32; 2]) -> Self {
        Self {
            waves,
            ice: bytes(ice),
            middle: middle.into(),
            widths,
        }
    }
}

glium::implement_vertex!(
    VertexRiver,
    waves normalize(false),
    ice normalize(true),
    middle normalize(false),
    widths normalize(false)
);

/// A vertex of the ground around a place of a planet with an arrow of the wind, which the
/// shader draws on it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VertexWind {
    position: [f32; 3],
    /// Number of the place, among `WindMesh::places`.
    place: u32,
}

impl VertexWind {
    /// Returns the `VertexWind` of a `position: Vec3` of the ground around a `place: usize`.
    pub fn new(position: math::glm::Vec3, place: usize) -> Self {
        Self {
            position: position.into(),
            place: place as u32,
        }
    }
}

glium::implement_vertex!(
    VertexWind,
    position normalize(false),
    place normalize(false)
);

#[derive(Default, Clone)]
pub struct UniformStorage<'a>(HashMap<String, UniformValue<'a>>);

impl<'a> UniformStorage<'a> {
    pub fn add(&mut self, name: &str, value: UniformValue<'a>) {
        self.0.insert(name.to_string(), value);
    }
}

impl Uniforms for UniformStorage<'_> {
    fn visit_values<'a, F: FnMut(&str, UniformValue<'a>)>(&'a self, mut f: F) {
        self.0.iter().for_each(|(name, uniform)| {
            f(name, *uniform);
        })
    }
}

/// Time a year takes when it is played, in seconds.
const YEAR_LENGTH: f32 = 20.;

pub struct State {
    pub open_debug: bool,
    pub background_color: [f32; 4],
    pub frame_time: u128,
    pub quit: bool,
    pub show_sites: bool,
    /// Whether the edges of the cells and the frame of the map are drawn.
    pub show_outlines: bool,
    /// Whether the arrows of the wind are drawn over a planet: kept while a flat map, which
    /// has none, is shown.
    pub show_winds: bool,
    /// Whether the night falls on a planet, in the view of the biomes: the legends of the others tell
    /// their colors.
    pub show_night: bool,
    /// What the colors of the map stand for.
    pub view: View,
    /// Whether the map is shown in relief (3D) or from above (2D).
    pub in_relief: bool,
    /// Date of the year a planet is seen at, see `math::climate::sun_of`: kept while a map or a
    /// view without any season is shown.
    pub date: f32,
    /// Whether the year goes by, wherever the seasons change something.
    pub playing: bool,
    /// Asks for another map: set by the interface, taken once its generation starts.
    pub regenerate: bool,
    /// What is being prepared away from the window, shown next to the button.
    pub work: Work,
    /// Settings of the next generation.
    pub settings: MapSettings,
    /// Shape of the map on display: a planet is always shown as a globe.
    pub shown: MapShape,
    /// Whether the map on display has currents: a planet with an ocean.
    pub currents: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            open_debug: false,
            background_color: PresetColors::Other(40, 40, 40, 255).into(),
            frame_time: 0,
            quit: false,
            show_sites: false,
            show_outlines: true,
            show_winds: false,
            show_night: true,
            view: View::default(),
            in_relief: false,
            date: 0.,
            playing: false,
            regenerate: false,
            work: Work::Idle,
            settings: MapSettings {
                size: 128,
                relief: ReliefSource::Tectonic,
                erosion: 1.,
                volcano_share: 0.5,
                hotspot_count: 3,
                wind: 0.7,
                // Not the default of `MapSettings`, which has none: the planets pinned by the
                // tests of `math` have no local wind.
                local_wind_count: 6,
                ..MapSettings::default()
            },
            shown: MapShape::Flat,
            currents: false,
        }
    }
}

impl State {
    /// Takes note of the `Map` put on display: its shape, and whether it has currents.
    pub fn show(&mut self, map: &Map) {
        self.shown = map.settings().shape;
        self.currents = !map.graph().currents.is_empty();
    }

    /// Returns the `Look` asked for a map of a given `MapShape`: a view it does not offer is
    /// the default one.
    pub fn look(&self, shape: MapShape) -> Look {
        Look::new(self.view.on(shape), self.in_relief)
    }

    /// Tells whether the night may fall on the map on display in a `View`, as a `bool`: only on a
    /// planet, in that of the biomes.
    fn offers_night(&self, view: View) -> bool {
        self.shown == MapShape::Planet && view == View::Biomes
    }

    /// Tells whether the night falls on the map on display, as a `bool`. The `drawn: View` is the one it
    /// is drawn in, which the one asked for replaces a little later.
    pub fn night_falls(&self, drawn: View) -> bool {
        self.show_night && self.offers_night(drawn)
    }

    /// Lets the year go by for `seconds: f32` when it is played, and starts another one at its
    /// end. Returns whether it goes on, as a `bool`: neither on a flat map nor in a view without
    /// any season, where the date waits.
    pub fn play(&mut self, seconds: f32) -> bool {
        let playing = self.playing && self.view.follows_seasons(self.shown);
        if playing {
            self.date = (self.date + seconds / YEAR_LENGTH).fract();
        }
        playing
    }
}

/// Inputs the interface keeps for itself: the map must not react to them too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterfaceFocus {
    /// `true` while a widget reads the keys, or a list or a picker is open: Escape
    /// closes it, the arrows and the letters go to it.
    pub keyboard: bool,
    /// `true` while the pointer is over a panel or a list: the wheel scrolls it.
    pub pointer: bool,
}

impl InterfaceFocus {
    /// Reads what the interface of an `egui::Context` keeps, as an `InterfaceFocus`.
    /// To call when an event arrives: the interface only handles it at the next frame.
    pub fn of(egui: &Context) -> Self {
        Self {
            keyboard: egui.wants_keyboard_input() || egui.memory(|memory| memory.any_popup_open()),
            pointer: egui.is_pointer_over_area(),
        }
    }
}

fn label<'a>(title: &'a str) -> impl Widget + 'a {
    let label = format!("{title}:");
    move |ui: &mut Ui| ui.label(label)
}

/// Reads a share typed as a percentage, with or without its sign: "40 %" is 0.4.
fn parse_percentage(text: &str) -> Option<f64> {
    let number = text.trim().trim_end_matches('%').trim_end();
    number.parse::<f64>().ok().map(|percent| percent / 100.)
}

/// Slider of a share shown as a percentage, by steps of 1 %.
fn percentage_slider(share: &mut f32, range: RangeInclusive<f32>) -> egui::Slider<'_> {
    egui::Slider::new(share, range)
        .step_by(0.01)
        .custom_formatter(|share, _| format!("{:.0} %", 100. * share))
        .custom_parser(parse_percentage)
}

/// Distance of a planet to its star, that of the Earth being 1, then the eccentricity of its
/// orbit: side by side, as the panel has no room left for another row.
fn show_orbit_widgets(ui: &mut Ui, settings: &mut MapSettings) {
    const DECIMALS: usize = 2;
    /// The smallest step shown, for the arrow keys not to be rounded back.
    const STEP: f32 = 0.01;
    // The settings only hold the light: the closest planet gets the most of it.
    let distances = distance_of(*SUNLIGHTS.end())..=distance_of(*SUNLIGHTS.start());
    let sunlight = &mut settings.sunlight;
    let distance = egui::DragValue::from_get_set(|distance| {
        // Left without a change, a field gives back its value as it is shown: rounded.
        let shown = egui::emath::round_to_decimals(f64::from(distance_of(*sunlight)), DECIMALS);
        if let Some(distance) = distance.filter(|&distance| distance != shown) {
            *sunlight = sunlight_at(distance as f32);
        }
        f64::from(distance_of(*sunlight))
    });
    let distance = distance
        .range(distances)
        .prefix("Distance ")
        .speed(STEP)
        .fixed_decimals(DECIMALS);
    let eccentricity = egui::DragValue::new(&mut settings.eccentricity)
        .range(ECCENTRICITIES)
        .prefix("Eccentricity ")
        .speed(STEP)
        .fixed_decimals(DECIMALS);
    ui.horizontal(|ui| {
        ui.add(distance)
            .on_hover_text("From its star, that of the Earth being 1: the farther, the colder");
        ui.add(eccentricity).on_hover_text(
            "0 for a circle. The planet is the closest to its star in the winter of the north: \
             the seasons of the south get stronger, those of the north milder",
        );
    });
}

/// Settings only used by `ReliefSource::Tectonic`.
fn show_growth_widgets(ui: &mut Ui, state: &mut State) {
    ui.add(label("Iterations"));
    ui.add(egui::Slider::new(
        &mut state.settings.iterations,
        ITERATIONS,
    ));
    ui.end_row();
    ui.add(label("Epochs"));
    ui.add(egui::Slider::new(&mut state.settings.epochs, EPOCHS));
    ui.end_row();
    ui.add(label("Erosion"));
    ui.add(percentage_slider(&mut state.settings.erosion, EROSIONS));
    ui.end_row();
    ui.add(label("Volcanoes"));
    ui.add(percentage_slider(
        &mut state.settings.volcano_share,
        VOLCANO_SHARES,
    ));
    ui.end_row();
    ui.add(label("Hotspots"));
    ui.add(egui::Slider::new(
        &mut state.settings.hotspot_count,
        HOTSPOT_COUNTS,
    ));
    ui.end_row();
}

/// Settings only used by `ReliefSource::Noise`.
fn show_noise_widgets(ui: &mut Ui, state: &mut State) {
    ui.add(label("Distance"));
    egui::ComboBox::from_id_salt("distancefn").show_ui(ui, |ui| {
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Euclidean,
            "Euclidean",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Euclidean2,
            "Euclidean2",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Hyperboloid,
            "Hyperboloid",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Squircle,
            "Squircle",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::SquareBump,
            "SquareBump",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::TrigProduct,
            "TrigProduct",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Diagonal,
            "Diagonal",
        );
        ui.selectable_value(
            &mut state.settings.distance_fn,
            DistanceFn::Manhattan,
            "Manhattan",
        );
    });
    ui.end_row();
    ui.add(label("Reshaping"));
    egui::ComboBox::from_id_salt("reshapingfn").show_ui(ui, |ui| {
        ui.selectable_value(&mut state.settings.reshape_fn, ReshapingFn::Input, "Input");
        ui.selectable_value(&mut state.settings.reshape_fn, ReshapingFn::Flat, "Flat");
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Clamped,
            "Clamped",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Linear,
            "Linear",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::LinearSteep,
            "LinearSteep",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth,
            "Smooth",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth2,
            "Smooth2",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth3,
            "Smooth3",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::ClampedLess,
            "ClampedLess",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::SmoothLow,
            "SmoothLow",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Smooth3Low,
            "Smooth3Low",
        );
        ui.selectable_value(
            &mut state.settings.reshape_fn,
            ReshapingFn::Archipelago,
            "Archipelago",
        );
    });
    ui.end_row();
}

fn show_widgets(ui: &mut Ui, state: &mut State) {
    ui.add(label("Background"));
    ui.color_edit_button_rgba_unmultiplied(&mut state.background_color);
    ui.end_row();
    // On a single row: the legends have no room left for another one.
    ui.add(label("Show"));
    ui.horizontal(|ui| {
        ui.checkbox(&mut state.show_sites, "Sites");
        ui.checkbox(&mut state.show_outlines, "Outlines");
        if state.shown == MapShape::Planet {
            ui.checkbox(&mut state.show_winds, "Winds");
        }
        if state.offers_night(state.view) {
            ui.checkbox(&mut state.show_night, "Night");
        }
    });
    ui.end_row();
    ui.add(label("View"));
    ui.horizontal(|ui| {
        for view in View::offered(state.shown) {
            ui.selectable_value(&mut state.view, view, format!("{view:?}"));
        }
    });
    ui.end_row();
    // A planet has no other display than its globe.
    if state.shown == MapShape::Flat {
        ui.add(label("Display"));
        ui.horizontal(|ui| {
            ui.selectable_value(&mut state.in_relief, false, "2D");
            ui.selectable_value(&mut state.in_relief, true, "3D");
        });
        ui.end_row();
    }
    // Never along with the display: the legends have no room left for one more row.
    if state.view.follows_seasons(state.shown) {
        ui.add(label("Season"));
        ui.horizontal(|ui| {
            let (icon, action) = match state.playing {
                true => ("⏸", "Stop the year"),
                false => ("▶", "Play the year"),
            };
            if ui.small_button(icon).on_hover_text(action).clicked() {
                state.playing = !state.playing;
            }
            ui.add(egui::Slider::new(&mut state.date, 0.0..=1.0).show_value(false));
            ui.label(season_label(state.date));
        });
        ui.end_row();
    }
    ui.add(label("Shape"));
    ui.horizontal(|ui| {
        for shape in [MapShape::Flat, MapShape::Planet] {
            ui.selectable_value(&mut state.settings.shape, shape, format!("{shape:?}"));
        }
    });
    ui.end_row();
    // What the next map has no use for is hidden, and keeps its value.
    let flat = state.settings.shape == MapShape::Flat;
    ui.add(label("Size"));
    egui::ComboBox::from_id_salt("size")
        .selected_text(state.settings.size.to_string())
        .show_ui(ui, |ui| {
            for size in MAP_SIZES {
                ui.selectable_value(&mut state.settings.size, size, size.to_string());
            }
        });
    ui.end_row();
    ui.add(label("Relief"));
    ui.horizontal(|ui| {
        for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
            ui.selectable_value(&mut state.settings.relief, relief, format!("{relief:?}"));
        }
    });
    ui.end_row();
    match state.settings.relief {
        ReliefSource::Tectonic => show_growth_widgets(ui, state),
        // Neither distance nor reshaping shapes the noise of a planet.
        ReliefSource::Noise if flat => show_noise_widgets(ui, state),
        ReliefSource::Noise => {}
    }
    ui.add(label("Sea level"));
    ui.add(egui::Slider::new(&mut state.settings.sea_level, 0.0..=1.0).step_by(0.01));
    ui.end_row();
    ui.add(label("Rivers"));
    ui.add(egui::Slider::new(&mut state.settings.river_count, 0..=50));
    ui.end_row();
    ui.add(label("Plates"));
    ui.add(egui::Slider::new(
        &mut state.settings.plate_count,
        PLATE_COUNTS,
    ));
    ui.end_row();
    ui.add(label("Continents"));
    ui.add(percentage_slider(
        &mut state.settings.continent_share,
        CONTINENT_SHARES,
    ));
    ui.end_row();
    ui.add(label("Wind"));
    ui.add(percentage_slider(&mut state.settings.wind, WINDS));
    ui.end_row();
    // The latitudes and the local winds decide the direction of the wind on a planet, and a
    // flat map has neither.
    if flat {
        ui.add(label("Wind to"));
        ui.add(
            egui::Slider::new(&mut state.settings.wind_angle, WIND_ANGLES)
                .step_by(1.)
                .suffix("°"),
        );
        ui.end_row();
    } else {
        ui.add(label("Local winds"));
        ui.add(egui::Slider::new(
            &mut state.settings.local_wind_count,
            LOCAL_WIND_COUNTS,
        ));
        ui.end_row();
        ui.add(label("Orbit"));
        show_orbit_widgets(ui, &mut state.settings);
        ui.end_row();
        ui.add(label("Temperature"));
        ui.add(percentage_slider(
            &mut state.settings.temperature,
            TEMPERATURES,
        ));
        ui.end_row();
        ui.add(label("Tilt"));
        ui.add(
            egui::Slider::new(&mut state.settings.tilt, TILTS)
                .integer()
                .suffix("°"),
        );
        ui.end_row();
    }
}

/// A color of the map, in the interface.
fn swatch_color(color: [f32; 3]) -> Color32 {
    let [r, g, b] = color.map(|channel| (255. * channel).round() as u8);
    Color32::from_rgb(r, g, b)
}

/// Tells what the colors along the boundaries of the plates stand for.
fn show_boundary_legend(ui: &mut Ui) {
    ui.separator();
    ui.label("Boundaries");
    for kind in BoundaryKind::ALL {
        show_legend_row(ui, boundary_color(kind), boundary_label(kind));
    }
}

/// Tells what the colors of the cells stand for in the view of the biomes, those of the shape on
/// display only: the panel has no room for one more row.
fn show_biome_legend(ui: &mut Ui, shown: MapShape) {
    ui.separator();
    ui.label("Biomes");
    // Down the first column, then down the second one: a single one leaves the window.
    let biomes: Vec<_> = Biome::offered(shown).collect();
    let rows = biomes.len().div_ceil(2);
    Grid::new("biomes").num_columns(2).show(ui, |ui| {
        for row in 0..rows {
            for biome in biomes.iter().skip(row).step_by(rows) {
                show_legend_row(ui, biome.color().into(), biome_label(*biome));
            }
            ui.end_row();
        }
    });
}

/// Tells what the colors of the cells stand for in the view of the temperature: a bar from
/// the coldest to the hottest of `TEMPERATURE_SCALE`, with a mark on the freezing point.
fn show_temperature_legend(ui: &mut Ui, currents: bool) {
    const BAR: egui::Vec2 = egui::vec2(200., 12.);
    const STEPS: usize = 50;
    const MARK: f32 = 6.;

    ui.separator();
    ui.horizontal(|ui| {
        ui.label("Cold");
        let (bar, _) = ui.allocate_exact_size(BAR, egui::Sense::hover());
        let (coldest, hottest) = (*TEMPERATURE_SCALE.start(), *TEMPERATURE_SCALE.end());
        let range = hottest - coldest;
        let at = |temperature: f32| bar.left() + (temperature - coldest) / range * bar.width();
        for step in 0..STEPS {
            let [from, to] =
                [step, step + 1].map(|step| coldest + range * step as f32 / STEPS as f32);
            let color = swatch_color(temperature_color((from + to) / 2.));
            let step = Rect::from_x_y_ranges(at(from)..=at(to), bar.y_range());
            ui.painter().rect_filled(step, 0., color);
        }
        ui.label("Hot");
        let mark = egui::pos2(at(FREEZING), bar.bottom());
        let color = ui.visuals().text_color();
        let line = [
            mark - egui::vec2(0., bar.height()),
            mark + egui::vec2(0., MARK),
        ];
        ui.painter()
            .line_segment(line, egui::Stroke::new(1.5_f32, Color32::BLACK));
        ui.painter().text(
            mark + egui::vec2(0., MARK),
            egui::Align2::CENTER_TOP,
            "Freezing point",
            egui::TextStyle::Body.resolve(ui.style()),
            color,
        );
        // On the same row, before it: the panel has no room for another one.
        let row = egui::pos2(ui.min_rect().left(), mark.y + MARK);
        if currents {
            show_current_legend(ui, row);
        }
    });
    // The room of the texts painted under the bar.
    ui.add_space(MARK + ui.text_style_height(&egui::TextStyle::Body));
}

/// Tells what the arrows over the ocean stand for: one of them, then its name, painted from
/// `at: Pos2`, their top left corner.
fn show_current_legend(ui: &Ui, at: egui::Pos2) {
    const LENGTH: f32 = 16.;
    const HEAD: f32 = 7.;
    /// Half the widths of the shaft and of the base of the head.
    const WIDTHS: [f32; 2] = [1., 4.];
    const MARGIN: f32 = 1.5;

    let painter = ui.painter();
    let font = egui::TextStyle::Body.resolve(ui.style());
    let left = at + egui::vec2(LENGTH + 6., 0.);
    let color = ui.visuals().text_color();
    let text = painter.text(left, egui::Align2::LEFT_TOP, "Currents", font, color);
    let tail = egui::pos2(at.x, text.center().y);
    for (color, margin) in [(Color32::WHITE, MARGIN), (swatch_color(DARK), 0.)] {
        let base = LENGTH - HEAD - margin;
        let [shaft, head] = WIDTHS.map(|width| width + margin);
        let shaft = [egui::vec2(-margin, -shaft), egui::vec2(base, shaft)];
        let shaft = Rect::from_min_max(tail + shaft[0], tail + shaft[1]);
        painter.rect_filled(shaft, 0., color);
        let head = [(base, -head), (LENGTH + 2. * margin, 0.), (base, head)];
        let head = head.map(|(x, y)| tail + egui::vec2(x, y)).to_vec();
        painter.add(egui::Shape::convex_polygon(head, color, egui::Stroke::NONE));
    }
}

/// Shows a `color: [f32; 3]` of the map, then its `label: &str`.
fn show_legend_row(ui: &mut Ui, color: [f32; 3], label: &str) {
    ui.horizontal(|ui| {
        let (swatch, _) = ui.allocate_exact_size(egui::vec2(16., 10.), egui::Sense::hover());
        ui.painter().rect_filled(swatch, 0., swatch_color(color));
        ui.label(label);
    });
}

/// Tells the marks of the volcanoes apart.
fn show_volcano_legend(ui: &mut Ui) {
    for active in [true, false] {
        ui.horizontal(|ui| {
            let (swatch, _) = ui.allocate_exact_size(egui::vec2(16., 12.), egui::Sense::hover());
            let color = swatch_color(volcano_color(active));
            let outline = egui::Stroke::new(1.5_f32, Color32::WHITE);
            ui.painter().circle(swatch.center(), 5., color, outline);
            ui.label(volcano_label(active));
        });
    }
}

/// What the user reads while a `Work` goes on, as a `&str`: `None` when nothing does.
fn work_label(work: Work) -> Option<&'static str> {
    match work {
        Work::Idle => None,
        Work::Drawing => Some("Drawing…"),
        Work::Generating => Some("Generating…"),
    }
}

/// Runs the interface: returns the `Rect` its panels leave free for the map. A view the map
/// on display does not offer gives way to the default one.
pub fn show_window(egui: &Context, state: &mut State) -> Rect {
    state.view = state.view.on(state.shown);
    TopBottomPanel::top("my_top_bar").show(egui, |ui| {
        ui.with_layout(Layout::left_to_right(egui::Align::Center), |ui| {
            // One generation at a time: a click during it would only run it again.
            let idle = state.work != Work::Generating;
            if ui
                .add_enabled(idle, egui::Button::new("Generate"))
                .clicked()
            {
                state.regenerate = true;
            }
            ui.add(label("Seed"));
            ui.add(egui::Slider::new(&mut state.settings.seed, 1..=2u64.pow(16)).logarithmic(true));
            if let Some(text) = work_label(state.work) {
                ui.spinner();
                ui.label(text);
            }
        });
    });
    SidePanel::left("my_side_panel")
        .min_width(150.)
        .show(egui, |ui| {
            // The legends leave the smallest windows.
            ScrollArea::vertical().show(ui, |ui| {
                Grid::new("my_grid")
                    .num_columns(2)
                    // Any farther apart, the rows push the legends out of a window of 680 points.
                    .spacing([40.0, 3.0])
                    .striped(true)
                    .show(ui, |ui| {
                        show_widgets(ui, state);
                    });
                match state.view {
                    View::Biomes => show_biome_legend(ui, state.shown),
                    View::Plates => {
                        show_boundary_legend(ui);
                        show_volcano_legend(ui);
                    }
                    View::Temperature => show_temperature_legend(ui, state.currents),
                    View::Elevation => (),
                }
            });
        });
    egui.available_rect()
}

/// Smallest side of a cell whose outlines are drawn, in pixels: any smaller, the lines
/// would cover the map.
const SMALLEST_OUTLINED_CELL: f32 = 4.5;

/// Tells whether the outlines fit the cells of a map, as a `bool`, from their
/// `cell_side: f32` in map units and the `pixels_per_unit: f32` of the camera.
pub fn outlines_fit(cell_side: f32, pixels_per_unit: f32) -> bool {
    cell_side * pixels_per_unit >= SMALLEST_OUTLINED_CELL
}

/// Radius of the compass, in points.
const COMPASS_RADIUS: f32 = 30.;

/// Direction on the screen of a direction of the map, as an `egui::Vec2` of the same
/// length: `angle: f32` in degrees counterclockwise from the east, seen by a gaze turned
/// by `heading: f32`, in radians clockwise from the north.
fn compass_direction(angle: f32, heading: f32) -> egui::Vec2 {
    // Clockwise from the top of the screen, whose y axis goes down.
    let (sin, cos) = (std::f32::consts::FRAC_PI_2 - angle.to_radians() - heading).sin_cos();
    egui::vec2(sin, -cos)
}

/// Draws a compass in the top right corner of the `free: Rect` area left to the map, turned
/// with the `heading: f32` of the gaze, in radians clockwise from the north: 0 from above.
/// Its arrow follows the wind of the `drawn: &MapSettings` of the map, when it has one; a
/// faint one shows that of the `next: &MapSettings` generation while it differs. A planet
/// has no compass: its winds blow in every direction.
pub fn show_compass(
    egui: &Context,
    free: Rect,
    heading: f32,
    drawn: &MapSettings,
    next: &MapSettings,
) {
    let margin = COMPASS_RADIUS + 26.;
    let center = free.right_top() + egui::vec2(-margin, margin);
    let room = free.contains(center + egui::vec2(-margin, margin));
    if !room || drawn.shape == MapShape::Planet {
        return;
    }
    let painter = egui.layer_painter(egui::LayerId::background());
    let ink = Color32::from_gray(235);
    painter.circle(
        center,
        COMPASS_RADIUS,
        Color32::from_black_alpha(150),
        egui::Stroke::new(1.5_f32, ink),
    );
    for (cardinal, angle) in [("E", 0.), ("N", 90.), ("W", 180.), ("S", 270.)] {
        let direction = compass_direction(angle, heading);
        let tick = [COMPASS_RADIUS - 5., COMPASS_RADIUS].map(|radius| center + radius * direction);
        painter.line_segment(tick, egui::Stroke::new(1.5_f32, ink));
        painter.text(
            center + (COMPASS_RADIUS + 11.) * direction,
            egui::Align2::CENTER_CENTER,
            cardinal,
            egui::FontId::proportional(13.),
            ink,
        );
    }
    let arrow = |settings: &MapSettings, color: Color32| {
        let half = (COMPASS_RADIUS - 8.) * compass_direction(settings.wind_angle, heading);
        painter.arrow(center - half, 2. * half, egui::Stroke::new(2.5_f32, color));
    };
    let windy = |settings: &MapSettings| settings.shape == MapShape::Flat && settings.wind > 0.;
    if windy(next) && (!windy(drawn) || next.wind_angle != drawn.wind_angle) {
        arrow(next, Color32::from_white_alpha(70));
    }
    if windy(drawn) {
        arrow(drawn, swatch_color(math::biomes::FRESH_WATER_COLOR.into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2, Pos2, RawInput, Shape};

    /// Shapes drawn by the real interface in a `View`.
    fn shapes(view: View) -> Vec<Shape> {
        shapes_of(State {
            view,
            ..State::default()
        })
    }

    /// Shapes drawn by the real interface in a given `State`.
    fn shapes_of(mut state: State) -> Vec<Shape> {
        let context = Context::default();
        let mut shapes = vec![];
        // The first frame only measures the interface.
        for _ in 0..3 {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                ..RawInput::default()
            };
            let output = context.run(input, |egui| {
                show_window(egui, &mut state);
            });
            shapes = output.shapes.into_iter().map(|s| s.shape).collect();
        }
        shapes
    }

    /// Height of the middle of a text on the screen, `None` when it is not written.
    fn height(shapes: &[Shape], label: &str) -> Option<f32> {
        place(shapes, label).map(|place| place.y)
    }

    #[test]
    fn the_interface_keeps_the_inputs_it_uses() {
        let context = Context::default();
        let mut state = State::default();
        let mut free = Rect::NOTHING;
        // An event, then the frame after it: the interface reacts one frame late.
        let mut after = |events: Vec<egui::Event>| {
            for events in [events, vec![]] {
                let input = RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                    events,
                    ..RawInput::default()
                };
                let _ = context.run(input, |egui| free = show_window(egui, &mut state));
            }
            (InterfaceFocus::of(&context), free)
        };
        let (focus, free) = after(vec![]);
        assert_eq!(focus, InterfaceFocus::default());

        // Over the map, the wheel and the keys are for the camera.
        let (focus, _) = after(vec![egui::Event::PointerMoved(free.center())]);
        assert_eq!(focus, InterfaceFocus::default());
        // Over the panel of the settings, the wheel is for the interface.
        let (focus, _) = after(vec![egui::Event::PointerMoved(pos2(20., free.center().y))]);
        assert!(focus.pointer && !focus.keyboard, "{focus:?}");

        // Tab gives the keys to a widget: the arrows then change its value.
        let (focus, _) = after(vec![egui::Event::Key {
            key: egui::Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        assert!(focus.keyboard, "{focus:?}");
    }

    #[test]
    fn the_plates_view_has_a_legend() {
        let [plates, biomes, elevation] = [View::Plates, View::Biomes, View::Elevation].map(shapes);
        for kind in BoundaryKind::ALL {
            let label = boundary_label(kind);
            let row = height(&plates, label);
            let row = row.unwrap_or_else(|| panic!("no legend for {kind:?}"));
            assert!((0.0..680.).contains(&row), "{kind:?} is out of the window");
            // Its color, on the same row.
            let [r, g, b] = boundary_color(kind).map(|channel| (255. * channel).round() as u8);
            let swatch = plates.iter().any(|shape| match shape {
                Shape::Rect(rect) => {
                    rect.fill == Color32::from_rgb(r, g, b)
                        && (rect.rect.center().y - row).abs() < 4.
                }
                _ => false,
            });
            assert!(swatch, "no color for {kind:?}");
            for other in [&biomes, &elevation] {
                assert!(height(other, "Generate").is_some());
                assert_eq!(height(other, label), None);
            }
        }
    }

    #[test]
    fn the_biomes_view_has_a_legend() {
        for shown in [MapShape::Flat, MapShape::Planet] {
            let [biomes, plates, elevation] =
                [View::Biomes, View::Plates, View::Elevation].map(|view| {
                    shapes_of(State {
                        view,
                        shown,
                        ..State::default()
                    })
                });
            let offered: Vec<_> = Biome::offered(shown).collect();
            for biome in Biome::ALL {
                let label = biome_label(biome);
                for other in [&plates, &elevation] {
                    assert_eq!(height(other, label), None);
                }
                let row = height(&biomes, label);
                let case = format!("{shown:?}, {biome:?}");
                // Those the shape cannot have would only take room.
                assert_eq!(row.is_some(), offered.contains(&biome), "{case}");
                let Some(row) = row else { continue };
                assert!((0.0..680.).contains(&row), "{case} at {row}: out");
                // Its color, on the same row.
                let color = swatch_color(biome.color().into());
                let swatch = biomes.iter().any(|shape| match shape {
                    Shape::Rect(rect) => {
                        rect.fill == color && (rect.rect.center().y - row).abs() < 4.
                    }
                    _ => false,
                });
                assert!(swatch, "no color for {case}");
            }
        }
    }

    /// Clicks on a text of the real interface, then returns the new `State`.
    fn click(state: State, label: &str) -> State {
        let clicked = click_at(state, |shapes| place(shapes, label));
        clicked.unwrap_or_else(|| panic!("no {label}"))
    }

    /// Center of a text on the screen, `None` when it is not written.
    fn place(shapes: &[Shape], label: &str) -> Option<Pos2> {
        shapes.iter().find_map(|shape| match shape {
            Shape::Text(text) if text.galley.text() == label => {
                Some(shape.visual_bounding_rect().center())
            }
            _ => None,
        })
    }

    /// Clicks on the point of the interface found by `target` among its shapes: returns the
    /// `State` after it, `None` when there is no such point.
    fn click_at(mut state: State, target: impl Fn(&[Shape]) -> Option<Pos2>) -> Option<State> {
        let context = Context::default();
        let mut button = None;
        for step in 0..6 {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                ..RawInput::default()
            };
            if let (Some(pos), 3..) = (button, step) {
                input.events.push(egui::Event::PointerMoved(pos));
                if step > 3 {
                    input.events.push(egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: step == 4,
                        modifiers: egui::Modifiers::default(),
                    });
                }
            }
            let output = context.run(input, |egui| {
                show_window(egui, &mut state);
            });
            let shapes: Vec<_> = output.shapes.into_iter().map(|s| s.shape).collect();
            button = target(&shapes);
        }
        button.map(|_| state)
    }

    #[test]
    fn a_generation_shows_and_cannot_be_asked_twice() {
        let working = |work| State {
            work,
            ..State::default()
        };
        assert!(click(State::default(), "Generate").regenerate);
        // The views are still switched while the worker draws: only the last one counts.
        assert!(click(working(Work::Drawing), "Generate").regenerate);
        assert!(!click(working(Work::Generating), "Generate").regenerate);
        assert!(click(working(Work::Generating), "3D").in_relief);

        let signs = ["Drawing…", "Generating…"];
        let idle = shapes_of(State::default());
        assert!(signs.iter().all(|sign| height(&idle, sign).is_none()));
        for (work, sign) in [Work::Drawing, Work::Generating].into_iter().zip(signs) {
            let shapes = shapes_of(working(work));
            // On the row of the button, which does not move: neither does the map.
            let row = height(&shapes, sign).unwrap_or_else(|| panic!("no {sign}"));
            let button = height(&shapes, "Generate").unwrap();
            assert!(
                (row - button).abs() < 4.,
                "{sign} at {row}, button at {button}"
            );
            assert_eq!(height(&idle, "Generate"), Some(button));
            let below = height(&idle, "Size:");
            assert!(below.is_some() && height(&shapes, "Size:") == below);
        }
    }

    #[test]
    fn the_map_switches_between_2d_and_3d_in_every_view() {
        for view in View::offered(MapShape::Flat) {
            let state = State {
                view,
                ..State::default()
            };
            assert!(!state.in_relief, "starts in 2D");
            let state = click(state, "3D");
            assert!(state.in_relief && state.view == view);
            let state = click(state, "2D");
            assert!(!state.in_relief && state.view == view);
            assert!(!state.regenerate, "the map is generated again");
        }
    }

    #[test]
    fn the_settings_of_the_noise_only_show_with_it() {
        assert_eq!(State::default().settings.relief, ReliefSource::Tectonic);
        for (relief, shown) in [(ReliefSource::Tectonic, false), (ReliefSource::Noise, true)] {
            let mut state = State::default();
            state.settings.relief = relief;
            let shapes = shapes_of(state);
            for label in ["Distance:", "Reshaping:"] {
                assert_eq!(
                    height(&shapes, label).is_some(),
                    shown,
                    "{relief:?}: {label}"
                );
            }
            // Those of the growth only show with the plates.
            for label in ["Iterations:", "Epochs:"] {
                assert_eq!(
                    height(&shapes, label).is_some(),
                    !shown,
                    "{relief:?}: {label}"
                );
            }
            for label in ["Relief:", "Tectonic", "Noise", "Sea level:", "Plates:"] {
                assert!(height(&shapes, label).is_some(), "{relief:?}: no {label}");
            }
        }
    }

    #[test]
    fn the_erosion_only_shows_with_the_plates() {
        assert_eq!(State::default().settings.erosion, 1.);
        assert_eq!(EROSIONS, 0.0..=2.0);
        for (erosion, percentage) in [(0., "0 %"), (1., "100 %"), (2., "200 %")] {
            for (relief, shown) in [(ReliefSource::Tectonic, true), (ReliefSource::Noise, false)] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.erosion = erosion;
                let shapes = shapes_of(state);
                let row = height(&shapes, "Erosion:");
                assert_eq!(row.is_some(), shown, "{relief:?}");
                assert_eq!(height(&shapes, percentage).is_some(), shown, "{relief:?}");
                if let (Some(row), Some(value)) = (row, height(&shapes, percentage)) {
                    assert!((row - value).abs() < 4., "{percentage} is on another row");
                }
            }
        }
    }

    #[test]
    fn the_volcanoes_only_show_with_the_plates() {
        assert_eq!(State::default().settings.volcano_share, 0.5);
        assert_eq!(VOLCANO_SHARES, 0.0..=1.0);
        assert_eq!(State::default().settings.hotspot_count, 3);
        assert_eq!(HOTSPOT_COUNTS, 0..=8);
        for (count, text) in [(0, "0"), (3, "3"), (8, "8")] {
            for (relief, shown) in [(ReliefSource::Tectonic, true), (ReliefSource::Noise, false)] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.hotspot_count = count;
                let shapes = shapes_of(state);
                let row = height(&shapes, "Hotspots:");
                assert_eq!(row.is_some(), shown, "{relief:?}");
                let Some(row) = row else { continue };
                // The other rows may hold the same number.
                let value = shapes.iter().any(|shape| match shape {
                    Shape::Text(label) if label.galley.text() == text => {
                        (shape.visual_bounding_rect().center().y - row).abs() < 4.
                    }
                    _ => false,
                });
                assert!(value, "no {text} on the row of the hotspots");
            }
        }
        for (share, percentage) in [(0., "0 %"), (0.43, "43 %"), (1., "100 %")] {
            for (relief, shown) in [(ReliefSource::Tectonic, true), (ReliefSource::Noise, false)] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.volcano_share = share;
                // Tells apart the row of the erosion.
                state.settings.erosion = 1.7;
                let shapes = shapes_of(state);
                let row = height(&shapes, "Volcanoes:");
                assert_eq!(row.is_some(), shown, "{relief:?}");
                assert_eq!(height(&shapes, percentage).is_some(), shown, "{relief:?}");
                if let (Some(row), Some(value)) = (row, height(&shapes, percentage)) {
                    assert!((row - value).abs() < 4., "{percentage} is on another row");
                }
            }
        }
    }

    #[test]
    fn the_wind_shows_with_every_relief() {
        assert_eq!(State::default().settings.wind, 0.7);
        assert_eq!(State::default().settings.wind_angle, 0.);
        for (wind, angle, percentage, degrees) in [
            (0., 0., "0 %", "0°"),
            (1., 360., "100 %", "360°"),
            (0.37, 135., "37 %", "135°"),
        ] {
            for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
                let mut state = State::default();
                state.settings.relief = relief;
                state.settings.wind = wind;
                state.settings.wind_angle = angle;
                // Tells apart the other rows holding a percentage.
                state.settings.erosion = 1.7;
                state.settings.volcano_share = 0.43;
                state.settings.continent_share = 0.21;
                let shapes = shapes_of(state);
                for (label, value) in [("Wind:", percentage), ("Wind to:", degrees)] {
                    let row = height(&shapes, label);
                    let row = row.unwrap_or_else(|| panic!("{relief:?}: no {label}"));
                    let on_row = shapes.iter().any(|shape| match shape {
                        Shape::Text(text) if text.galley.text() == value => {
                            (shape.visual_bounding_rect().center().y - row).abs() < 4.
                        }
                        _ => false,
                    });
                    assert!(on_row, "{relief:?}: no {value} on the row of {label}");
                }
            }
        }
    }

    #[test]
    fn the_planet_hides_what_only_a_flat_map_uses() {
        /// Rows of the settings a planet has no use for, with the choices of the display.
        const FLAT_ONLY: [&str; 6] = [
            "Display:",
            "2D",
            "3D",
            "Distance:",
            "Reshaping:",
            "Wind to:",
        ];
        // Settings whose values are told apart from the default ones, and from each other.
        let mut state = State::default();
        state.settings.relief = ReliefSource::Noise;
        state.settings.wind = 0.37;
        state.settings.wind_angle = 135.;
        state.settings.distance_fn = DistanceFn::Squircle;
        state.settings.reshape_fn = ReshapingFn::Smooth3;
        state.in_relief = true;
        let before = state.settings;
        // The values of the rows of the wind, each on its own row.
        let on_row = |shapes: &[Shape], label: &str, value: &str| {
            let row = height(shapes, label).unwrap_or_else(|| panic!("no {label}"));
            shapes.iter().any(|shape| match shape {
                Shape::Text(text) if text.galley.text() == value => {
                    (shape.visual_bounding_rect().center().y - row).abs() < 4.
                }
                _ => false,
            })
        };

        // A flat map offers both shapes, and everything it uses.
        let flat = shapes_of(State { ..state });
        let offered = ["Shape:", "Flat", "Planet", "Wind:"];
        for label in offered.into_iter().chain(FLAT_ONLY) {
            assert!(height(&flat, label).is_some(), "flat: no {label}");
        }
        let (shape, flat_choice) = (height(&flat, "Shape:"), height(&flat, "Flat"));
        assert!(
            (shape.unwrap() - flat_choice.unwrap()).abs() < 4.,
            "not a row"
        );
        assert!(on_row(&flat, "Wind:", "37 %") && on_row(&flat, "Wind to:", "135°"));

        // The shape is that of the next map: nothing is generated before the user asks.
        let state = click(state, "Planet");
        assert_eq!(state.settings.shape, MapShape::Planet);
        assert!(!state.regenerate, "the map is generated again");
        assert_eq!(
            state.settings,
            MapSettings {
                shape: MapShape::Planet,
                ..before
            },
            "another setting has changed"
        );
        assert!(state.in_relief, "the display has changed");
        assert_eq!(
            state.shown,
            MapShape::Flat,
            "the map on display has changed"
        );
        // The settings of the generation follow at once; the display is that of the flat
        // map still shown.
        let asked = shapes_of(State { ..state });
        for label in &FLAT_ONLY[3..] {
            assert_eq!(height(&asked, label), None, "planet asked for: {label}");
        }
        for label in &FLAT_ONLY[..3] {
            assert!(
                height(&asked, label).is_some(),
                "flat map shown: no {label}"
            );
        }
        // Once the planet is on display, nothing is left of what only a flat map uses.
        let on_display = |state: &State, shown| State { shown, ..*state };
        let planet = shapes_of(on_display(&state, MapShape::Planet));
        for label in FLAT_ONLY {
            assert_eq!(height(&planet, label), None, "planet: {label}");
        }
        // What a planet does use stays, higher up.
        for label in ["Shape:", "Flat", "Planet", "View:", "Size:", "Sea level:"] {
            assert!(height(&planet, label).is_some(), "planet: no {label}");
        }
        let rivers = [&planet, &flat].map(|shapes| height(shapes, "Rivers:").expect("no Rivers:"));
        assert!(rivers[0] < rivers[1], "{rivers:?}");

        // The plates raise a planet too: their settings stay, those of a flat map do not.
        let mut tectonic = on_display(&state, MapShape::Planet);
        tectonic.settings.relief = ReliefSource::Tectonic;
        let shapes = shapes_of(State { ..tectonic });
        for label in ["Relief:", "Tectonic", "Iterations:", "Erosion:"] {
            assert!(height(&shapes, label).is_some(), "planet: no {label}");
        }
        for label in FLAT_ONLY {
            assert_eq!(height(&shapes, label), None, "planet with plates: {label}");
        }
        let tectonic = click(tectonic, "Flat");
        assert_eq!(tectonic.settings.relief, ReliefSource::Tectonic);
        let shapes = shapes_of(on_display(&tectonic, MapShape::Flat));
        for label in ["Relief:", "Tectonic", "Iterations:", "Wind:", "Display:"] {
            assert!(height(&shapes, label).is_some(), "back to flat: no {label}");
        }

        // Back to a flat map, the rows return with their values: those of the generation
        // at once, the display with the map.
        let state = click(on_display(&state, MapShape::Planet), "Flat");
        assert_eq!(state.settings, before);
        assert!(state.in_relief && !state.regenerate);
        let asked = shapes_of(State { ..state });
        assert_eq!(
            height(&asked, "Display:"),
            None,
            "the planet is still shown"
        );
        assert!(on_row(&asked, "Wind:", "37 %") && on_row(&asked, "Wind to:", "135°"));
        let back = shapes_of(on_display(&state, MapShape::Flat));
        for label in FLAT_ONLY {
            assert_eq!(height(&back, label), height(&flat, label), "{label}");
        }
        assert!(on_row(&back, "Wind:", "37 %") && on_row(&back, "Wind to:", "135°"));

        // The compass tells the direction of the wind, which a planet does not have.
        let on_planet = MapSettings {
            shape: MapShape::Planet,
            ..before
        };
        assert!(!compass(0., before, before).is_empty());
        assert!(compass(0., on_planet, on_planet).is_empty());
        assert!(compass(0., on_planet, before).is_empty());
        // Nor does the wind to come on the planet asked for.
        let tips = arrows(&compass(0., before, on_planet));
        assert!(tips.len() == 1 && tips[0].1.a() == 255, "{tips:?}");
        let calm = MapSettings { wind: 0., ..before };
        assert!(arrows(&compass(0., calm, on_planet)).is_empty());
    }

    #[test]
    fn the_planet_offers_its_wind() {
        let on_row = |shapes: &[Shape], label: &str, value: &str| {
            let row = height(shapes, label).unwrap_or_else(|| panic!("no {label}"));
            shapes.iter().any(|shape| match shape {
                Shape::Text(text) if text.galley.text() == value => {
                    (shape.visual_bounding_rect().center().y - row).abs() < 4.
                }
                _ => false,
            })
        };
        for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
            for (wind, percentage) in [(0., "0 %"), (0.37, "37 %"), (1., "100 %")] {
                let mut state = State {
                    shown: MapShape::Planet,
                    ..State::default()
                };
                state.settings.shape = MapShape::Planet;
                state.settings.relief = relief;
                state.settings.wind = wind;
                state.settings.wind_angle = 135.;
                let settings = state.settings;
                let planet = shapes_of(State { ..state });
                let case = format!("{relief:?}, {percentage}");
                assert!(on_row(&planet, "Wind:", percentage), "{case}");
                // With the settings of the climate, in the window, and without a direction.
                let rows = ["Continents:", "Wind:", "Temperature:", "Tilt:"];
                let rows = rows.map(|label| height(&planet, label).expect(label));
                assert!(rows.is_sorted_by(|a, b| a < b), "{case}: {rows:?}");
                assert!(rows[3] < 680., "{case}: {rows:?}");
                assert_eq!(height(&planet, "Wind to:"), None, "{case}");
                assert!(compass(0., settings, settings).is_empty(), "{case}");
                // The same wind on a flat map, then back on the planet.
                let flat = click(state, "Flat");
                let shapes = shapes_of(State { ..flat });
                assert!(on_row(&shapes, "Wind:", percentage), "{case}");
                assert!(on_row(&shapes, "Wind to:", "135°"), "{case}");
                assert_eq!(click(flat, "Planet").settings, settings, "{case}");
            }
        }
    }

    #[test]
    fn the_planet_offers_its_local_winds() {
        const ROW: &str = "Local winds:";
        let on_row = |shapes: &[Shape], value: &str| {
            let row = height(shapes, ROW).unwrap_or_else(|| panic!("no {ROW}"));
            shapes.iter().any(|shape| match shape {
                Shape::Text(text) if text.galley.text() == value => {
                    (shape.visual_bounding_rect().center().y - row).abs() < 4.
                }
                _ => false,
            })
        };
        assert_eq!(State::default().settings.local_wind_count, 6);
        assert_eq!(LOCAL_WIND_COUNTS, 0..=12);

        // No more than what the map takes.
        let mut beyond = State::default();
        beyond.settings.local_wind_count = 99;
        let beyond = click(beyond, "Planet");
        assert_eq!(beyond.settings.local_wind_count, 12);

        // As soon as a planet is asked for, whatever is on display.
        for shown in [MapShape::Flat, MapShape::Planet] {
            for count in [0, 6, 12] {
                let mut state = State {
                    shown,
                    ..State::default()
                };
                state.settings.local_wind_count = count;
                let case = format!("{shown:?} shown, {count} winds");
                let flat = shapes_of(State { ..state });
                assert_eq!(height(&flat, ROW), None, "{case}: on a flat map");
                let asked = click(state, "Planet");
                assert!(!asked.regenerate, "{case}: generated again");
                let shapes = shapes_of(State { ..asked });
                assert!(on_row(&shapes, &count.to_string()), "{case}");
                // Hidden on a flat map, it keeps its value.
                let back = click(asked, "Flat");
                assert_eq!(height(&shapes_of(State { ..back }), ROW), None, "{case}");
                let again = click(back, "Planet");
                assert_eq!(again.settings.local_wind_count, count, "{case}");
                assert!(on_row(&shapes_of(again), &count.to_string()), "{case}");
            }
        }
    }

    #[test]
    fn the_planet_offers_its_arrows() {
        use background::Job;
        use mesh::MapMesh;
        use std::sync::Arc;

        // Only once a planet is on display, whatever the shape asked for.
        for shape in [MapShape::Flat, MapShape::Planet] {
            for (shown, offered) in [(MapShape::Flat, false), (MapShape::Planet, true)] {
                let mut state = State {
                    shown,
                    ..State::default()
                };
                state.settings.shape = shape;
                assert!(!state.show_winds, "shown before the user asks");
                let shapes = shapes_of(state);
                let case = format!("{shown:?} shown, {shape:?} asked for");
                assert_eq!(height(&shapes, "Winds").is_some(), offered, "{case}");
                // All on one row, which leaves the others their room.
                let row = height(&shapes, "Show:").expect("no Show:");
                let boxes = ["Sites", "Outlines", "Winds"];
                for label in &boxes[..if offered { 3 } else { 2 }] {
                    let on = height(&shapes, label).unwrap_or_else(|| panic!("{case}: no {label}"));
                    assert!((on - row).abs() < 4., "{case}: {label} on another row");
                }
            }
        }

        // The box, and nothing else: the planet on display already has its arrows.
        let settings = MapSettings {
            shape: MapShape::Planet,
            size: 64,
            ..State::default().settings
        };
        let boundary = math::Boundary::from_top_left(math::glm::vec2(-32., 32.), 64., 64.);
        let planet = Arc::new(math::map::new_map(boundary, settings));
        let planet_shown = || State {
            shown: MapShape::Planet,
            settings,
            ..State::default()
        };
        let mut ticked = click(planet_shown(), "Winds");
        assert!(ticked.show_winds && !ticked.regenerate);
        assert!(ticked.show_outlines && !ticked.show_sites);
        assert_eq!(ticked.settings, settings);
        let drawn = ticked.look(MapShape::Planet);
        let job = Job::next(&mut ticked, &planet, drawn);
        assert!(job.is_none(), "the worker is asked for the arrows");
        // The same ones in every view: switching it leaves them on the graphics card.
        let arrows = |view| MapMesh::new(&planet, Look::new(view, false)).winds;
        let biomes = arrows(View::Biomes);
        assert!(!biomes.indices.is_empty(), "no arrow");
        for view in View::offered(MapShape::Planet) {
            assert!(arrows(view) == biomes, "other arrows in {view:?}");
        }
        // The other boxes are still their own.
        let sites = click(planet_shown(), "Sites");
        assert!(sites.show_sites && sites.show_outlines && !sites.show_winds);
        let outlines = click(planet_shown(), "Outlines");
        assert!(!outlines.show_outlines && !outlines.show_sites && !outlines.show_winds);

        // Its value stays while a flat map is shown, then it is unticked the same way.
        let flat = State {
            shown: MapShape::Flat,
            ..ticked
        };
        let flat = click(click(flat, "Flat"), "Planet");
        assert!(flat.show_winds, "the value is lost");
        let back = State {
            shown: MapShape::Planet,
            ..flat
        };
        assert!(!click(back, "Winds").show_winds);
    }

    #[test]
    fn the_planet_offers_its_night() {
        // Only on a planet, in the view of the biomes, whatever the shape asked for.
        for shape in [MapShape::Flat, MapShape::Planet] {
            for shown in [MapShape::Flat, MapShape::Planet] {
                for view in View::offered(shown) {
                    let mut state = State {
                        shown,
                        view,
                        show_winds: true,
                        ..State::default()
                    };
                    state.settings.shape = shape;
                    let case = format!("{view:?}, {shown:?} shown, {shape:?} asked for");
                    let offered = shown == MapShape::Planet && view == View::Biomes;
                    assert!(state.show_night, "not ticked at first");
                    assert_eq!(state.night_falls(view), offered, "{case}");
                    let shapes = shapes_of(state);
                    assert_eq!(height(&shapes, "Night").is_some(), offered, "{case}");
                    if !offered {
                        continue;
                    }
                    // Last on the row of the other boxes, and no wider than that of the views.
                    let row = height(&shapes, "Show:").expect("no Show:");
                    let right = |label: &str| {
                        let text = shapes.iter().find(
                            |shape| matches!(shape, Shape::Text(text) if text.galley.text() == label),
                        );
                        let text = text.unwrap_or_else(|| panic!("{case}: no {label}"));
                        text.visual_bounding_rect().right()
                    };
                    let boxes = ["Sites", "Outlines", "Winds", "Night"];
                    for label in boxes {
                        let on = height(&shapes, label).expect(label);
                        assert!((on - row).abs() < 4., "{case}: {label} on another row");
                    }
                    assert!(boxes.is_sorted_by(|a, b| right(a) < right(b)), "{case}");
                    assert!(right("Night") <= right("Temperature"), "{case}: too wide");
                }
            }
        }

        // The box, and nothing else: no other map, no other drawing.
        let planet = || State {
            shown: MapShape::Planet,
            ..State::default()
        };
        let day = click(planet(), "Night");
        assert!(!day.show_night && !day.night_falls(View::Biomes));
        assert!(!day.regenerate && day.settings == planet().settings);
        assert!(day.show_outlines && !day.show_sites && !day.show_winds);
        assert!(click(planet(), "Winds").show_night);
        // Its value stays while another view is shown, then it is ticked the same way.
        let day = click(click(day, "Elevation"), "Biomes");
        assert!(!day.show_night, "the value is lost");
        assert!(click(day, "Night").night_falls(View::Biomes));

        // The view on display decides, until the one asked for is drawn.
        let asked = click(planet(), "Temperature");
        assert!(asked.night_falls(View::Biomes) && !asked.night_falls(View::Temperature));
    }

    #[test]
    fn the_planet_offers_its_climate() {
        const ROWS: [&str; 2] = ["Temperature:", "Tilt:"];
        const FREEZING_LABEL: &str = "Freezing point";
        let on_row = |shapes: &[Shape], label: &str, value: &str| {
            let row = height(shapes, label).unwrap_or_else(|| panic!("no {label}"));
            shapes.iter().any(|shape| match shape {
                Shape::Text(text) if text.galley.text() == value => {
                    (shape.visual_bounding_rect().center().y - row).abs() < 4.
                }
                _ => false,
            })
        };
        let mut state = State::default();
        assert_eq!(state.settings.temperature, 0.5);
        assert_eq!(state.settings.tilt, 23.);
        state.settings.temperature = 0.37;
        state.settings.tilt = 64.;
        let before = state.settings;

        // A flat map has no climate: neither the rows nor the view.
        let flat = shapes_of(State { ..state });
        for label in ROWS.into_iter().chain(["Temperature", FREEZING_LABEL]) {
            assert_eq!(height(&flat, label), None, "flat: {label}");
        }

        // A planet asked for: its settings at once, its view once it is on display.
        let asked = click(state, "Planet");
        let shapes = shapes_of(State { ..asked });
        assert!(on_row(&shapes, "Temperature:", "37 %"), "no 37 %");
        assert!(on_row(&shapes, "Tilt:", "64°"), "no 64°");
        assert_eq!(height(&shapes, "Temperature"), None, "a flat map is shown");
        let planet = State {
            shown: MapShape::Planet,
            ..asked
        };
        let shapes = shapes_of(State { ..planet });
        assert!(on_row(&shapes, "View:", "Temperature"), "not a view");
        assert_eq!(height(&shapes, FREEZING_LABEL), None, "another view");
        let warm = click(planet, "Temperature");
        assert_eq!(warm.view, View::Temperature);
        assert!(!warm.regenerate, "the planet is generated again");

        // Its legend: the gradient of the globe from left to right, whose freezing point is
        // under its own color.
        let shapes = shapes_of(State { ..warm });
        let mark = center_of(&shapes, FREEZING_LABEL);
        assert!((0.0..680.).contains(&mark.y), "out of the window: {mark:?}");
        let bar: Vec<_> = shapes
            .iter()
            .filter_map(|shape| match shape {
                Shape::Rect(rect) if (4.0..40.).contains(&(mark.y - rect.rect.center().y)) => {
                    Some((rect.rect, rect.fill))
                }
                _ => None,
            })
            .filter(|(rect, _)| rect.width() < 20.)
            .collect();
        assert!(bar.len() > 20, "{} colors are not a gradient", bar.len());
        let (left, right) = (bar[0].0.left(), bar[bar.len() - 1].0.right());
        assert!(right - left > 100., "from {left} to {right}");
        let coldest = *TEMPERATURE_SCALE.start();
        let range = TEMPERATURE_SCALE.end() - coldest;
        for (rect, fill) in &bar {
            let ratio = (rect.center().x - left) / (right - left);
            let expected = swatch_color(view::temperature_color(coldest + range * ratio));
            for (a, b) in fill.to_array().into_iter().zip(expected.to_array()) {
                assert!(a.abs_diff(b) <= 2, "{fill:?}, not {expected:?} at {ratio}");
            }
        }
        let ratio = (mark.x - left) / (right - left);
        let marked = coldest + range * ratio;
        assert!((marked - FREEZING).abs() < 0.02, "the mark is at {marked}");
        for end in ["Cold", "Hot"] {
            assert!(height(&shapes, end).is_some(), "no {end}");
        }

        // The rows hide with a flat map asked for, and come back with their values.
        let back = click(State { ..warm }, "Flat");
        let shapes = shapes_of(State { ..back });
        for label in ROWS {
            assert_eq!(height(&shapes, label), None, "flat asked for: {label}");
        }
        assert_eq!(back.view, View::Temperature, "the planet is still shown");
        let again = click(State { ..back }, "Planet");
        assert_eq!(again.settings, warm.settings);
        let shapes = shapes_of(again);
        assert!(on_row(&shapes, "Temperature:", "37 %") && on_row(&shapes, "Tilt:", "64°"));

        // Once a flat map is on display, the app shows its biomes.
        let flat = click(
            State {
                shown: MapShape::Flat,
                ..back
            },
            "Size:",
        );
        assert_eq!(flat.view, View::Biomes);
        assert_eq!(flat.settings, before);
        let shapes = shapes_of(flat);
        assert_eq!(height(&shapes, "Temperature"), None);
        assert_eq!(height(&shapes, FREEZING_LABEL), None);
        assert!(height(&shapes, biome_label(Biome::Taiga)).is_some());
        // The other views are kept.
        let plates = click(
            State {
                view: View::Plates,
                ..State::default()
            },
            "Size:",
        );
        assert_eq!(plates.view, View::Plates);
    }

    #[test]
    fn the_planet_offers_the_date() {
        const ROW: &str = "Season:";
        let seen = |view, shown, shape| {
            let mut state = State {
                view,
                shown,
                ..State::default()
            };
            state.settings.shape = shape;
            state
        };

        // Where it changes something, whatever is asked for: on a row of its own.
        for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
            for shape in [MapShape::Flat, MapShape::Planet] {
                for (view, shown) in View::ALL
                    .into_iter()
                    .flat_map(|view| [MapShape::Flat, MapShape::Planet].map(|shown| (view, shown)))
                {
                    let mut state = seen(view, shown, shape);
                    state.settings.relief = relief;
                    let shapes = shapes_of(state);
                    let case = format!("{relief:?}, {view:?}, {shown:?} shown, {shape:?} asked");
                    let seasonal = [View::Biomes, View::Temperature].contains(&view);
                    let offered = seasonal && shown == MapShape::Planet;
                    let row = height(&shapes, ROW);
                    assert_eq!(row.is_some(), offered, "{case}");
                    for label in ["▶", "N. winter"] {
                        let on = height(&shapes, label);
                        assert_eq!(on.is_some(), offered, "{case}: {label}");
                        if let (Some(row), Some(on)) = (row, on) {
                            assert!((on - row).abs() < 4., "{case}: {label} on another row");
                        }
                    }
                    // Everything stays in the window, down to the end of the legend.
                    if offered && view == View::Temperature {
                        assert!(height(&shapes, "Freezing point").is_some(), "{case}");
                    }
                    if offered && view == View::Biomes {
                        for biome in Biome::offered(shown) {
                            let row = height(&shapes, biome_label(biome));
                            assert!(row.is_some(), "{case}: no legend for {biome:?}");
                        }
                    }
                    let texts = shapes.iter().filter(|s| matches!(s, Shape::Text(_)));
                    let bottoms = texts.map(|text| text.visual_bounding_rect().bottom());
                    let lowest = bottoms.fold(0., f32::max);
                    println!("AC-5: {case}: down to {lowest}");
                    assert!(lowest <= 680., "{case}: out of the window, {lowest}");
                }
            }
        }

        // The label follows the date.
        let planet = |date| State {
            date,
            ..seen(View::Biomes, MapShape::Planet, MapShape::Planet)
        };
        assert!(height(&shapes_of(planet(0.6)), "N. summer").is_some());

        // The slider, 100 points wide right after the button, goes from a winter to the next.
        for (share, dates) in [(0.05, 0. ..=0.1), (0.5, 0.4..=0.6), (0.95, 0.9..=1.)] {
            let moved = click_at(planet(0.3), |shapes| {
                let button = place(shapes, "▶")?;
                Some(pos2(button.x + 19. + 100. * share, button.y))
            });
            let date = moved.unwrap().date;
            println!("the slider at {share}: {date}");
            assert!(dates.contains(&date), "{date} at {share}");
        }

        // The button plays the year, then stops it: the planet stays.
        let state = planet(0.6);
        let settings = state.settings;
        let playing = click(state, "▶");
        assert!(playing.playing && !playing.regenerate && playing.settings == settings);
        assert!(!click(playing, "⏸").playing);
    }

    #[test]
    fn the_year_goes_by_where_it_shows() {
        let mut state = State {
            shown: MapShape::Planet,
            date: 0.95,
            ..State::default()
        };
        assert!(!state.play(1.) && state.date == 0.95, "it was not played");
        // A year in 20 seconds, then the next one.
        state.playing = true;
        for expected in [0.975, 0., 0.025] {
            assert!(state.play(0.5));
            let gap = (state.date - expected).abs();
            assert!(gap.min(1. - gap) < 1e-5, "{}, not {expected}", state.date);
            assert!((0. ..1.).contains(&state.date));
        }
        // It waits where nothing shows it, and goes on from there.
        let date = state.date;
        for (view, shown) in [
            (View::Elevation, MapShape::Planet),
            (View::Plates, MapShape::Planet),
            (View::Biomes, MapShape::Flat),
        ] {
            (state.view, state.shown) = (view, shown);
            assert!(!state.play(1.) && state.date == date, "{view:?}, {shown:?}");
        }
        (state.view, state.shown) = (View::Temperature, MapShape::Planet);
        assert!(state.play(1.) && state.date > date);
    }

    #[test]
    fn the_planet_offers_its_orbit() {
        const ROW: &str = "Orbit:";
        let on_row = |shapes: &[Shape], value: &str| {
            let row = height(shapes, ROW).unwrap_or_else(|| panic!("no {ROW}"));
            shapes.iter().any(|shape| match shape {
                Shape::Text(text) if text.galley.text() == value => {
                    (shape.visual_bounding_rect().center().y - row).abs() < 4.
                }
                _ => false,
            })
        };
        let planet = State {
            shown: MapShape::Planet,
            settings: MapSettings {
                shape: MapShape::Planet,
                ..State::default().settings
            },
            ..State::default()
        };
        let shapes = shapes_of(State { ..planet });
        for value in ["Distance 1.00", "Eccentricity 0.00"] {
            assert!(on_row(&shapes, value), "no {value}");
        }
        // It does not widen the panel: the row of the views is the widest.
        let right = |label: &str| {
            let text = shapes.iter().find(|shape| match shape {
                Shape::Text(text) => text.galley.text() == label,
                _ => false,
            });
            text.expect(label).visual_bounding_rect().right()
        };
        assert!(right("Eccentricity 0.00") < right("Temperature"));

        // Hidden on a flat map, it keeps its value from one shape to the other.
        let told = |state: State| {
            let shapes = shapes_of(state);
            ["Distance 1.10", "Eccentricity 0.17"].map(|value| on_row(&shapes, value))
        };
        let mut state = State::default();
        // Worked out by hand: 1 / 0.83^0.5 = 1.098.
        state.settings.sunlight = 0.83;
        state.settings.eccentricity = 0.17;
        assert_eq!(height(&shapes_of(State { ..state }), ROW), None);
        let asked = click(state, "Planet");
        let settings = asked.settings;
        assert_eq!((settings.sunlight, settings.eccentricity), (0.83, 0.17));
        assert_eq!(told(State { ..asked }), [true; 2]);
        let back = click(asked, "Flat");
        assert_eq!(height(&shapes_of(State { ..back }), ROW), None);
        let again = click(back, "Planet");
        assert!(!again.regenerate, "the planet is generated again");
        assert_eq!(told(again), [true; 2], "the values are lost");

        // Next to the other settings of the climate, and everything stays in the window.
        for relief in [ReliefSource::Tectonic, ReliefSource::Noise] {
            // Even with the display of the flat map a planet is about to replace.
            for (view, shown) in View::ALL
                .into_iter()
                .flat_map(|view| [MapShape::Flat, MapShape::Planet].map(|shown| (view, shown)))
            {
                let mut state = State {
                    view,
                    shown,
                    ..planet
                };
                state.settings.relief = relief;
                let shapes = shapes_of(state);
                let case = format!("{relief:?}, {view:?}, {shown:?}");
                let rows = [
                    "Rivers:",
                    "Plates:",
                    "Wind:",
                    "Local winds:",
                    ROW,
                    "Temperature:",
                    "Tilt:",
                ];
                let rows = rows.map(|label| height(&shapes, label).expect(label));
                let step = rows[1] - rows[0];
                for pair in rows[2..].windows(2) {
                    let gap = pair[1] - pair[0];
                    assert!((gap - step).abs() < 4., "{case}: {rows:?}");
                }
                let mut last: Vec<_> = match view.on(shown) {
                    View::Biomes => Biome::offered(shown).map(biome_label).collect(),
                    View::Plates => [true, false].map(volcano_label).to_vec(),
                    View::Temperature => vec!["Freezing point"],
                    View::Elevation => vec![],
                };
                last.push("Tilt:");
                for label in last {
                    let bottom = shapes.iter().find_map(|shape| match shape {
                        Shape::Text(text) if text.galley.text() == label => {
                            Some(shape.visual_bounding_rect().bottom())
                        }
                        _ => None,
                    });
                    let bottom = bottom.unwrap_or_else(|| panic!("{case}: no {label}"));
                    assert!(
                        bottom <= 680.,
                        "{case}: {label} out of the window, {bottom}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_distance_left_as_it_is_keeps_the_sunlight() {
        // Clicked, then left with a key, a value is read again from its two decimals.
        let left = |sunlight, shown: &str, typed: Option<&str>| {
            let mut state = State::default();
            state.settings.shape = MapShape::Planet;
            state.settings.sunlight = sunlight;
            let context = Context::default();
            let mut place_of_value = None;
            for step in 0..8 {
                let press = |pressed| egui::Event::PointerButton {
                    pos: place_of_value.unwrap(),
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::default(),
                };
                let events = match step {
                    2 => vec![egui::Event::PointerMoved(place_of_value.unwrap())],
                    3 => vec![press(true)],
                    4 => vec![press(false)],
                    6 => typed
                        .map(|text| egui::Event::Text(text.to_string()))
                        .into_iter()
                        .collect(),
                    7 => vec![egui::Event::Key {
                        key: egui::Key::Tab,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::default(),
                    }],
                    _ => vec![],
                };
                let input = RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                    events,
                    ..RawInput::default()
                };
                let output = context.run(input, |egui| {
                    show_window(egui, &mut state);
                });
                let shapes: Vec<_> = output.shapes.into_iter().map(|s| s.shape).collect();
                if step < 2 {
                    place_of_value = place(&shapes, shown);
                }
                if step == 5 {
                    assert_eq!(height(&shapes, shown), None, "{shown} is not edited");
                }
                if step == 7 && typed.is_none() {
                    assert!(height(&shapes, shown).is_some(), "{shown} is not left");
                }
            }
            state.settings.sunlight
        };
        for (sunlight, shown) in [
            (1.5, "Distance 0.82"),
            (0.83, "Distance 1.10"),
            (0.5, "Distance 1.41"),
        ] {
            assert_eq!(left(sunlight, shown, None), sunlight, "{shown}");
        }
        // Another one is taken: 1 / 1.25² = 0.64.
        let typed = left(1.5, "Distance 0.82", Some("1.25"));
        assert!((typed - 0.64).abs() < 1e-6, "{typed}");
    }

    #[test]
    fn the_temperature_view_covers_every_climate_in_its_legend() {
        let mut state = State {
            view: View::Temperature,
            shown: MapShape::Planet,
            ..State::default()
        };
        state.settings.shape = MapShape::Planet;
        let shapes = shapes_of(state);
        let mark = center_of(&shapes, "Freezing point");
        let bar = shapes.iter().filter_map(|shape| match shape {
            Shape::Rect(rect) if (4.0..40.).contains(&(mark.y - rect.rect.center().y)) => {
                Some((rect.rect, rect.fill))
            }
            _ => None,
        });
        let bar: Vec<_> = bar.filter(|(rect, _)| rect.width() < 20.).collect();
        let (first, last) = (bar[0], bar[bar.len() - 1]);
        let (left, width) = (first.0.left(), last.0.right() - first.0.left());
        // Its ends have the colors of both ends of the scale, but for half a step.
        for (temperature, (_, fill)) in [(0.1, first), (1.2, last)] {
            let expected = swatch_color(temperature_color(temperature));
            for (a, b) in fill.to_array().into_iter().zip(expected.to_array()) {
                assert!(a.abs_diff(b) <= 8, "{fill:?}, not {expected:?}");
            }
        }
        // The freezing point, at 0.64 on a scale from 0.1 to 1.2.
        let ratio = (mark.x - left) / width;
        assert!((ratio - 0.490_91).abs() < 0.005, "the mark is at {ratio}");
        assert!(mark.x > left && mark.x < left + width);
    }

    #[test]
    fn the_state_notes_the_map_on_display() {
        use math::glm::Vec2;
        let shown = |shape, sea_level| {
            let boundary = math::Boundary::from_top_left(Vec2::new(-32., 32.), 64., 64.);
            let settings = MapSettings {
                shape,
                sea_level,
                ..MapSettings::default()
            };
            let mut state = State::default();
            state.show(&math::map::new_map(boundary, settings));
            (state.shown, state.currents)
        };
        // Currents on a planet with an ocean alone.
        assert_eq!(shown(MapShape::Planet, 0.5), (MapShape::Planet, true));
        assert_eq!(shown(MapShape::Planet, 0.), (MapShape::Planet, false));
        assert_eq!(shown(MapShape::Flat, 0.5), (MapShape::Flat, false));
    }

    #[test]
    fn the_legend_tells_the_currents() {
        const LABEL: &str = "Currents";
        let seen = |view, shown, currents| {
            let mut state = State {
                view,
                shown,
                currents,
                ..State::default()
            };
            state.settings.shape = shown;
            shapes_of(state)
        };
        let shown = |view, shown| seen(view, shown, shown == MapShape::Planet);
        // Only along with their arrows: a flat map has neither, nor a planet without ocean.
        for view in View::ALL {
            assert_eq!(height(&shown(view, MapShape::Flat), LABEL), None);
            assert_eq!(height(&seen(view, MapShape::Planet, false), LABEL), None);
            let told = height(&shown(view, MapShape::Planet), LABEL).is_some();
            assert_eq!(told, view == View::Temperature, "{view:?}");
        }

        // On the row of the freezing point, beside it, in the smallest window.
        let shapes = shown(View::Temperature, MapShape::Planet);
        let [label, freezing] = [LABEL, "Freezing point"].map(|label| {
            let mut texts = shapes.iter().filter(|shape| match shape {
                Shape::Text(text) => text.galley.text() == label,
                _ => false,
            });
            texts.next().expect(label).visual_bounding_rect()
        });
        assert!((label.center().y - freezing.center().y).abs() < 2.);
        assert!(
            label.right() + 4. < freezing.left(),
            "{label:?}, {freezing:?}"
        );
        assert!(label.bottom() < 680., "out of the window: {label:?}");
        // One of the arrows of the globe before it: dark over white.
        let heads = shapes.iter().filter_map(|shape| match shape {
            Shape::Path(path) if path.closed => Some((shape.visual_bounding_rect(), path.fill)),
            _ => None,
        });
        let heads = heads.filter(|(head, _)| (head.center().y - label.center().y).abs() < 4.);
        let heads: Vec<_> = heads.collect();
        let colors: Vec<_> = heads.iter().map(|(_, color)| *color).collect();
        assert_eq!(colors, [Color32::WHITE, swatch_color(globe::DARK)]);
        for (head, _) in heads {
            assert!(head.left() > 0. && head.right() < label.left(), "{head:?}");
        }
    }

    #[test]
    fn the_planet_offers_its_climate_from_one_end_to_the_other() {
        /// Drags the slider on the left of a value by some points, to the end of it: that of the
        /// orbit has none, and is dragged itself.
        fn drag(mut state: State, value: &str, by: f32) -> State {
            let context = Context::default();
            let mut slider = None;
            for step in 0..7 {
                let mut input = RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(1280., 680.))),
                    ..RawInput::default()
                };
                if let (Some(start), 2..) = (slider, step) {
                    let to = start + vec2(if step < 4 { 0. } else { by }, 0.);
                    input.events.push(egui::Event::PointerMoved(to));
                    if step == 3 || step == 6 {
                        input.events.push(egui::Event::PointerButton {
                            pos: to,
                            button: egui::PointerButton::Primary,
                            pressed: step == 3,
                            modifiers: egui::Modifiers::default(),
                        });
                    }
                }
                let output = context.run(input, |egui| {
                    show_window(egui, &mut state);
                });
                if step < 2 {
                    // The rail is on the left of its value.
                    slider = output.shapes.iter().find_map(|s| match &s.shape {
                        Shape::Text(text) if text.galley.text() == value => {
                            let text = s.shape.visual_bounding_rect();
                            Some(match value.contains(char::is_alphabetic) {
                                true => text.center(),
                                false => text.left_center() - vec2(40., 0.),
                            })
                        }
                        _ => None,
                    });
                }
            }
            assert!(slider.is_some(), "no {value}");
            state
        }

        let mut state = State {
            shown: MapShape::Planet,
            ..State::default()
        };
        state.settings.shape = MapShape::Planet;
        state.settings.temperature = 0.37;
        state.settings.tilt = 64.;
        let before = state.settings;
        for (by, temperature, tilt) in [(-900., 0., 0.), (900., 1., 90.)] {
            let after = drag(State { ..state }, "37 %", by);
            let expected = MapSettings {
                temperature,
                ..before
            };
            assert_eq!(after.settings, expected);
            let after = drag(State { ..state }, "64°", by);
            assert_eq!(after.settings, MapSettings { tilt, ..before });
            let told = shapes_of(State { ..after });
            assert!(
                height(&told, &format!("{tilt}°")).is_some(),
                "{tilt}° is not told"
            );
            // As for the other settings, the map waits for the button.
            assert!(!after.regenerate, "the planet is generated again");
        }
        // The orbit is dragged by its values: the closer to the star, the more light.
        state.settings.sunlight = 0.83;
        state.settings.eccentricity = 0.17;
        let before = state.settings;
        for (by, sunlight, eccentricity, told) in [
            (-900., 1.5, 0., ["Distance 0.82", "Eccentricity 0.00"]),
            (900., 0.5, 0.3, ["Distance 1.41", "Eccentricity 0.30"]),
        ] {
            let by_distance = drag(State { ..state }, "Distance 1.10", by);
            let actual = by_distance.settings.sunlight;
            assert!((actual - sunlight).abs() < 1e-6, "{actual}");
            assert!(SUNLIGHTS.contains(&actual), "{actual}");
            let expected = MapSettings {
                sunlight: actual,
                ..before
            };
            assert_eq!(by_distance.settings, expected);
            let by_eccentricity = drag(State { ..state }, "Eccentricity 0.17", by);
            let expected = MapSettings {
                eccentricity,
                ..before
            };
            assert_eq!(by_eccentricity.settings, expected);
            for (after, told) in [by_distance, by_eccentricity].into_iter().zip(told) {
                assert!(!after.regenerate, "the planet is generated again");
                let shapes = shapes_of(after);
                let [row, value] = ["Orbit:", told].map(|label| height(&shapes, label));
                let gap = row.expect("no Orbit:") - value.expect(told);
                assert!(gap.abs() < 4., "{told} on another row");
            }
        }
    }

    #[test]
    fn the_plates_show_on_the_globe_from_the_settings() {
        /// Rows of the plates on a planet, in their order.
        const ROWS: [&str; 4] = ["Relief:", "Iterations:", "Epochs:", "Erosion:"];
        // The planet of the app: raised by its plates as soon as it is asked for.
        let mut state = State {
            view: View::Plates,
            ..State::default()
        };
        assert_eq!(state.settings.relief, ReliefSource::Tectonic);
        state.settings.shape = MapShape::Planet;
        state.settings.erosion = 1.7;
        state.shown = MapShape::Planet;

        let planet = shapes_of(State { ..state });
        let rows = ROWS.map(|label| {
            height(&planet, label).unwrap_or_else(|| panic!("planet with plates: no {label}"))
        });
        let size = height(&planet, "Size:").expect("no Size:");
        let sea = height(&planet, "Sea level:").expect("no Sea level:");
        assert!(size < rows[0] && rows[3] < sea, "{size}, {rows:?}, {sea}");
        assert!(rows.windows(2).all(|pair| pair[0] < pair[1]), "{rows:?}");
        for choice in ["Tectonic", "Noise"] {
            let row = height(&planet, choice).unwrap_or_else(|| panic!("no {choice}"));
            assert!((row - rows[0]).abs() < 4., "{choice} is not a relief");
        }
        let erosion = height(&planet, "170 %").expect("the erosion is not told");
        assert!((erosion - rows[3]).abs() < 4., "170 % is on another row");
        // The plates raise volcanoes on a planet too: their rows follow, in their order.
        let tectonic_only = ["Volcanoes:", "Hotspots:"];
        let volcanoes = tectonic_only.map(|label| {
            height(&planet, label).unwrap_or_else(|| panic!("planet with plates: no {label}"))
        });
        assert!(
            rows[3] < volcanoes[0] && volcanoes[0] < volcanoes[1] && volcanoes[1] < sea,
            "{rows:?}, {volcanoes:?}, {sea}"
        );
        let share = height(&planet, "50 %").expect("the share of volcanoes is not told");
        assert!((share - volcanoes[0]).abs() < 4., "50 % is on another row");
        // Nothing of what only a flat map uses.
        let flat_only = ["Distance:", "Reshaping:"];
        for label in flat_only.into_iter().chain(["Wind to:", "Display:"]) {
            assert_eq!(height(&planet, label), None, "planet with plates: {label}");
        }
        // The legend of the boundaries tells what the globe shows.
        for kind in BoundaryKind::ALL {
            let label = boundary_label(kind);
            assert!(height(&planet, label).is_some(), "no legend for {kind:?}");
        }

        // So does the legend of the volcanoes, on a planet as on a flat map.
        let flat_shown = shapes_of(State {
            shown: MapShape::Flat,
            ..state
        });
        for label in [true, false].map(volcano_label) {
            assert!(height(&planet, label).is_some(), "planet: no {label}");
            assert!(height(&flat_shown, label).is_some(), "flat: no {label}");
        }

        // The noise still raises a planet, without the settings of the plates.
        let noise = click(State { ..state }, "Noise");
        assert_eq!(noise.settings.relief, ReliefSource::Noise);
        assert_eq!(noise.settings.relief, ReliefSource::Noise);
        assert!(!noise.regenerate, "the planet is generated again");
        let shapes = shapes_of(State { ..noise });
        assert!(height(&shapes, "Relief:").is_some(), "noise: no Relief:");
        let hidden = ROWS[1..].iter().copied().chain(tectonic_only);
        for label in hidden.chain(flat_only) {
            assert_eq!(height(&shapes, label), None, "planet from noise: {label}");
        }
        let back = click(noise, "Tectonic");
        assert_eq!(back.settings, state.settings);

        // A flat map keeps its volcanoes.
        let flat = click(State { ..state }, "Flat");
        let shapes = shapes_of(State {
            shown: MapShape::Flat,
            ..flat
        });
        for label in ROWS.into_iter().chain(["Volcanoes:", "Hotspots:"]) {
            assert!(height(&shapes, label).is_some(), "flat: no {label}");
        }
    }

    #[test]
    fn the_legend_of_the_plates_tells_the_volcanoes() {
        let [plates, biomes, elevation] = [View::Plates, View::Biomes, View::Elevation].map(shapes);
        assert_ne!(volcano_label(true), volcano_label(false));
        for active in [true, false] {
            let label = volcano_label(active);
            let row = height(&plates, label);
            let row = row.unwrap_or_else(|| panic!("no legend for {label}"));
            assert!((0.0..680.).contains(&row), "{label} is out of the window");
            // The same disc as on the map, on the same row.
            let [r, g, b] = volcano_color(active).map(|channel| (255. * channel).round() as u8);
            let mark = plates.iter().any(|shape| match shape {
                Shape::Circle(disc) => {
                    disc.fill == Color32::from_rgb(r, g, b)
                        && (shape.visual_bounding_rect().center().y - row).abs() < 5.
                }
                _ => false,
            });
            assert!(mark, "no mark for {label}");
            for other in [&biomes, &elevation] {
                assert_eq!(height(other, label), None);
            }
        }
    }

    #[test]
    fn a_share_is_typed_as_a_percentage() {
        for text in ["40", "40%", " 40 % "] {
            assert_eq!(parse_percentage(text), Some(0.4), "{text:?}");
        }
        assert_eq!(parse_percentage("many"), None);
    }

    /// Shapes of the compass alone, in a free area of 600 points.
    fn compass(heading: f32, drawn: MapSettings, next: MapSettings) -> Vec<Shape> {
        let free = Rect::from_min_size(pos2(300., 20.), vec2(600., 600.));
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(900., 620.))),
            ..RawInput::default()
        };
        let context = Context::default();
        let output = context.run(input, |egui| {
            show_compass(egui, free, heading, &drawn, &next)
        });
        output.shapes.into_iter().map(|s| s.shape).collect()
    }

    fn center_of(shapes: &[Shape], label: &str) -> egui::Pos2 {
        let found = shapes.iter().find_map(|shape| match shape {
            Shape::Text(text) if text.galley.text() == label => {
                Some(shape.visual_bounding_rect().center())
            }
            _ => None,
        });
        found.unwrap_or_else(|| panic!("no {label}"))
    }

    /// Tips of the arrows of a compass: the end of the first segment of each.
    fn arrows(shapes: &[Shape]) -> Vec<(egui::Pos2, Color32)> {
        let thick = shapes.iter().filter_map(|shape| match shape {
            Shape::LineSegment { points, stroke } if stroke.width == 2.5 => {
                Some((points[1], stroke.color))
            }
            _ => None,
        });
        // A shaft, then both sides of the head, which start from the tip.
        thick.step_by(3).collect()
    }

    #[test]
    fn compass_directions_follow_the_map_and_the_gaze() {
        let close = |actual: egui::Vec2, x: f32, y: f32| {
            assert!(
                (actual - vec2(x, y)).length() < 1e-5,
                "{actual:?}, not ({x}, {y})"
            );
        };
        // From above, the north is up and the east on the right.
        close(compass_direction(90., 0.), 0., -1.);
        close(compass_direction(0., 0.), 1., 0.);
        close(compass_direction(180., 0.), -1., 0.);
        close(compass_direction(270., 0.), 0., 1.);
        // Looking east, the east is up and the north on the left.
        let east = std::f32::consts::FRAC_PI_2;
        close(compass_direction(0., east), 0., -1.);
        close(compass_direction(90., east), -1., 0.);
    }

    #[test]
    fn the_compass_tells_the_cardinals_and_the_wind() {
        let wind = |wind, wind_angle| MapSettings {
            wind,
            wind_angle,
            ..MapSettings::default()
        };
        let center = pos2(900. - 56., 20. + 56.);
        let shapes = compass(0., wind(0.7, 0.), wind(0.7, 0.));
        for (cardinal, x, y) in [
            ("N", 0., -41.),
            ("E", 41., 0.),
            ("S", 0., 41.),
            ("W", -41., 0.),
        ] {
            let offset = center_of(&shapes, cardinal) - center;
            assert!(
                (offset - vec2(x, y)).length() < 3.,
                "{cardinal}: {offset:?}"
            );
        }
        // The arrow points where the wind blows to: the east, then the north-west.
        let tips = arrows(&shapes);
        assert_eq!(tips.len(), 1, "{tips:?}");
        assert!(
            (tips[0].0 - center - vec2(22., 0.)).length() < 1e-3,
            "{tips:?}"
        );
        let tips = arrows(&compass(0., wind(0.7, 135.), wind(0.7, 135.)));
        let side = 22. * std::f32::consts::FRAC_1_SQRT_2;
        assert!(
            (tips[0].0 - center - vec2(-side, -side)).length() < 1e-3,
            "{tips:?}"
        );

        // The compass turns with the gaze: looking east, the north is on the left.
        let turned = compass(std::f32::consts::FRAC_PI_2, wind(0.7, 0.), wind(0.7, 0.));
        let offset = center_of(&turned, "N") - center;
        assert!((offset - vec2(-41., 0.)).length() < 3., "{offset:?}");
        assert!((arrows(&turned)[0].0 - center - vec2(0., -22.)).length() < 1e-3);
    }

    #[test]
    fn the_compass_tells_the_wind_of_the_map_from_the_next_one() {
        let wind = |wind, wind_angle| MapSettings {
            wind,
            wind_angle,
            ..MapSettings::default()
        };
        // No wind, no arrow, whatever the angle.
        assert!(arrows(&compass(0., wind(0., 0.), wind(0., 90.))).is_empty());
        // A faint arrow for the next map, under that of the map.
        let tips = arrows(&compass(0., wind(0.7, 0.), wind(0.7, 90.)));
        assert_eq!(tips.len(), 2, "{tips:?}");
        assert!(tips[0].1.a() < tips[1].1.a(), "{tips:?}");
        assert!(
            tips[0].0.y < tips[1].0.y,
            "the faint arrow is not that of the north"
        );
        // Another share of the same wind moves no arrow.
        assert_eq!(arrows(&compass(0., wind(0.7, 0.), wind(0.2, 0.))).len(), 1);
        // A wind to come on a map without one, then the other way round.
        let tips = arrows(&compass(0., wind(0., 0.), wind(0.5, 0.)));
        assert!(tips.len() == 1 && tips[0].1.a() < 255, "{tips:?}");
        let tips = arrows(&compass(0., wind(0.5, 0.), wind(0., 0.)));
        assert!(tips.len() == 1 && tips[0].1.a() == 255, "{tips:?}");
    }

    #[test]
    fn outlines_only_show_on_cells_large_enough() {
        // The whole map of 64 units in about 1000 pixels, then at the closest zoom.
        let (whole, closest) = (1000. / 64., 38.6);
        for (size, fits, zoomed) in [
            (64, true, true),
            (192, true, true),
            (256, false, true),
            (384, false, true),
            (512, false, true),
        ] {
            let cell_side = 64. / size as f32;
            assert_eq!(outlines_fit(cell_side, whole), fits, "size {size}");
            assert_eq!(
                outlines_fit(cell_side, closest),
                zoomed,
                "size {size}, zoomed"
            );
        }
        assert!(outlines_fit(1., SMALLEST_OUTLINED_CELL));
        assert!(!outlines_fit(1., SMALLEST_OUTLINED_CELL - 0.01));
    }

    #[test]
    fn the_compass_needs_room() {
        let context = Context::default();
        let settings = MapSettings::default();
        let output = context.run(RawInput::default(), |egui| {
            let narrow = Rect::from_min_size(pos2(0., 0.), vec2(100., 400.));
            show_compass(egui, narrow, 0., &settings, &settings);
        });
        assert!(output.shapes.is_empty());
    }
}
