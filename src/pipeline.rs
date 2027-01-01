//! OpenGL pipelines of the map: its filled regions, those of a planet over the year, its
//! outlines, its sites and its winds.

use glium::glutin::surface::{ResizeableSurface, SurfaceTypeTrait};
use glium::index::{IndicesSource, NoIndices, PrimitiveType};
use glium::texture::{MipmapsOption, Texture1d, UncompressedFloatFormat};
use glium::uniforms::{SamplerBehavior, SamplerWrapFunction, UniformValue};
use glium::{
    Display, DrawError, DrawParameters, Frame, IndexBuffer, Program, Surface, VertexBuffer,
};
use math::climate::{sun_of, FREEZING, MELTING, TEMPERATURE_SCALE};
use math::glm::Vec3;
use math::map::MapShape;
use math::sphere::PLANET_RADIUS;
use math::wind::PlanetWinds;

use crate::globe;
use crate::mesh::{IndexedMesh, MapColors, MapMesh, WindMesh};
use crate::view::{temperature_gradient, View};
use crate::{UniformStorage, VertexBank, VertexColor, VertexSeason, VertexWind};

/// Vertices on the graphics card, with the indices of the shapes drawn from them when
/// they share their vertices.
struct Buffers {
    vertexes: VertexBuffer<VertexColor>,
    /// `None` when every vertex is drawn once, in order.
    indexes: Option<IndexBuffer<u32>>,
    /// Shape drawn from the vertices: points, lines or triangles.
    primitive: PrimitiveType,
    program: Program,
}

impl Buffers {
    /// Compiles the shaders of a pipeline drawing a `PrimitiveType`, without any vertex.
    fn new(
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        primitive: PrimitiveType,
        vertex_src: &str,
        frag_src: &str,
    ) -> Self {
        Self {
            vertexes: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            indexes: None,
            primitive,
            program: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
        }
    }

    /// Replaces the vertices, and keeps the indices of the shapes drawn from them.
    fn update(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        vertices: &[VertexColor],
    ) {
        self.vertexes =
            VertexBuffer::new(display, vertices).expect("failed to build a vertex buffer");
    }

    /// Replaces the vertices by those of an `IndexedMesh`, drawn in the order of its indices.
    fn update_indexed(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        mesh: &IndexedMesh,
    ) {
        self.update(display, &mesh.vertices);
        let indexes = IndexBuffer::new(display, self.primitive, &mesh.indices);
        self.indexes = Some(indexes.expect("failed to build an index buffer"));
    }

    /// Which vertices the shapes are drawn from, in order.
    fn indices(&self) -> IndicesSource<'_> {
        match &self.indexes {
            Some(indexes) => indexes.into(),
            None => NoIndices(self.primitive).into(),
        }
    }

    /// Draws the shapes on a `Frame`.
    fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        frame.draw(
            &self.vertexes,
            self.indices(),
            &self.program,
            uniforms,
            draw_parameters,
        )
    }
}

/// Draws one point per site.
pub struct SitePipeline(Buffers);

impl SitePipeline {
    /// Builds the pipeline of the sites, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/voronoi_site.vs.glsl");
        let frag_src = include_str!("../resources/shaders/voronoi_site.fs.glsl");
        Self(Buffers::new(
            display,
            PrimitiveType::Points,
            vertex_src,
            frag_src,
        ))
    }

    /// Replaces the sites by `data: &[VertexColor]`.
    pub fn update_vertexes(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &[VertexColor],
    ) {
        self.0.update(display, data);
    }

    /// Draws the sites on a `Frame`.
    pub fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        self.0.draw(frame, uniforms, draw_parameters)
    }
}

/// Draws lines between vertices they share.
pub struct WirePipeline(Buffers);

impl WirePipeline {
    /// Builds the pipeline of the lines, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/voronoi_wire.vs.glsl");
        let frag_src = include_str!("../resources/shaders/voronoi_wire.fs.glsl");
        Self(Buffers::new(
            display,
            PrimitiveType::LinesList,
            vertex_src,
            frag_src,
        ))
    }

    /// Replaces the lines by those of `data: &IndexedMesh`, two indices each.
    pub fn update_indexed(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &IndexedMesh,
    ) {
        self.0.update_indexed(display, data);
    }

    /// Draws the lines on a `Frame`.
    pub fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        self.0.draw(frame, uniforms, draw_parameters)
    }
}

/// Draws filled triangles, whether they share their vertices or not.
pub struct RegionPipeline(Buffers);

impl RegionPipeline {
    /// Builds the pipeline of filled triangles, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/map.vs.glsl");
        let frag_src = include_str!("../resources/shaders/map.fs.glsl");
        Self(Buffers::new(
            display,
            PrimitiveType::TrianglesList,
            vertex_src,
            frag_src,
        ))
    }

    /// Replaces the vertices by `data: &[VertexColor]`: three per triangle, or as many
    /// as before when the triangles were given by `update_indexed`, whose indices stay.
    pub fn update_vertexes(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &[VertexColor],
    ) {
        self.0.update(display, data);
    }

    /// Replaces the triangles by those of `data: &IndexedMesh`, three indices each.
    pub fn update_indexed(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &IndexedMesh,
    ) {
        self.0.update_indexed(display, data);
    }

    /// Draws the triangles on a `Frame`.
    pub fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        self.0.draw(frame, uniforms, draw_parameters)
    }
}

/// Draws the ground of a planet at a date of the year, in the views the seasons change: the
/// graphics card works out its colors, so that another date sends it nothing else.
pub struct SeasonPipeline {
    /// What each vertex of the ground follows over the year, in the same order.
    vertexes: VertexBuffer<VertexSeason>,
    /// Colors of `TEMPERATURE_SCALE`, from its start to its end.
    gradient: Texture1d,
    program: Program,
}

impl SeasonPipeline {
    /// Builds the pipeline of the seasons, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/season.vs.glsl");
        let frag_src = include_str!("../resources/shaders/season.fs.glsl");
        let colors = temperature_gradient()
            .into_iter()
            .map(|[r, g, b]| (r, g, b));
        let gradient = Texture1d::with_format(
            display,
            colors.collect::<Vec<_>>(),
            UncompressedFloatFormat::F32F32F32,
            MipmapsOption::NoMipmap,
        );
        Self {
            vertexes: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            gradient: gradient.expect("failed to build the gradient of the temperatures"),
            program: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
        }
    }

    /// Replaces what the ground follows by `data: &[VertexSeason]`, one per vertex.
    pub fn update_vertexes(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &[VertexSeason],
    ) {
        self.vertexes = VertexBuffer::new(display, data).expect("failed to build a vertex buffer");
    }

    /// Draws the triangles of the `ground: &RegionPipeline` of a planet on a `Frame`, in the
    /// colors of a `View` at a `date: f32` of the year, see `math::climate::sun_of`.
    /// The ground must come from the same `MapMesh`: both have as many vertices.
    pub fn draw(
        &self,
        ground: &RegionPipeline,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        // Without this, the graphics card would read past the shorter one.
        assert_eq!(ground.0.vertexes.len(), self.vertexes.len());
        let vertexes = (&ground.0.vertexes, &self.vertexes);
        let uniforms = self.uniforms((view, date), uniforms);
        frame.draw(
            vertexes,
            ground.0.indices(),
            &self.program,
            &uniforms,
            draw_parameters,
        )
    }

    /// Draws the first triangles of the `layers: &RegionPipeline`, one per three vertices of this
    /// pipeline, on a `Frame`, in the colors of the biomes at a `date: f32` of the year.
    pub fn draw_first(
        &self,
        layers: &RegionPipeline,
        date: f32,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        let Some(first) = layers.0.vertexes.slice(0..self.vertexes.len()) else {
            panic!("fewer layers than what follows the seasons");
        };
        let uniforms = self.uniforms((View::Biomes, date), uniforms);
        frame.draw(
            (first, &self.vertexes),
            layers.0.indices(),
            &self.program,
            &uniforms,
            draw_parameters,
        )
    }

    /// The `uniforms`, with those of a `View` at a `date: f32` of the year.
    fn uniforms<'a>(
        &'a self,
        (view, date): (View, f32),
        uniforms: &UniformStorage<'a>,
    ) -> UniformStorage<'a> {
        let clamped = SamplerBehavior {
            wrap_function: (
                SamplerWrapFunction::Clamp,
                SamplerWrapFunction::Clamp,
                SamplerWrapFunction::Clamp,
            ),
            ..SamplerBehavior::default()
        };
        let scale = [*TEMPERATURE_SCALE.start(), *TEMPERATURE_SCALE.end()];
        let mut uniforms = uniforms.clone();
        uniforms.add("sun", UniformValue::Vec2(sun_of(date)));
        uniforms.add("freezing", UniformValue::Float(FREEZING));
        uniforms.add("melting", UniformValue::Float(MELTING));
        uniforms.add("scale", UniformValue::Vec2(scale));
        uniforms.add(
            "temperatures",
            UniformValue::Bool(view == View::Temperature),
        );
        uniforms.add(
            "gradient",
            UniformValue::Texture1d(&self.gradient, Some(clamped)),
        );
        uniforms
    }
}

/// Trial: draws the rivers of a planet at a date of the year, whose width may change.
pub struct RiverPipeline {
    seasons: SeasonPipeline,
    banks: VertexBuffer<VertexBank>,
    wide: Program,
    /// Whether the width changes.
    pub moving: bool,
}

impl RiverPipeline {
    /// Builds the pipeline of the rivers, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/river.vs.glsl");
        let frag_src = include_str!("../resources/shaders/season.fs.glsl");
        Self {
            seasons: SeasonPipeline::new(display),
            banks: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            wide: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
            moving: false,
        }
    }

    /// Replaces what the rivers follow, one of each per vertex.
    pub fn update(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        seasons: &[VertexSeason],
        banks: &[VertexBank],
    ) {
        self.seasons.update_vertexes(display, seasons);
        self.banks = VertexBuffer::new(display, banks).expect("failed to build a vertex buffer");
    }

    /// Draws the rivers, the first triangles of the `layers: &RegionPipeline`, on a `Frame`, in
    /// the colors of the biomes at a `date: f32` of the year.
    pub fn draw(
        &self,
        layers: &RegionPipeline,
        date: f32,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        if !self.moving {
            let seasons = &self.seasons;
            return seasons.draw_first(layers, date, frame, uniforms, draw_parameters);
        }
        let Some(first) = layers.0.vertexes.slice(0..self.banks.len()) else {
            panic!("fewer layers than what follows the seasons");
        };
        frame.draw(
            (first, &self.seasons.vertexes, &self.banks),
            layers.0.indices(),
            &self.wide,
            &self.seasons.uniforms((View::Biomes, date), uniforms),
            draw_parameters,
        )
    }
}

/// Draws the arrows of the wind of a planet at a date of the year, on the ground around their
/// places: another date only sends the wind each of them shows.
pub struct WindPipeline {
    vertexes: VertexBuffer<VertexWind>,
    indexes: IndexBuffer<u32>,
    winds: PlanetWinds,
    places: Vec<Vec3>,
    program: Program,
}

impl WindPipeline {
    /// Builds the pipeline of the wind, without any arrow yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        let vertex_src = include_str!("../resources/shaders/wind.vs.glsl");
        let frag_src = include_str!("../resources/shaders/wind.fs.glsl");
        Self {
            vertexes: VertexBuffer::empty(display, 0).expect("failed to build a vertex buffer"),
            indexes: IndexBuffer::empty(display, PrimitiveType::TrianglesList, 0)
                .expect("failed to build an index buffer"),
            winds: PlanetWinds::default(),
            places: vec![],
            program: Program::from_source(display, vertex_src, frag_src, None).unwrap(),
        }
    }

    /// Replaces the arrows by those of `data: &WindMesh`.
    pub fn update(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        data: &WindMesh,
    ) {
        let indexes = IndexBuffer::new(display, PrimitiveType::TrianglesList, &data.indices);
        self.vertexes =
            VertexBuffer::new(display, &data.vertices).expect("failed to build a vertex buffer");
        self.indexes = indexes.expect("failed to build an index buffer");
        self.winds = data.winds.clone();
        self.places = data.places.clone();
    }

    /// Draws the arrows of a planet on a `Frame`: those of a `date: f32` of the year in a `View`
    /// that follows the seasons, else those of the wind of the year, as the ground.
    pub fn draw(
        &self,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        if self.places.is_empty() {
            return Ok(());
        }
        let sun = view
            .follows_seasons(MapShape::Planet)
            .then(|| sun_of(date)[0]);
        let shown = self.places.iter().map(|&place| match sun {
            Some(sun) => self.winds.shown(place, sun),
            None => self.winds.at(place),
        });
        // The places, then what the arrow of each one shows.
        let texels = self.places.iter().copied().chain(shown);
        let arrows = Texture1d::with_format(
            self.vertexes.get_context(),
            texels.map(|v| (v.x, v.y, v.z)).collect::<Vec<_>>(),
            UncompressedFloatFormat::F32F32F32,
            MipmapsOption::NoMipmap,
        );
        let arrows = arrows.expect("failed to build the arrows of the wind");
        let mut uniforms = uniforms.clone();
        uniforms.add("arrows", UniformValue::Texture1d(&arrows, None));
        uniforms.add("dark", UniformValue::Vec3(globe::DARK));
        for (name, size) in [
            ("radius", PLANET_RADIUS),
            ("whole", globe::LENGTH),
            ("head", globe::HEAD),
            ("half_shaft", globe::HALF_SHAFT),
            ("half_head", globe::HALF_HEAD),
            ("margin", globe::MARGIN),
            ("point", globe::point()),
        ] {
            uniforms.add(name, UniformValue::Float(size));
        }
        frame.draw(
            &self.vertexes,
            &self.indexes,
            &self.program,
            &uniforms,
            draw_parameters,
        )
    }
}

/// The pipelines drawing a map: what a `MapMesh` is sent to.
pub struct MapPipelines {
    pub ground: RegionPipeline,
    pub seasons: SeasonPipeline,
    pub layers: RegionPipeline,
    /// What the rivers follow over the year: they are the first layers.
    pub rivers: RiverPipeline,
    pub sites: SitePipeline,
    pub outlines: WirePipeline,
    pub winds: WindPipeline,
}

impl MapPipelines {
    /// Builds the pipelines of a map, without any vertex yet.
    pub fn new(display: &Display<impl SurfaceTypeTrait + ResizeableSurface>) -> Self {
        Self {
            ground: RegionPipeline::new(display),
            seasons: SeasonPipeline::new(display),
            layers: RegionPipeline::new(display),
            rivers: RiverPipeline::new(display),
            sites: SitePipeline::new(display),
            outlines: WirePipeline::new(display),
            winds: WindPipeline::new(display),
        }
    }

    /// Sends a whole `MapMesh` to the graphics card.
    pub fn upload(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        mesh: &MapMesh,
    ) {
        self.ground.update_indexed(display, &mesh.ground);
        self.layers.update_vertexes(display, &mesh.layers);
        self.sites.update_vertexes(display, &mesh.sites);
        self.outlines.update_indexed(display, &mesh.outlines);
        self.winds.update(display, &mesh.winds);
        self.seasons.update_vertexes(display, &mesh.seasons);
        self.rivers.update(display, &mesh.rivers, &mesh.banks);
    }

    /// Sends what another view changes in the `MapMesh` already there: the rest stays
    /// on the graphics card.
    pub fn upload_colors(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        colors: &MapColors,
    ) {
        self.ground.update_vertexes(display, &colors.ground);
        self.layers.update_vertexes(display, &colors.layers);
    }

    /// Draws the ground of a map of a given `MapShape` on a `Frame`: in the colors of a `date:
    /// f32` of the year where the seasons change the `View` it was built for, else as it is.
    pub fn draw_ground(
        &self,
        shape: MapShape,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        match view.follows_seasons(shape) {
            true => {
                let seen = (view, date);
                self.seasons
                    .draw(&self.ground, seen, frame, uniforms, draw_parameters)
            }
            false => self.ground.draw(frame, uniforms, draw_parameters),
        }
    }

    /// Draws the layers of a map on a `Frame`, like `draw_ground`: the rivers of a planet follow
    /// the seasons in the view of the biomes.
    pub fn draw_layers(
        &self,
        shape: MapShape,
        (view, date): (View, f32),
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        match view == View::Biomes && view.follows_seasons(shape) {
            true => {
                let layers = &self.layers;
                self.rivers
                    .draw(layers, date, frame, uniforms, draw_parameters)
            }
            false => self.layers.draw(frame, uniforms, draw_parameters),
        }
    }
}
