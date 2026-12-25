//! OpenGL pipelines of the map: its filled regions, its outlines and its sites.

use glium::glutin::surface::{ResizeableSurface, SurfaceTypeTrait};
use glium::index::{IndicesSource, NoIndices, PrimitiveType};
use glium::{
    Display, DrawError, DrawParameters, Frame, IndexBuffer, Program, Surface, VertexBuffer,
};

use crate::mesh::IndexedMesh;
use crate::{UniformStorage, VertexColor};

/// Vertices on the graphics card, with the indices of the shapes drawn from them when
/// they share their vertices.
struct Buffers {
    vertexes: VertexBuffer<VertexColor>,
    indexes: Option<IndexBuffer<u32>>,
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

    /// Replaces the vertices, each one drawn once, in order.
    fn update(
        &mut self,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
        vertices: &[VertexColor],
    ) {
        self.vertexes =
            VertexBuffer::new(display, vertices).expect("failed to build a vertex buffer");
        self.indexes = None;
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

    fn draw(
        &self,
        frame: &mut Frame,
        uniforms: &UniformStorage,
        draw_parameters: &DrawParameters<'_>,
    ) -> Result<(), DrawError> {
        let indexes: IndicesSource = match &self.indexes {
            Some(indexes) => indexes.into(),
            None => NoIndices(self.primitive).into(),
        };
        frame.draw(
            &self.vertexes,
            indexes,
            &self.program,
            uniforms,
            draw_parameters,
        )
    }
}

/// Draws one point per site.
pub struct SitePipeline(Buffers);

impl SitePipeline {
    /// Builds the pipeline of the `sites: &[VertexColor]`, one point each.
    pub fn new(
        sites: &[VertexColor],
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
    ) -> Self {
        let vertex_src = include_str!("../resources/shaders/voronoi_site.vs.glsl");
        let frag_src = include_str!("../resources/shaders/voronoi_site.fs.glsl");
        let mut pipeline = Self(Buffers::new(
            display,
            PrimitiveType::Points,
            vertex_src,
            frag_src,
        ));
        pipeline.update_vertexes(display, sites);
        pipeline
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
    /// Builds the pipeline of the `wires: &IndexedMesh`, two indices per line.
    pub fn new(
        wires: &IndexedMesh,
        display: &Display<impl SurfaceTypeTrait + ResizeableSurface>,
    ) -> Self {
        let vertex_src = include_str!("../resources/shaders/voronoi_wire.vs.glsl");
        let frag_src = include_str!("../resources/shaders/voronoi_wire.fs.glsl");
        let mut pipeline = Self(Buffers::new(
            display,
            PrimitiveType::LinesList,
            vertex_src,
            frag_src,
        ));
        pipeline.update_vertexes(display, wires);
        pipeline
    }

    /// Replaces the lines by those of `data: &IndexedMesh`.
    pub fn update_vertexes(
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

    /// Replaces the triangles by those of `data: &[VertexColor]`, three vertices each.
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
