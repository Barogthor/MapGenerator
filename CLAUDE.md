# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

```bash
# Building and running
cargo build              # Build in debug mode
cargo run                # Run the game
cargo check              # Fast compilation check

# Code quality
cargo clippy             # Run linter
cargo fmt                # Format code
cargo test --workspace   # Run tests of all crates
cargo run --release --example measure -- 512   # Time the generation and the display of a size: [size] [flat|planet|both] [passes]

# Devs builds
cargo build              # Build for fast iteration
cargo run                # Run dev version

# Release builds
cargo build --release    # Optimized build
cargo run --release      # Run optimized version
```


# Coding Standards & AI instructions

## Coding style
- Your most important job is to manage your own context. Always read any relevant files BEFORE planning changes.
- When updating documentation, keep updates concise and on point to prevent bloat.
- Write code following KISS, YAGNI, and DRY principles.
- When in doubt follow proven best practices for implementation.
- Commit at each completed step, except on `master`/`main`: never commit there without user approval.
- You are allowed to modify/optimize import without my consent.
- Apply SOLID principles where relevant. Use modern framework features rather than reinventing solutions.
- Be brutally honest about whether an idea is good or bad.
- Make side effects explicit and minimal.
- After every code update, you will check code quality by running relevant commands when finished run 'cargo fmt'.

## Naming Conventions
- Structs & Traits: PascalCase (e.g., VoicePipeline)
- Functions/Methods: snake_case (e.g., process_audio)
- Constants: UPPER_SNAKE_CASE (e.g., MAX_AUDIO_SIZE)

## Documentation Requirements
- Every module needs a docstring
- Module docstring use "//!" instead of "//"
- Surround code snippet in triple backtick 
- Every public function needs a docstring
- Use markdown style in docstring
- Include type information in docstrings

## Architecture Overview

This is a **procedural map generator** built with Rust that creates realistic terrain using computational geometry. The project is organized as a workspace with three crates:
It should inspire itself with architecture coming from game engines to optimize the differents aspect of the application (Input, rendering, Systems, ...).

### Crate Structure
- **Main crate** (`/src/`) - Application logic, OpenGL rendering, and UI integration
- **Math crate** (`/math/`) - Core algorithms for map generation and computational geometry
- **UI crate** (`/ui/`) - Input handling and windowing abstractions using winit

### Key Architectural Components

**Map Generation Pipeline (math crate):**
- `map.rs` - Core map generation with configurable distance/reshaping functions
- `delaunay.rs` - Wrapper around Spade library for Delaunay triangulation  
- `graph.rs` - `MapGraph`: Voronoi regions, corners and their adjacency, built from the triangulation, or from the triangles of a sphere
- `sphere.rs` - Cells of a planet (`MapShape::Planet`): sites of a subdivided icosahedron, moved at random then relaxed, triangulated through a stereographic projection; a closed graph without ghost cells, of radius 18.05 (the area of the flat map), covered by plates and volcanoes like a flat map, and oceans found by their size
- `plates.rs` - Tectonic plates, their crust and movements: they slide on a flat map, and turn around an axis through the center of a planet
- `boundaries.rs` - What happens where two plates meet: kind and intensity of every boundary cell
- `tectonics.rs` - Relief of the plates: crust growing over iterations and epochs (push, wear, 70 km cap), then elevation
- `erosion.rs` - Valleys carved by the water in the relief of the plates: ten passes over the area drained by each corner, then the steepest slopes collapse and the lone peaks are cut; the outline of land and water never changes
- `volcanoes.rs` - Volcanoes along the subductions and the rifts, and in chains behind the hotspots: the extinct ones rise before the erosion, the active ones after it, with a flat crater of lava away from the water; on a planet the places are drawn evenly over the sphere, searched in a grid of cubes, and a chain follows the rotation of its plate
- `water.rs` - Ocean, lakes and coasts, from the sea level
- `rivers.rs` - `Basin`: links of the corners and mouths, read once, then flooded into a `Drainage`, the way of the water down to the ocean, both shared with the erosion; rivers flowing from the highlands, never straight into the ocean. On a planet, `Corner::flow_gap` is what the northern summer adds to the water from upstream, from -1 to 1 times the share of the wind: the rain of both solstices over all the land above, sent down `downhill`, as `Region::rain_gap` is null along the fresh water
- `wind.rs` - Rain of the prevailing wind: the air fills up over the water and empties over the land, faster up the slopes, leaving the land behind a relief dry; a flat map has one direction and one pass, a planet has winds in bands of latitude (to the west and the equator, but to the east and the pole between 30° and 60°), turned aside by local winds drawn from the seed, each fading out at 40° of arc from its center (`PlanetWinds::at` gives the final wind of a place), and 15 passes in the order of the wind, or with local winds the air that no more pass changes, found as the solution of a linear system (BiCGSTAB), where the frozen water gives nothing to the air. Over the year, the bands follow the sun by 0.4 of the tilt (`PlanetWinds::under`, sliding by the same length on the map of Mercator, the poles staying), the local winds stay; `PlanetWinds::shown` gives what an arrow shows, only there to be drawn: the wind, but blended over 0.25 of `sun` on each side of the limit of a band going by (its length is the size of the arrow: it turns between two close winds, shrinks away between two opposite ones), and `seasonal_rainfall` gives the rain of the year and that of both solstices, with their winds and their ice, on three threads
- `currents.rs` - Currents of the ocean of a planet, driven by its winds (even when the Wind setting is 0): the gyres of the model of Stommel, solved in 150 passes over the cells of a planet of size 64 whatever the map, with no flow across the coasts; kept in `MapGraph::currents`, empty on a flat map. They carry warmth, as the square of the sine of the latitude the water comes from, whatever the climate: `Region::latitude_shift` keeps the change, which the land forgets over 3 units
- `climate.rs` - Temperature of the cells of a planet, from the yearly insolation of their latitude, moved by `latitude_shift` (the axis is z, the tilt moves the cold) times the sunlight of its star, the global temperature and their height above the sea; from 0.1 to 1.2 with any setting (`TEMPERATURE_SCALE`, read by the legend), never cut; `FREEZING` is where the water freezes. The tilt also makes the seasons: `Region::seasonal_gap`, from the true latitude, is what the northern summer adds to the temperature at most, a twentieth of the change of the sun at sea and up to 0.6 far inland, and `Region::seasonal_lag` how late it comes (88 days at sea, 54 far inland); an eccentric orbit, the closest to the star on the winter solstice of the north, lowers this gap everywhere (milder seasons in the north, stronger ones in the south) and leaves the mean of the year as it is; `Region::temperature_at` gives the temperature at a date, from 0 to 1, both the winter solstice of the north. A flat map has none
- `biomes.rs` - Moisture from the fresh water and the rain of the wind, then biomes and their colors: the zone of the land comes from the rank of its elevation on a flat map and from its temperature on a planet, where under `FREEZING` the ocean and the lakes are ice, and the land snow where it is wet or on a mountain (a steep relief, not a high plateau), tundra elsewhere. On a planet, the temperature that chooses the vegetation and the moisture are smoothed over 1.5 units of land (`Cells`), never the temperature that freezes; the land along a river or a lake is green over 0.5 unit whatever the wind, of oasis where there would be a hot or temperate desert, then without hot nor temperate desert over 0.75 more; a beach needs a low, mild coast, flat over 1 unit, with some inland, away from the rainforests and the banks (every low coast has one on a flat map). These are the biomes of the year: `Region::biome_when` gives that of a region frozen or not, where only what crosses `FREEZING` changes: ice on the water, snow on the land that is wet or on a mountain (`Region::mountain`), tundra where the snow melts; never the vegetation nor the rock of the volcanoes. The rain of the solstices gives `Region::rain_gap`, what the northern summer adds to the moisture (counted among the rain of the year, smoothed over 1.5 units, null on the banks and without tilt or wind): `Biome::color_after` moves the color of the vegetation up to 85 % of the way to the next drier or wetter biome, but neither the biome nor its legend
- `color.rs` - Color types and presets

**Rendering System (main crate):**
- `pipeline.rs` - OpenGL rendering pipelines: Region (filled), Season (ground of a planet at a date, in the views of the biomes and of the temperature: another date only changes a uniform), River (the layers of a planet in the view of the biomes at a date, frozen by the shader of the ground), Wind (arrows of a planet at a date: another one only sends a texture of 800 texels, the places then what each arrow shows), Wire (boundaries), Site (points), gathered in `MapPipelines`; the ground, the outlines and the winds are indexed (`u32`), the layers are not
- `edges.rs` - `EdgeLines`: irregular line of each cell edge, from the seed and its two corners (4 segments up to 128, 2 up to 256, straight beyond); the ground, outlines and rivers follow it, in 2D, in 3D and on the globe (broken in the plane tangent at the middle of the edge, then put back on the sphere), while the plate boundaries and their strips stay straight
- `mesh.rs` - Conversion of the graph into vertices (window-independent), gathered in a `MapMesh`: the cells share their vertices through an `IndexedMesh`, and each outline edge is drawn once
- `background.rs` - `Worker`: generates the map and builds its `MapMesh` on a thread, one `Job` at a time, which builds a `Part` of them; the window only sends the result to the graphics card, and another view of the same display only sends its `MapColors`, another date nothing
- `globe.rs` - The `MapMesh` of a planet, always a globe: the land raised along the radius (1.7 units at most: the summits are softened, the plains are about as high as in 3D), the water left on the sphere, light baked in the frame of each place (a flat ground keeps its color everywhere), rivers lying on the triangles of the ground, which freeze where and when the ground under them does (`MapMesh::rivers`, only in the view of the biomes: in that of the temperature the ice would not show) and whose width follows `Corner::flow_gap`, from 0.55 in the dry season to 1.5 in the wet one, never past the site of the cells, and never thinner than the rivers that flow into them, on any date (`seasonal_widths`), strips, straight boundaries, arrows of the plates and marks of the volcanoes cut along these triangles as seen from the center, no frame; the arrows of the wind, white over dark, at 400 places, are drawn by the shader on the triangles of the ground around these places (`WindMesh`), whichever way they point: the same in every view, as is what each vertex of the ground follows over the year (`MapMesh::seasons`: temperature, light, frozen and thawed colors, and those of the thawed one at both solstices), where the biomes of the land fade into each other (`Blend`): the cells share the mean of their colors at their corners, smoothed first over 0.25 unit where they are smaller, but for the oases, the beaches and the rock of the volcanoes, so narrow that they keep theirs; the temperatures are shared at the corners too, by the land and by the water, never from one to the other, so that the limit of the frost slides through the cells while the coast stays sharp; the land ignores the volcanoes, and the edge of their rock follows the land by it, to show its snow only when there is some; the colors of the water and of the lava stay sharp, as do the flat maps and the other views; the arrows of the currents, dark over white, belong to the layers of the view of the temperature: about 250 at any size, on the water only, the longer the faster
- `relief.rs` - The `MapMesh` in relief (3D): one height per site and corner, light baked in the vertex colors, both mixed between two corners along the irregular edges, rivers and plate layers cut along the triangles of the ground
- `view.rs` - Colors of the regions in each view (biomes, elevation, plates, or temperature, only offered on a planet) and of the boundaries, names of the legends; `Look` gathers the view and the display; `temperature_gradient` gives the colors of the temperature to the shader
- `camera.rs` - Framing of the whole map, zoom and movements: `MapCamera` from above (2D), `OrbitCamera` around the relief (3D), `PlanetCamera` turning around a globe in every direction, from the whole planet down to its surface
- `daylight.rs` - `Star` of a planet, which gives its night to the view of the biomes: at the latitude given by the date and the tilt, and always beside what the camera looks at: 62° to the left in an upright view of the equator, closer as the view turns on its side, so that the middle of the view stays in the day but near a pole in winter; never faster than 3 radians per second, as this place jumps when the camera goes over a pole turned on its side. Without any star (`add_daylight`), the colors are those of before; to tell at every draw, as a shader keeps the last one it was given
- Uses Glium for OpenGL abstraction with custom shaders in `/resources/shaders/`
- `tick.rs` - Frame timing and render loop management

**Application Flow:**
1. Generate random points with jittering
2. Apply Lloyd relaxation for better distribution
3. Create Delaunay triangulation using Spade
4. Build the graph of Voronoi regions and corners from the triangulation
5. Split the regions into plates, choose the continental ones, classify the boundaries, then place the volcanoes and the hotspots (plates only)
6. Grow the crust over the epochs, each with its own movements (the last one is that of the graph), then compute the elevation from it, or from noise, distance and reshaping functions (`ReliefSource`)
7. Raise the extinct volcanoes, split water into ocean and lakes, erode the relief, raise the active volcanoes and split the water again (plates only, except the water), then trace the rivers
8. Compute the currents of the ocean and the warmth they carry, then set the temperature of the cells (planet only)
9. Spread moisture from lakes and rivers, mix it with the rain of the wind, then assign biomes from elevation (temperature on a planet) and moisture
10. Render in real-time with interactive camera controls

### Dependencies and Key Libraries
- **Spade** - Robust 2D Delaunay triangulation
- **nalgebra-glm** - Linear algebra and 3D math
- **bracket-noise** - Procedural noise generation
- **Glium** - Safe OpenGL wrapper
- **egui** - Immediate mode GUI for parameter controls

### Shader System
Custom GLSL shaders handle the render passes, shared by both displays (in 3D the ground is pushed back in depth, and what lies on it is painted over it in order):
- `map.*` - Region filling with biome colors
- `season.*` - Ground of a planet at a date: the ice and the snow fade in and out over `MELTING` around `FREEZING`, at each pixel, but at each vertex on the rock of the volcanoes (`VertexSeason::uncrossed`), around which a light ring would show; the thawed color goes towards that of a solstice as the sun does; `tests/seasons.rs` compares it with the colors computed in Rust, in a hidden window; the night then darkens each pixel away from the star, with a soft twilight, over the color of the day, which keeps the light baked in the ground
- `river.vs` - Rivers of a planet at a date: moves each point of a bank away from the middle of its river, then leaves the color and the night to `season.fs`; checked by `tests/seasons.rs`
- `wind.*` - Arrows of the wind of a planet: each pixel of the ground around a place is seen from the center of the planet, in the plane of its arrow, and is white, dark or left out; those of the wind of the year, always whole, in the views without any season; the same shape as `globe::arrow`, still used by the currents; checked by `tests/seasons.rs` too
- `voronoi_wire.*` - Cell boundary wireframes  
- `voronoi_site.*` - Seed point visualization

### State Management
The `State` struct in `lib.rs` manages:
- `MapSettings`: seed, shape (flat or planet, applied by Generate), size in cells per side (64 to 512; the tests stop at 192), source of the relief (plates or noise), distance and reshaping functions (noise only), sea level, number of rivers, share of the wind, its direction (flat map only) and number of local winds (planet only, 0 by default, 6 in the app), number of plates, share of continent, iterations, epochs, erosion, share of volcanoes and number of hotspots (plates only), sunlight (shown as the distance to the star, `climate::distance_of`), eccentricity of the orbit (0 to 0.3, 0 by default), global temperature and tilt of the axis (planet only)
- Displayed view and display (2D or 3D), switched without generating the map again; `shown` is the shape of the map on display: a planet has no Display row, no compass, its settings hide the direction of the wind, the distance and the reshaping, and offer the local winds, the orbit (distance and eccentricity, on a single row), the temperature and the tilt; a planet has a Season row (play button, slider of the `date`, season of the north) in the views of the biomes and of the temperature, which only changes the colors of the ground and the arrows of the wind; `State::play` lets a year go by in 20 seconds; `currents` tells whether it has currents, whose legend is hidden without them; the view of the temperature gives way to the biomes once a flat map is shown
- `Work` of the worker, shown next to the Generate button, disabled while a map is generated
- UI state and camera parameters; a compass over the map, turning with the 3D camera, with the arrow of the wind
- Sites, outlines, arrows of the wind (`show_winds`, only offered while a planet is shown, none on a planet generated without wind) and night (`show_night`, ticked at first, only offered on a planet in the view of the biomes: the legends of the others tell their colors) on a single row: a panel of 680 points has no room for another one; for the same reason the legend of the biomes only shows those of the shape on display (`Biome::offered`): 17 on a flat map, 18 on a planet
- Outlines of the cells hidden while the cells are smaller than a few pixels
- Background color presets