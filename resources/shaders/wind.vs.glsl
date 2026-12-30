#version 330 core

// Arrows of the wind of a planet at a date of the year, see `WindPipeline`.

in vec3 position;
in vec4 color;
// Between which values of `sun` the arrow is there.
in vec2 span;

out vec3 oColor;

uniform mat4 vp;
uniform mat4 model;

// First number of `sun_of` the date.
uniform float sun;

void main() {
    bool there = span.x <= sun && sun < span.y;
    // All the vertices of an arrow leave the view together.
    gl_Position = there ? vp * model * vec4(position, 1.0) : vec4(0.0, 0.0, 2.0, 1.0);
    oColor = color.rgb;
}
