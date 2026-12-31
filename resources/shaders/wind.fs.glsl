#version 330 core

// Arrows of the wind of a planet, white over a dark background a little wider: keep the
// same shape as `globe::arrow`, whose sizes come as uniforms.

in vec3 seen;

out vec4 fragColor;

uniform float whole;
uniform float head;
uniform float half_shaft;
uniform float half_head;
uniform float margin;
// How far past the tip the background reaches.
uniform float point;
uniform vec3 dark;

// Whether a point is in the arrow, widened by `around` and longer by `further`.
bool inside(vec2 at, float around, float further) {
    float base = whole - head - around;
    float side = abs(at.y);
    if (at.x < base) {
        return at.x > -around && side < half_shaft + around;
    }
    return side < half_head / head * (whole + further - at.x);
}

void main() {
    vec2 at = seen.xy / seen.z + vec2(whole / 2.0, 0.0);
    if (!inside(at, margin, point)) {
        discard;
    }
    fragColor = vec4(inside(at, 0.0, 0.0) ? vec3(1.0) : dark, 1.0);
}
