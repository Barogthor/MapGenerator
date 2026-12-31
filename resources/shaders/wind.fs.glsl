#version 330 core

// Arrows of the wind of a planet, white over a dark background a little wider: the same shape as
// that of `globe::arrow`, whose sizes come as uniforms.

in vec3 seen;

out vec4 fragColor;

uniform float whole;
uniform float head;
uniform float half_shaft;
uniform float half_head;
uniform float margin;
uniform vec3 dark;

// Whether a point is in the arrow, widened by `around` and longer by `point`.
bool inside(vec2 at, float around, float point) {
    float base = whole - head - around;
    float side = abs(at.y);
    if (at.x < base) {
        return at.x > -around && side < half_shaft + around;
    }
    return side < half_head / head * (whole + point - at.x);
}

void main() {
    vec2 at = seen.xy / seen.z + vec2(whole / 2.0, 0.0);
    float slope = half_head / head;
    if (!inside(at, margin, margin * sqrt(1.0 + slope * slope) / slope)) {
        discard;
    }
    fragColor = vec4(inside(at, 0.0, 0.0) ? vec3(1.0) : dark, 1.0);
}
