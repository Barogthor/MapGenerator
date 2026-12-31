#version 330 core

// Trial: arrow of the wind, white over a dark background a little wider: the sizes are those of
// `globe::arrow`.

in vec3 seen;

out vec4 fragColor;

const float LENGTH = 1.8;
const float HEAD = 0.75;
const float HALF_SHAFT = 0.09;
const float HALF_HEAD = 0.33;
const float MARGIN = 0.1;
const float SLOPE = HALF_HEAD / HEAD;

// Whether a point is in the arrow, widened by a margin and longer by `point`.
bool inside(vec2 at, float margin, float point) {
    float base = LENGTH - HEAD - margin;
    float side = abs(at.y);
    return at.x < base ? at.x > -margin && side < HALF_SHAFT + margin
                       : side < SLOPE * (LENGTH + point - at.x);
}

void main() {
    vec2 at = seen.xy / seen.z + vec2(LENGTH / 2.0, 0.0);
    if (!inside(at, MARGIN, MARGIN * sqrt(1.0 + SLOPE * SLOPE) / SLOPE)) {
        discard;
    }
    fragColor = vec4(inside(at, 0.0, 0.0) ? vec3(1.0) : vec3(20.0, 20.0, 30.0) / 255.0, 1.0);
}
