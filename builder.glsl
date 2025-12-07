#version 430
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer Positions  { vec2 positions[]; };
layout(std430, binding = 1) buffer Head       { coherent uint head[]; };
layout(std430, binding = 2) buffer Next       { coherent uint next_idx[]; };

uniform uint num_particles;
uniform uint grid_cols;
uniform uint grid_rows;
uniform float cell_size;

// sentinel used: 0xFFFFFFFFu

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= num_particles) return;

    vec2 p = positions[idx];
    int col = int(floor(p.x / cell_size));
    int row = int(floor(p.y / cell_size));
    // clamp
    col = clamp(col, 0, int(grid_cols) - 1);
    row = clamp(row, 0, int(grid_rows) - 1);
    uint cell = uint(row) * grid_cols + uint(col);

    // insert at head using atomicExchange
    uint old = atomicExchange(head[cell], idx);
    next_idx[idx] = old;
}}