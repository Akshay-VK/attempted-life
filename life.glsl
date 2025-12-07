#version 430
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer PositionsIn  { vec2 positions_in[]; };
layout(std430, binding = 1) buffer VelocitiesIn { vec2 velocities_in[]; };
layout(std430, binding = 2) buffer PositionsOut { vec2 positions_out[]; };
layout(std430, binding = 3) buffer VelocitiesOut{ vec2 velocities_out[]; };
layout(std430, binding = 4) buffer Species      { uint species[]; };
layout(std430, binding = 5) buffer Head         { coherent uint head[]; };
layout(std430, binding = 6) buffer Next         { coherent uint next_idx[]; };
layout(std430, binding = 7) buffer Interactions { float interactions[]; };

uniform uint num_particles;
uniform uint grid_cols;
uniform uint grid_rows;
uniform float cell_size;
uniform float r_cut;
uniform float dt;
uniform float inv_mass;
uniform uint species_count;

const uint SENTINEL = 0xFFFFFFFFu;

ivec2 pos_to_cell(vec2 p) {{
    int cx = int(floor(p.x / cell_size));
    int cy = int(floor(p.y / cell_size));
    cx = clamp(cx, 0, int(grid_cols) - 1);
    cy = clamp(cy, 0, int(grid_rows) - 1);
    return ivec2(cx, cy);
}}

void main() {{
    uint i = gl_GlobalInvocationID.x;
    if (i >= num_particles) return;

    vec2 pi = positions_in[i];
    vec2 vi = velocities_in[i];
    uint spi = species[i];

    ivec2 cell = pos_to_cell(pi);

    vec2 total_force = vec2(0.0);

    float rcut = r_cut;
    float rcut2 = rcut * rcut;
    float repulsion_threshold = 0.375 * rcut;
    float force_scale = 20.0;
    float max_repulsion = 0.75*force_scale;
    float attraction_scale=0.25*force_scale;
    float dist_range=(rcut - repulsion_threshold)/2.0;

    float friction_coeff = 0.1;

    // iterate neighbor 3x3 cells
    for (int dy = -1; dy <= 1; ++dy) {{
      for (int dx = -1; dx <= 1; ++dx) {{
        int ncx = cell.x + dx;
        int ncy = cell.y + dy;
        if (ncx < 0 || ncx >= int(grid_cols) || ncy < 0 || ncy >= int(grid_rows)) continue;
        uint ncell = uint(ncy) * grid_cols + uint(ncx);

        uint j = head[ncell];
        // traverse linked list
        while (j != SENTINEL) {{
            if (j != i) {{
                vec2 pj = positions_in[j];
                vec2 d = pj - pi;
                float dist2 = dot(d,d);
                if (dist2 < rcut2) {
                    float dist = sqrt(dist2 + 1e-6);
                    vec2 dir = d / dist;

                    // lookup interaction scalar s = interactions[spi * species_count + spj]
                    uint spj = species[j];
                    uint idx = spi * species_count + spj;
                    float s = interactions[idx];

                    // linear kernel magnitude: s * (1 - dist / rcut)
                    // float mag = s * (1.0 - dist / rcut);
                    float mag = 0.0;
                    if (dist<r_cut){
                        if(dist>repulsion_threshold){
                            mag=(abs(dist - repulsion_threshold-dist_range)*((-1.0*s*attraction_scale)/dist_range))+(s*attraction_scale);
                        }else{
                            mag=-1.0*max_repulsion*(1.0-(dist/repulsion_threshold));
                        }
                    }
                    total_force += dir * mag;
                }
            }}
            j = next_idx[j];
        }}
      }}
    }}

    // integrate: semi-implicit Euler
    vec2 v_new = vi + (dt * total_force * inv_mass);
    v_new*= (1.0 - friction_coeff);
    vec2 x_new = pi + (dt * v_new);

    // wrap world
    float world_w = float(grid_cols) * cell_size;
    float world_h = float(grid_rows) * cell_size;
    x_new.x = mod(x_new.x, world_w);
    if (x_new.x < 0.0) x_new.x += world_w;
    x_new.y = mod(x_new.y, world_h);
    if (x_new.y < 0.0) x_new.y += world_h;

    positions_out[i] = x_new;
    velocities_out[i] = v_new;
}}