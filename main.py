"""
Particle Life (two-pass grid + linked-list) in Python + ModernGL (compute shaders)
- Build grid (head/next) using atomicExchange
- Update pass: iterate 3x3 neighbor cells and traverse linked lists
- Ping-pong positions/velocities
- Snapshot to PNG every few frames for visual check

Author: adapted for Akshay's setup
"""
import pygame
from pygame.locals import DOUBLEBUF, OPENGL

import moderngl
import numpy as np
from PIL import Image
import math
import time
import os

# -------- CONFIG --------
N = 8000               # number of particles for quick test (reduce to debug). Try 1_000_000 if you have memory and driver support.
WORLD_W = 512.0          # world width (units)
WORLD_H = 512.0          # world height
R_CUT = 16.0               # interaction cutoff
CELL_SIZE = R_CUT           # cell_size ~ interaction cutoff radius
DT = 0.02
INV_MASS = 1.0
WORKGROUP_SIZE = 256      # must match compute shader local_size_x
SPECIES_COUNT = 5         # number of species (for interaction matrix)

SNAPSHOT_DIR = "snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Derived
grid_cols = int(math.ceil(WORLD_W / CELL_SIZE))
grid_rows = int(math.ceil(WORLD_H / CELL_SIZE))
num_cells = grid_cols * grid_rows
SENTINEL = np.uint32(0xFFFFFFFF)  # represent -1

# --------- Helpers ----------
def rand_positions(n):
    return np.column_stack((
        np.random.rand(n).astype(np.float32) * WORLD_W,
        np.random.rand(n).astype(np.float32) * WORLD_H
    ))

def rand_velocities(n, scale=1.0):
    return (np.random.rand(n, 2).astype(np.float32) * 2.0 - 1.0) * scale

def rand_species(n, k):
    return (np.random.randint(0, k, size=(n,), dtype=np.uint32))

# ---------- GLSL compute shaders ---------------
# Build grid: compute cell index, atomicExchange head[cell] with particle index, set next[idx] = old_head
BUILD_GRID_CS = open('builder.glsl').read()

# Update pass: for each particle i, iterate neighbor 3x3 cells and traverse linked lists
# Uses an interaction matrix buffer indexed by sp_i * SPECIES_COUNT + sp_j
UPDATE_CS = open('life.glsl').read()

RENDER_VS = """
#version 430
layout (location = 0) in vec2 in_pos;
layout (location = 1) in int in_species;
out flat int spec;
uniform float world_w;
uniform float world_h;

void main() {
    // convert world coords → clip space
    float x = (in_pos.x / world_w) * 2.0 - 1.0;
    float y = (in_pos.y / world_h) * 2.0 - 1.0;
    gl_Position = vec4(x, y, 0.0, 1.0);
    gl_PointSize = 2.0;
    spec=in_species;
}
"""

RENDER_FS = """
#version 430
in flat int spec;
out vec4 fragColor;
void main() {
    if(spec==0){
        fragColor = vec4(1.0, 0.2, 0.2, 1.0);
    } else if(spec==1){
        fragColor = vec4(0.2, 1.0, 0.2, 1.0);
    } else if(spec==2){
        fragColor = vec4(0.2, 0.2, 1.0, 1.0);
    } else if(spec==3){
        fragColor = vec4(1.0, 1.0, 0.2, 1.0);
    } else if(spec==4){
        fragColor = vec4(1.0, 0.2, 1.0, 1.0);
    } else{
        fragColor = vec4(1.0, 1.0, 1.0, 1.0);
    }
}
"""


# ---- Create Window ----
pygame.init()
screen = pygame.display.set_mode((512, 512), DOUBLEBUF | OPENGL)
pygame.display.set_caption("Particle Life")


# -------- Initialize GL context ----------
ctx = moderngl.create_context(require=430)  # requires GL 4.3+

# -------- Create initial arrays ----------
positions_a = rand_positions(N).astype(np.float32)
velocities_a = rand_velocities(N, scale=0.5).astype(np.float32)
species_arr = rand_species(N, SPECIES_COUNT).astype(np.uint32)

# interaction matrix: simple example: same-species attract (+1), cross-species repel (-0.4)
# inter_mat = np.zeros((SPECIES_COUNT, SPECIES_COUNT), dtype=np.float32)
# for i_sp in range(SPECIES_COUNT):
#     for j_sp in range(SPECIES_COUNT):
#         if i_sp == j_sp:
#             inter_mat[i_sp, j_sp] = 1.0
#         elif i_sp-j_sp == 1:
#             inter_mat[i_sp, j_sp] = 0.0
#         elif j_sp-i_sp == 1:
#             inter_mat[i_sp, j_sp] = +0.5
#         else:
#             inter_mat[i_sp, j_sp] = -1.0
inter_mat =np.array([
    [ 1.0,  0.0,  0.0,  0.0,  0.3],
    [ 0.3,  1.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.3,  1.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.3,  1.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.3,  1.0],
])
inter_flat = inter_mat.flatten().astype(np.float32)

# next & head buffers will be uints, initialize to SENTINEL
head_init = np.full((num_cells,), SENTINEL, dtype=np.uint32)
next_init = np.full((N,), SENTINEL, dtype=np.uint32)

# ---------- Create buffers ----------
# positions/vel ping-pong
pos_buf_a = ctx.buffer(positions_a.tobytes())
pos_buf_b = ctx.buffer(positions_a.tobytes())  # copy initial
vel_buf_a = ctx.buffer(velocities_a.tobytes())
vel_buf_b = ctx.buffer(velocities_a.tobytes())

# species
species_buf = ctx.buffer(species_arr.tobytes())

# head & next (SSBOs for linked lists)
head_buf = ctx.buffer(head_init.tobytes())
next_buf = ctx.buffer(next_init.tobytes())

# interactions buffer
inter_buf = ctx.buffer(inter_flat.tobytes())

# Mark buffers as shader-storage binding (binding will be set when we bind to programs)
# Moderngl allows binding by 'bind_to_storage_buffer' with a binding index:
pos_buf_a.bind_to_storage_buffer(0)  # binding 0 is used in BUILD shader for positions
head_buf.bind_to_storage_buffer(1)
next_buf.bind_to_storage_buffer(2)

# For UPDATE shader we will rebind buffers to matching binding indices later;
# but we can pre-bind others too:
pos_buf_a.bind_to_storage_buffer(0)  # pos in (we'll switch pointers in code)
vel_buf_a.bind_to_storage_buffer(1)
pos_buf_b.bind_to_storage_buffer(2)
vel_buf_b.bind_to_storage_buffer(3)
species_buf.bind_to_storage_buffer(4)
head_buf.bind_to_storage_buffer(5)
next_buf.bind_to_storage_buffer(6)
inter_buf.bind_to_storage_buffer(7)

# Compile compute programs
build_prog = ctx.compute_shader(BUILD_GRID_CS)
update_prog = ctx.compute_shader(UPDATE_CS)




# Uniforms to set (we'll set them each frame as needed)
# For build_prog:
build_prog['num_particles'] = np.uint32(N)
build_prog['grid_cols'] = np.uint32(grid_cols)
build_prog['grid_rows'] = np.uint32(grid_rows)
build_prog['cell_size'] = np.float32(CELL_SIZE)

# For update_prog:
update_prog['num_particles'] = np.uint32(N)
update_prog['grid_cols'] = np.uint32(grid_cols)
update_prog['grid_rows'] = np.uint32(grid_rows)
update_prog['cell_size'] = np.float32(CELL_SIZE)
update_prog['r_cut'] = np.float32(R_CUT)
update_prog['dt'] = np.float32(DT)
update_prog['inv_mass'] = np.float32(INV_MASS)
update_prog['species_count'] = np.uint32(SPECIES_COUNT)

# We need a way to clear head & next before each build pass.
# On the CPU: just write the sentinel arrays back each frame (cheap)
def clear_head_and_next():
    head_buf.write(head_init.tobytes())
    next_buf.write(next_init.tobytes())

# Helper to dispatch compute with correct counts:
# def dispatch_for_n(n):
#     groups = (n + WORKGROUP_SIZE - 1) // WORKGROUP_SIZE
#     ctx.run(groups, 1, 1)

# ---------- Simulation loop ----------
def snapshot_positions_to_image(pos_buffer, frame_idx, downsample=1):
    """Map pos_buffer (GPU buffer) to CPU and draw points into an image."""
    # Map buffer to CPU (costly for large N). This is for debugging only.
    data = pos_buffer.read()  # bytes
    arr = np.frombuffer(data, dtype=np.float32).reshape((-1, 2))
    # create image
    W = 1024 // downsample
    H = 1024 // downsample
    img = np.zeros((H, W), dtype=np.uint8)
    # convert positions to pixel coords
    xs = (arr[:,0] / WORLD_W * (W-1)).astype(np.int32)
    ys = (arr[:,1] / WORLD_H * (H-1)).astype(np.int32)
    # draw pixels (clip)
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    xs = xs[valid]; ys = ys[valid]
    img[H - 1 - ys, xs] = 255  # white points
    im = Image.fromarray(img, mode='L')
    im = im.convert('RGB').resize((W*2, H*2), Image.NEAREST)
    im.save(os.path.join(SNAPSHOT_DIR, f"frame_{frame_idx:05d}.png"))

# Choose which buffers are current in/out
pos_in_buf = pos_buf_a
pos_out_buf = pos_buf_b
vel_in_buf = vel_buf_a
vel_out_buf = vel_buf_b

render_prog = ctx.program(vertex_shader=RENDER_VS, fragment_shader=RENDER_FS)
render_prog['world_w'] = WORLD_W
render_prog['world_h'] = WORLD_H
# We'll always bind pos_in_buf as the VBO to render from.
vao_content = [
    (pos_in_buf, '2f', 'in_pos'),
    (species_buf, '1i', 'in_species')
    ]
vao = ctx.vertex_array(render_prog, vao_content)

# Rebind buffers to storage bindings expected by shaders before dispatches.
# Note: we must rebind appropriate buffers because build and update shaders expect different bindings.
def bind_for_build():
    # build uses: binding0 -> positions (in), binding1 -> head, binding2 -> next
    pos_in_buf.bind_to_storage_buffer(0)
    head_buf.bind_to_storage_buffer(1)
    next_buf.bind_to_storage_buffer(2)

def bind_for_update():
    # update uses:
    # binding0 -> positions_in
    # binding1 -> velocities_in
    # binding2 -> positions_out
    # binding3 -> velocities_out
    # binding4 -> species
    # binding5 -> head
    # binding6 -> next
    # binding7 -> interactions
    pos_in_buf.bind_to_storage_buffer(0)
    vel_in_buf.bind_to_storage_buffer(1)
    pos_out_buf.bind_to_storage_buffer(2)
    vel_out_buf.bind_to_storage_buffer(3)
    species_buf.bind_to_storage_buffer(4)
    head_buf.bind_to_storage_buffer(5)
    next_buf.bind_to_storage_buffer(6)
    inter_buf.bind_to_storage_buffer(7)

# Before starting, write species & interactions once
species_buf.write(species_arr.tobytes())
inter_buf.write(inter_flat.tobytes())

print("Starting simulation... (this example snapshots to PNG every 10 steps)")

steps = 10000
snapshot_every = 10

t0 = time.time()
for step in range(steps):
    # ----------- Pygame event handling ----------
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            raise SystemExit
    # 1) clear head & next
    clear_head_and_next()

    # 2) BUILD GRID: create linked lists
    bind_for_build()
    # update uniforms if changed
    build_prog['num_particles'] = np.uint32(N)
    build_prog['grid_cols'] = np.uint32(grid_cols)
    build_prog['grid_rows'] = np.uint32(grid_rows)
    build_prog['cell_size'] = np.float32(CELL_SIZE)
    build_prog.run((N + WORKGROUP_SIZE - 1)//WORKGROUP_SIZE, 1, 1)

    # 3) UPDATE: compute forces and integrate -> write to positions_out / velocities_out
    bind_for_update()
    update_prog['num_particles'] = np.uint32(N)
    update_prog['grid_cols'] = np.uint32(grid_cols)
    update_prog['grid_rows'] = np.uint32(grid_rows)
    update_prog['cell_size'] = np.float32(CELL_SIZE)
    update_prog['r_cut'] = np.float32(R_CUT)
    update_prog['dt'] = np.float32(DT)
    update_prog['inv_mass'] = np.float32(INV_MASS)
    update_prog['species_count'] = np.uint32(SPECIES_COUNT)
    update_prog.run((N + WORKGROUP_SIZE - 1)//WORKGROUP_SIZE, 1, 1)

    # 4) swap ping-pong buffers
    pos_in_buf, pos_out_buf = pos_out_buf, pos_in_buf
    vel_in_buf, vel_out_buf = vel_out_buf, vel_in_buf

    vao = ctx.vertex_array(render_prog, [
        (pos_in_buf, '2f', 'in_pos')
        ,(species_buf, '1i', 'in_species')
        ])

    # ----------- Render -------------------
    ctx.clear(0.0, 0.0, 0.0)
    vao.render(mode=moderngl.POINTS)
    pygame.display.flip()

    # reflect those local swaps into outer-scope names
    # (we need to reassign the outer var references)
    globals()['pos_in_buf'] = pos_in_buf
    globals()['pos_out_buf'] = pos_out_buf
    globals()['vel_in_buf'] = vel_in_buf
    globals()['vel_out_buf'] = vel_out_buf

    # occasionally snapshot to PNG (expensive: reads GPU -> CPU)
    if (step % snapshot_every) == 0:
        # snapshot current positions (pos_in_buf holds newest after swap)
        print(f"Step {step}: snapshotting")
        # snapshot_positions_to_image(pos_in_buf, step // snapshot_every)

t1 = time.time()
print(f"Done {steps} steps in {t1-t0:.2f}s (avg { (t1-t0)/steps :.4f}s/step).")
print(f"Snapshots saved to {SNAPSHOT_DIR}.")
