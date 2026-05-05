# pip install pygame
import pygame
import math
import random

# --- Configuration ---
WIDTH, HEIGHT = 1600, 1000 
FPS = 60

BASE_SCALE_X = 50  
BASE_SCALE_Y = 25  
BASE_SCALE_Z = 3.5 
BOUND = 10.0 

# --- Terrain Dictionary ---
# Define a set of different mathematical landscapes
terrains = [
    {
        "name": "SADDLE (Z = X^2 - Y^2)", 
        "func": lambda x, y: x**2 - y**2
    },
    {
        "name": "BOWL (Z = X^2 + Y^2)", 
        "func": lambda x, y: x**2 + y**2
    },
    {
        "name": "BUMPY BOWL (Lots of Local Minima)", 
        "func": lambda x, y: 0.5*(x**2 + y**2) + 5*(math.sin(1.5*x) + math.cos(1.5*y))
    },
    {
        "name": "WAVES (Z = 10(sin(X) + sin(Y)))", 
        "func": lambda x, y: 10 * (math.sin(x) + math.sin(y))
    }
]

current_terrain_idx = 0

def terrain(x, y):
    # Dynamically calls the currently selected terrain function
    return terrains[current_terrain_idx]["func"](x, y)

# --- ML & Math (Numerical Methods Only) ---
def numerical_gradient(x, y, h=1e-4):
    dx = (terrain(x + h, y) - terrain(x - h, y)) / (2 * h)
    dy = (terrain(x, y + h) - terrain(x, y - h)) / (2 * h)
    return dx, dy

def compute_gaussian_curvature(x, y, h=1e-3):
    fx = (terrain(x + h, y) - terrain(x - h, y)) / (2 * h)
    fy = (terrain(x, y + h) - terrain(x, y - h)) / (2 * h)
    
    fxx = (terrain(x + h, y) - 2 * terrain(x, y) + terrain(x - h, y)) / (h**2)
    fyy = (terrain(x, y + h) - 2 * terrain(x, y) + terrain(x, y - h)) / (h**2)
    fxy = (terrain(x + h, y + h) - terrain(x + h, y - h) - 
           terrain(x - h, y + h) + terrain(x - h, y - h)) / (4 * h**2)
           
    numerator = fxx * fyy - (fxy ** 2)
    denominator = (1 + fx**2 + fy**2) ** 2
    
    return numerator / denominator

def get_curvature_color(k):
    k = max(-1.0, min(1.0, k))
    if k < 0:
        intensity = int(abs(k) * 255)
        return (intensity, 0, 0) 
    else:
        intensity = int(k * 255)
        return (intensity, intensity, intensity) 

# --- 3D to 2D Projection (Now with Zoom) ---
def project(x, y, z, angle, pan_y, zoom):
    rx = x * math.cos(angle) - y * math.sin(angle)
    ry = x * math.sin(angle) + y * math.cos(angle)
    
    # Apply the dynamic zoom multiplier to the base scales
    px = WIDTH // 2 + (rx - ry) * (BASE_SCALE_X * zoom)
    py = HEIGHT // 2 + (rx + ry) * (BASE_SCALE_Y * zoom) - (z * BASE_SCALE_Z * zoom) + 300 + pan_y 
    
    return int(px), int(py)

# --- State Management Helpers ---
def rebuild_grid():
    global grid_points
    grid_points = []
    for x in range(-10, 11, 1):
        row = []
        for y in range(-10, 11, 1):
            row.append((x, y, terrain(x, y)))
        grid_points.append(row)

def reset_agent():
    global agent_x, agent_y, agent_z, path, current_noise, frozen
    # Drop agent at a new random location within bounds
    agent_x = random.uniform(-9.0, 9.0)
    agent_y = random.uniform(-9.0, 9.0)
    agent_z = terrain(agent_x, agent_y)
    
    path = [(agent_x, agent_y, agent_z)]
    current_noise = noise_level 
    frozen = False
    
    # Wipe the minimap clean for the new run
    curvature_surface.fill((20, 20, 20))

# --- Pygame Initialization ---
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pure Pygame: Interactive SGD Sandbox")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 32)
small_font = pygame.font.SysFont(None, 24)

# --- Curvature Map Image Setup ---
MAP_SIZE = 400 
curvature_surface = pygame.Surface((MAP_SIZE, MAP_SIZE))

# --- Initial Simulation State ---
learning_rate = 0.015
noise_level = 3.0

# Camera State
camera_angle = 0.5
camera_pan_y = 0  
zoom_level = 1.0  

# Boot up the first map and agent
rebuild_grid()
reset_agent()

running = True
auto_step = True

# --- Main Loop ---
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        
        # KEYBOARD EVENTS
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                auto_step = not auto_step
            elif event.key == pygame.K_r:
                reset_agent()
            elif event.key == pygame.K_m:
                # Cycle to the next terrain map
                current_terrain_idx = (current_terrain_idx + 1) % len(terrains)
                rebuild_grid()
                reset_agent() # Automatically reset the agent when map changes

        # MOUSE WHEEL (Zoom)
        elif event.type == pygame.MOUSEWHEEL:
            if event.y > 0: # Scroll Up -> Zoom In
                zoom_level *= 1.1
            elif event.y < 0: # Scroll Down -> Zoom Out
                zoom_level /= 1.1
            
            # Clamp zoom to prevent math errors or absurd scales
            zoom_level = max(0.2, min(zoom_level, 5.0))

    # --- Camera Controls (Held Keys) ---
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:  camera_angle -= 0.03
    if keys[pygame.K_RIGHT]: camera_angle += 0.03
    if keys[pygame.K_UP]:    camera_pan_y += 15 
    if keys[pygame.K_DOWN]:  camera_pan_y -= 15

    # --- SGD, Clamping & Freezing Logic ---
    if auto_step and not frozen:
        k = compute_gaussian_curvature(agent_x, agent_y)
        color = get_curvature_color(k)
        
        map_x = int(((agent_x + 10) / 20) * MAP_SIZE)
        map_y = int(((agent_y + 10) / 20) * MAP_SIZE)
        if 0 <= map_x < MAP_SIZE and 0 <= map_y < MAP_SIZE:
            pygame.draw.circle(curvature_surface, color, (map_x, map_y), 3) 

        grad_x, grad_y = numerical_gradient(agent_x, agent_y)
        grad_x += random.gauss(0, current_noise)
        grad_y += random.gauss(0, current_noise)
        
        agent_x -= learning_rate * grad_x
        agent_y -= learning_rate * grad_y

        # Boundary Clamping
        agent_x = max(-BOUND, min(BOUND, agent_x))
        agent_y = max(-BOUND, min(BOUND, agent_y))
        agent_z = terrain(agent_x, agent_y)

        # Freeze Detection
        on_edge = (abs(agent_x) == BOUND or abs(agent_y) == BOUND)
        if on_edge:
            current_noise *= 0.92 
        
        path.append((agent_x, agent_y, agent_z))
        if len(path) > 200: path.pop(0)

        if len(path) > 5 and on_edge and current_noise < 0.05:
            movement = sum(math.hypot(path[i][0] - path[i-1][0], path[i][1] - path[i-1][1]) for i in range(-5, 0))
            if movement < 0.01:
                frozen = True

    # --- Rendering ---
    screen.fill((20, 24, 28))

    # 1. 3D Terrain Grid
    for i in range(len(grid_points)):
        for j in range(len(grid_points[i])):
            p_3d = grid_points[i][j]
            p_2d = project(*p_3d, camera_angle, camera_pan_y, zoom_level)
            if j < len(grid_points[i]) - 1:
                right_2d = project(*grid_points[i][j+1], camera_angle, camera_pan_y, zoom_level)
                pygame.draw.line(screen, (50, 100, 150), p_2d, right_2d, 1)
            if i < len(grid_points) - 1:
                down_2d = project(*grid_points[i+1][j], camera_angle, camera_pan_y, zoom_level)
                pygame.draw.line(screen, (50, 100, 150), p_2d, down_2d, 1)

    # 2. 3D Path
    if len(path) > 1:
        for i in range(len(path) - 1):
            pygame.draw.line(screen, (255, 80, 80), project(*path[i], camera_angle, camera_pan_y, zoom_level), project(*path[i+1], camera_angle, camera_pan_y, zoom_level), 4)
        current_pos = project(*path[-1], camera_angle, camera_pan_y, zoom_level)
        pygame.draw.circle(screen, (255, 50, 50), current_pos, 10)
        pygame.draw.circle(screen, (255, 255, 255), current_pos, 4)

    # 3. Draw Curvature Minimap
    map_x_pos = WIDTH - MAP_SIZE - 30
    map_y_pos = 30
    screen.blit(curvature_surface, (map_x_pos, map_y_pos))
    pygame.draw.rect(screen, (255, 255, 255), (map_x_pos, map_y_pos, MAP_SIZE, MAP_SIZE), 2)
    
    map_title = small_font.render("2D Curvature Path", True, (200, 200, 200))
    screen.blit(map_title, (map_x_pos, map_y_pos - 25))

    # 4. Draw UI Overlays
    status_text = "FROZEN: Minimum Reached" if frozen else "SEARCHING..."
    status_color = (100, 255, 100) if frozen else (220, 220, 220)

    terrain_name = terrains[current_terrain_idx]["name"]

    info = [
        f"TERRAIN: {terrain_name}",
        f"X: {agent_x: .2f}  |  Y: {agent_y: .2f}  |  K: {compute_gaussian_curvature(agent_x, agent_y): .4f}",
        f"STATUS: {status_text}  |  ZOOM: {zoom_level:.1f}x",
        "-----------------------------------------",
        "[ M ] Change Terrain Map",
        "[ R ] Reset SGD Agent to Random Start",
        "[SPACE] Pause/Play SGD",
        "---",
        "[MOUSE WHEEL] Zoom In / Out",
        "[LEFT/RIGHT] Rotate Camera",
        "[UP/DOWN] Pan Camera Vertically"
    ]
    
    for idx, text in enumerate(info):
        color = status_color if "STATUS:" in text else (220, 220, 220)
        if "TERRAIN:" in text: color = (100, 200, 255) # Highlight the map name
        
        img = font.render(text, True, color)
        screen.blit(img, (30, 30 + (idx * 35)))

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()
