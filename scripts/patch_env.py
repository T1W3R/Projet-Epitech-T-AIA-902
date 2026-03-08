import re

filepath = "/Users/williamroux/Documents/Projets/Taxi-Driver/src/multi_passenger/core/environment.py"
with open(filepath, "r") as f:
    content = f.read()

# 1. Update metadata
content = content.replace('metadata = {"render_modes": ["ansi"]}', 'metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 4}')

# 2. Add pygame vars in __init__
init_vars = """
        self.p2_loc = 2
        self.p2_dest = 3

        # pygame utils
        self.window = None
        self.clock = None
        WINDOW_SIZE = (550, 350)
        self.cell_size = (
            WINDOW_SIZE[0] / self.desc.shape[1],
            WINDOW_SIZE[1] / self.desc.shape[0],
        )
        self.taxi_imgs = None
        self.taxi_orientation = 0
        self.passenger_img = None
        self.passenger2_img = None
        self.destination_img = None
        self.destination2_img = None
        self.median_horiz = None
        self.median_vert = None
        self.background_img = None
"""
content = content.replace('        self.p2_loc = 2\n        self.p2_dest = 3\n', init_vars)

render_gui_code = """
    def render(self):
        if self.render_mode is None:
            gym.logger.warn("You are calling render method without specifying any render mode.")
            return
        elif self.render_mode == "ansi":
            return self._render_ansi()
        else:
            return self._render_gui(self.render_mode)

    def _render_ansi(self):
"""

content = content.replace('    def render(self):', render_gui_code)
content = content.replace('        if self.render_mode == "ansi":\n            desc =', '        desc =')

pygame_code = """
            return out_str

    def _render_gui(self, mode):
        from os import path
        import gymnasium as gym
        from gymnasium.error import DependencyNotInstalled

        try:
            import pygame
        except ImportError as e:
            raise DependencyNotInstalled('pygame is not installed') from e

        WINDOW_SIZE = (550, 350)
        
        if self.window is None:
            pygame.init()
            pygame.display.set_caption("Taxi Multi-Passenger")
            if mode == "human":
                self.window = pygame.display.set_mode(WINDOW_SIZE)
            elif mode == "rgb_array":
                self.window = pygame.Surface(WINDOW_SIZE)

        if self.clock is None:
            self.clock = pygame.time.Clock()
            
        if self.taxi_imgs is None:
            taxi_dir = path.join(path.dirname(gym.envs.toy_text.taxi.__file__), "img")
            file_names = [
                path.join(taxi_dir, "cab_front.png"),
                path.join(taxi_dir, "cab_rear.png"),
                path.join(taxi_dir, "cab_right.png"),
                path.join(taxi_dir, "cab_left.png"),
            ]
            self.taxi_imgs = [
                pygame.transform.scale(pygame.image.load(file_name), self.cell_size)
                for file_name in file_names
            ]
            
            # Using the gym taxi passenger and hotel
            self.passenger_img = pygame.transform.scale(
                pygame.image.load(path.join(taxi_dir, "passenger.png")), self.cell_size
            )
            # We tint the second passenger slightly or just use the same to keep it simple, 
            # let's tint it using pygame filling
            self.passenger2_img = self.passenger_img.copy()
            self.passenger2_img.fill((0, 200, 200), special_flags=pygame.BLEND_MULT) # Cyan-ish
            
            self.destination_img = pygame.transform.scale(
                pygame.image.load(path.join(taxi_dir, "hotel.png")), self.cell_size
            )
            self.destination_img.set_alpha(170)
            
            self.destination2_img = self.destination_img.copy()
            self.destination2_img.fill((255, 100, 100), special_flags=pygame.BLEND_MULT) # Red-ish
            self.destination2_img.set_alpha(170)

            self.median_horiz = [
                pygame.transform.scale(pygame.image.load(path.join(taxi_dir, f"gridworld_median_{x}.png")), self.cell_size)
                for x in ["left", "horiz", "right"]
            ]
            self.median_vert = [
                pygame.transform.scale(pygame.image.load(path.join(taxi_dir, f"gridworld_median_{x}.png")), self.cell_size)
                for x in ["top", "vert", "bottom"]
            ]
            self.background_img = pygame.transform.scale(
                pygame.image.load(path.join(taxi_dir, "taxi_background.png")), self.cell_size
            )

        for y in range(0, self.desc.shape[0]):
            for x in range(0, self.desc.shape[1]):
                cell = (x * self.cell_size[0], y * self.cell_size[1])
                self.window.blit(self.background_img, cell)
                if self.desc[y][x] == b"|" and (y == 0 or self.desc[y - 1][x] != b"|"):
                    self.window.blit(self.median_vert[0], cell)
                elif self.desc[y][x] == b"|" and (y == self.desc.shape[0] - 1 or self.desc[y + 1][x] != b"|"):
                    self.window.blit(self.median_vert[2], cell)
                elif self.desc[y][x] == b"|":
                    self.window.blit(self.median_vert[1], cell)
                elif self.desc[y][x] == b"-" and (x == 0 or self.desc[y][x - 1] != b"-"):
                    self.window.blit(self.median_horiz[0], cell)
                elif self.desc[y][x] == b"-" and (x == self.desc.shape[1] - 1 or self.desc[y][x + 1] != b"-"):
                    self.window.blit(self.median_horiz[2], cell)
                elif self.desc[y][x] == b"-":
                    self.window.blit(self.median_horiz[1], cell)

        for cell, color in zip(self.locs, self.locs_colors):
            color_cell = pygame.Surface(self.cell_size)
            color_cell.set_alpha(128)
            color_cell.fill(color)
            loc = self.get_surf_loc(cell)
            self.window.blit(color_cell, (loc[0], loc[1] + 10))

        if self.p1_loc < 4:
            self.window.blit(self.passenger_img, self.get_surf_loc(self.locs[self.p1_loc]))
        if self.p2_loc < 4:
            self.window.blit(self.passenger2_img, self.get_surf_loc(self.locs[self.p2_loc]))

        if self.lastaction in [0, 1, 2, 3]:
            self.taxi_orientation = self.lastaction
            
        dest1_loc = self.get_surf_loc(self.locs[self.p1_dest])
        dest2_loc = self.get_surf_loc(self.locs[self.p2_dest])
        taxi_location = self.get_surf_loc((self.taxi_row, self.taxi_col))

        # We draw destinations if Not delivered yet
        if self.p1_loc != 5:
            self.window.blit(self.destination_img, (dest1_loc[0], dest1_loc[1] - self.cell_size[1] // 2))
        if self.p2_loc != 5:
            self.window.blit(self.destination2_img, (dest2_loc[0], dest2_loc[1] - self.cell_size[1] // 2))

        # Draw taxi
        self.window.blit(self.taxi_imgs[self.taxi_orientation], taxi_location)
        
        # Overlay passengers if inside taxi (for visual fun)
        import pygame as pg
        if self.p1_loc == 4: # P1 inside
            mini_p1 = pg.transform.scale(self.passenger_img, (self.cell_size[0]/2, self.cell_size[1]/2))
            self.window.blit(mini_p1, taxi_location)
        if self.p2_loc == 4: # P2 inside
            mini_p2 = pg.transform.scale(self.passenger2_img, (self.cell_size[0]/2, self.cell_size[1]/2))
            self.window.blit(mini_p2, (taxi_location[0] + self.cell_size[0]/2, taxi_location[1]))

        if mode == "human":
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        elif mode == "rgb_array":
            import numpy as np
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.window)), axes=(1, 0, 2)
            )

    def get_surf_loc(self, map_loc):
        return (map_loc[1] * 2 + 1) * self.cell_size[0], (map_loc[0] + 1) * self.cell_size[1]

    def close(self):
        if hasattr(self, 'window') and self.window is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
        super().close()
"""

content = content.replace('            return out_str\n', pygame_code)

with open(filepath, "w") as f:
    f.write(content)

print("Replacement successful")
