import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


class WarehouseRenderer:
    """
    Visual renderer for the Warehouse environment.

    The renderer receives observations and information from the
    environment. It does not modify the simulation state.
    """

    # RGB colors
    EMPTY_COLOR = (0.95, 0.95, 0.95)
    OBSTACLE_COLOR = (0.25, 0.25, 0.25)
    RESOURCE_COLOR = (1.0, 0.75, 0.1)
    STATION_COLOR = (0.2, 0.7, 0.3)
    ROBOT_COLOR = (0.2, 0.45, 0.9)
    CARRYING_COLOR = (0.8, 0.25, 0.25)

    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(8, 8))

        self.ax.set_title("Warehouse Environment")
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")

        self.image = None

        self.ax.legend(
            handles=[
                Patch(color=self.OBSTACLE_COLOR, label="Obstacle"),
                Patch(color=self.RESOURCE_COLOR, label="Resource"),
                Patch(color=self.STATION_COLOR, label="Station"),
                Patch(color=self.ROBOT_COLOR, label="Robot"),
                Patch(color=self.CARRYING_COLOR, label="Robot carrying"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=3,
        )

        plt.ion()

    def _build_image(self, observation):
        """
        Convert the environment observation into an RGB image.
        """

        grid = observation["grid"]
        carrying = bool(observation["carrying"][0])

        _, height, width = grid.shape

        image = np.zeros((height, width, 3), dtype=np.float32)
        image[:] = self.EMPTY_COLOR

        # Channel 0: obstacles
        image[grid[0] == 1] = self.OBSTACLE_COLOR

        # Channel 1: resources
        image[grid[1] == 1] = self.RESOURCE_COLOR

        # Channel 2: station
        image[grid[2] == 1] = self.STATION_COLOR

        # Channel 3: robot
        robot_color = (
            self.CARRYING_COLOR if carrying else self.ROBOT_COLOR
        )
        image[grid[3] == 1] = robot_color

        return image

    def render(self, observation, info):
        """
        Update the visualization using the latest environment state.
        """

        image = self._build_image(observation)

        height, width, _ = image.shape

        if self.image is None:
            self.image = self.ax.imshow(
                image,
                origin="upper",
                interpolation="nearest",
            )

            self.ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
            self.ax.set_yticks(np.arange(-0.5, height, 1), minor=True)

            self.ax.grid(
                which="minor",
                color="black",
                linestyle="-",
                linewidth=0.5,
            )

            self.ax.set_xticks(np.arange(width))
            self.ax.set_yticks(np.arange(height))

            self.ax.set_xlim(-0.5, width - 0.5)
            self.ax.set_ylim(height - 0.5, -0.5)

        else:
            self.image.set_data(image)

        self.ax.set_title(
            f"Warehouse | Step: {info['steps']} | "
            f"Delivered: {info['delivered']} | "
            f"Remaining: {info['remaining_resources']}"
        )

        self.fig.canvas.draw_idle()
        plt.pause(0.05)

    def close(self):
        plt.ioff()
        plt.close(self.fig)
