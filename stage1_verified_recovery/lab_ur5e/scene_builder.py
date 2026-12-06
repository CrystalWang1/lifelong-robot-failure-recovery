import pybullet as p
import numpy as np

class SceneBuilder:
    def __init__(self, table_base=(0.6, 0.0, 0.0)):
        self.table_base = table_base
        self.table_id = p.loadURDF("table/table.urdf", self.table_base, useFixedBase=True)
        self.aabb_min, self.aabb_max = p.getAABB(self.table_id)
        self.table_top_z = self.aabb_max[2]
        self.corners = self._get_table_corners()
        self.table0_origin_world = np.array(self.corners[0], dtype=float)

    def _get_table_corners(self):
        z = self.table_top_z
        x0, y0 = self.aabb_min[0], self.aabb_min[1]
        x1, y1 = self.aabb_max[0], self.aabb_max[1]
        return [
            (x0, y0, z),  # Corner 0 (Origin of TABLE0 frame)
            (x1, y0, z),  # Corner 1
            (x1, y1, z),  # Corner 2
            (x0, y1, z),  # Corner 3
        ]

    def spawn_battery_cell(self, offset, color=(1, 0, 0), size=(0.03, 0.07, 0.015)):
        """Creates prismatic battery cell primitive (m)."""
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[s/2 for s in size])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[s/2 for s in size], rgbaColor=[*color, 1.0])
        pos = [
            self.table_base[0] + offset[0],
            self.table_base[1] + offset[1],
            self.table_top_z + size[2] / 2
        ]
        body_id = p.createMultiBody(
            baseMass=0.05,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=pos,
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0])
        )
        return body_id, np.array(pos, dtype=float)

    def world_to_table0(self, world_xyz):
        return np.array(world_xyz, dtype=float) - self.table0_origin_world

    def table0_to_world(self, table0_xyz):
        return np.array(table0_xyz, dtype=float) + self.table0_origin_world