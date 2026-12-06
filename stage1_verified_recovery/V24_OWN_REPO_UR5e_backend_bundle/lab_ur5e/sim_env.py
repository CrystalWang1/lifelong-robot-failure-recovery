import pybullet as p
import pybullet_data
import numpy as np

class WorkcellEnvironment:
    def __init__(self, gui: bool = True):
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1/240)
        p.loadURDF("plane.urdf")
        self.table_id = p.loadURDF("table/table.urdf", [0.6, 0.0, 0.0], useFixedBase=True)
        _, aabb_max = p.getAABB(self.table_id)
        self.table_top_z = aabb_max[2]

    def spawn_cell(self, offset: list, color: list = [1, 0, 0, 1]):
        """Spawns primitive battery cell for handling trials."""
        half_extents = [0.03, 0.07, 0.015]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
        pos = [0.6 + offset[0], offset[1], self.table_top_z + half_extents[2]]
        return p.createMultiBody(baseMass=0.1, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=pos)

    def capture_rgbd(self, camera_pos, target_pos, width=640, height=480):
        """Sensor extraction hook for the undergrad CNN training pipeline."""
        view_matrix = p.computeViewMatrix(camera_pos, target_pos, [0, 0, 1])
        proj_matrix = p.computeProjectionMatrixFOV(60.0, width/height, 0.1, 3.1)
        _, _, rgb, depth, _ = p.getCameraImage(width, height, view_matrix, proj_matrix)
        return np.array(rgb), np.array(depth)