import numpy as np

class CartesianPathPlanner:
    def __init__(self, path_step=0.003):
        self.path_step = path_step

    def interpolate_line(self, p0, p1):
        p0 = np.array(p0, dtype=float)
        p1 = np.array(p1, dtype=float)
        dist = float(np.linalg.norm(p1 - p0))
        if dist < 1e-12:
            return [tuple(p0)]
        n = max(2, int(np.ceil(dist / self.path_step)) + 1)
        return [tuple((p0 + (p1 - p0) * (i / (n - 1))).tolist()) for i in range(n)]

    def generate_dense_path(self, waypoints):
        dense_path = []
        for i in range(1, len(waypoints)):
            segment = self.interpolate_line(waypoints[i - 1], waypoints[i])
            if i > 1:
                segment = segment[1:]
            dense_path.extend(segment)
        return dense_path

    def construct_llm_prompt(self, tcp_start_t0, cells_t0, table_top_z_world, nl_command):
        return f"""You are controlling a UR5e end-effector in PyBullet.
Convert the natural-language command into an executable Cartesian waypoint plan.

Reference Frames:
- TABLE0 origin is at the top corner of the worktable.
- Axes: +X, +Y, +Z (up). Units: meters.

Known Values (in TABLE0 frame):
- tcp_start_table0 = {tcp_start_t0.tolist()}
- cell_centers_by_id = {cells_t0}
- table_top_z_world = {table_top_z_world}

User Command:
\"\"\"{nl_command}\"\"\"

Return ONLY valid JSON using this exact schema:
{{
  "reasoning": "step-by-step spatial calculation",
  "keep_orientation_fixed": true,
  "waypoints_table0": [
    [x, y, z],
    [x, y, z]
  ]
}}

STRICT JSON SYNTAX RULES:
1. Every coordinate MUST be a evaluated floating-point literal (e.g., 0.526, NOT 0.626 - 0.1).
2. NEVER include arithmetic symbols (+, -, *, /) inside the "waypoints_table0" lists. Perform all math in "reasoning".
3. waypoints_table0 are ABSOLUTE positions in TABLE0 (meters).
4. Do NOT include start point; it is prepended automatically.
5. Generate between 2 and 4 waypoints.
"""