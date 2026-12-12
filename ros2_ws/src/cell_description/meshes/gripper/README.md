# The gripper's CAD

Put the mounted gripper's STL files here (binary, millimetres; the URDF scales them by 0.001), in the gripper's
frame: z = 0 its face on the flange (or on the adapter plate), z its axis.

- `visual.stl`: the look, as detailed as you like.
- `collision.stl`: what MoveIt checks on every pose it plans. Keep it simple: a convex hull with few triangles, grown
  by a few millimetres. Boxes or cylinders in the cell profile's `tool.xacro` (cells/<name>/) work too, instead of a mesh.

Then fill in the cell profile's `tool.xacro` (cells/<name>/) (where the gripper sits, its TCP, its mass), and rebuild `cell_description`. Every
`*.stl` here is installed with the package (`package://cell_description/meshes/gripper/<file>`).
