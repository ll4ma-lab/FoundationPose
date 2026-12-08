"""FoundationPose on a live RealSense camera (ll4ma-lab fork).

Draw a box around the object: FoundationPose registers it against the CAD mesh, then tracks it frame to frame.

  uv sync --extra realsense
  uv run python run_realsense.py --mesh_file demo_data/lincoln_logs/log_2.obj \
      --symmetry_tfs demo_data/lincoln_logs/symmetry_tfs.txt

Keys in the window:
  SPACE or r   draw a box around the object (drag, then ENTER or SPACE; c cancels), check the mask it gives
               (ENTER or SPACE registers, any other key cancels); then it tracks. Again to start over.
  q or ESC     quit

The registration mask is the box's pixels that stand more than --min_height above the table, a plane fit to the
depth around the box, keeping the largest connected piece: so put one object in the box and as little else as you
can. The mesh must be in meters. A bare mesh (no texture, no colors) is tinted with the median color of the mask,
since FoundationPose compares colors as well as shape.
"""

from estimater import *
import argparse

try:
  import pyrealsense2 as rs
except ImportError:
  raise SystemExit('pyrealsense2 is missing: uv sync --extra realsense') from None

WINDOW = 'FoundationPose RealSense'
ENTER, SPACE, ESC = 13, 32, 27


class RealSense:
  """Color and depth aligned to color, from the first (or the given) RealSense."""

  def __init__(self, width, height, fps, serial=None):
    self.pipeline = rs.pipeline()
    config = rs.config()
    if serial:
      config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = self.pipeline.start(config)
    device = profile.get_device()
    self.name = f"{device.get_info(rs.camera_info.name)} {device.get_info(rs.camera_info.serial_number)}"
    self.depth_scale = device.first_depth_sensor().get_depth_scale()
    self.align = rs.align(rs.stream.color)
    i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]], dtype=float)
    for _ in range(30):  # let auto exposure settle
      self.pipeline.wait_for_frames()

  def read(self):
    """(rgb (H, W, 3) uint8, depth (H, W) float32 in m, 0 where there is none)."""
    frames = self.align.process(self.pipeline.wait_for_frames())
    rgb = np.asanyarray(frames.get_color_frame().get_data()).copy()
    depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * self.depth_scale
    return rgb, depth

  def stop(self):
    self.pipeline.stop()


def height_above_plane(depth, K, fit):
  """Each pixel's height above the plane RANSAC-fit to the `fit` pixels' points, m, positive toward the camera."""
  xyz = depth2xyzmap(depth, K)
  pts = xyz[fit]
  if len(pts) > 50000:
    pts = pts[np.random.default_rng(0).choice(len(pts), 50000, replace=False)]
  (a, b, c, d), _ = toOpen3dCloud(pts).segment_plane(distance_threshold=0.003, ransac_n=3, num_iterations=1000)
  return (xyz @ np.array([a, b, c]) + d) * np.sign(d)  # the camera (the origin) is on the positive side


def box_mask(depth, K, box, min_height):
  """The pixels in box (x, y, w, h) more than min_height above the table, fit around the box; largest piece."""
  x, y, w, h = box
  H, W = depth.shape
  valid = depth >= 0.001
  inside = np.zeros((H, W), bool)
  inside[y:y + h, x:x + w] = True
  around = np.zeros((H, W), bool)
  around[max(0, y - h // 2):y + h + h // 2, max(0, x - w // 2):x + w + w // 2] = True
  fit = around & ~inside & valid
  if fit.sum() < 500:  # too little table around the box: fit to the whole frame
    fit = valid & ~inside
  if fit.sum() < 3:
    return np.zeros((H, W), bool)
  mask = inside & valid & (height_above_plane(depth, K, fit) > min_height)
  n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
  if n > 2:
    mask = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
  return mask


def tint(est, rgb, mask):
  """Colors the estimator's (bare) mesh with the mask's median color."""
  color = np.median(rgb[mask], axis=0) / 255.0
  n = len(est.mesh_tensors['pos'])
  est.mesh_tensors['vertex_color'] = torch.as_tensor(color, dtype=torch.float, device='cuda').reshape(1, 3).repeat(n, 1)


def draw_pose(rgb, K, pose, to_origin, bbox, axis_len):
  center_pose = pose @ np.linalg.inv(to_origin)
  vis = draw_posed_3d_box(K, img=rgb.copy(), ob_in_cam=center_pose, bbox=bbox)
  return draw_xyz_axis(vis, ob_in_cam=center_pose, scale=axis_len, K=K, thickness=2, transparency=0, is_input_rgb=True)


def show(rgb, lines):
  """Shows an RGB image with lines of text in the top left."""
  bgr = np.ascontiguousarray(rgb[..., ::-1])
  for i, line in enumerate(lines):
    org = (10, 30 + 28 * i)
    cv2.putText(bgr, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(bgr, line, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
  cv2.imshow(WINDOW, bgr)


def with_mask(rgb, mask):
  vis = rgb.copy()
  vis[mask] = (0.5 * vis[mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
  return vis


if __name__ == '__main__':
  code_dir = os.path.dirname(os.path.realpath(__file__))
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--mesh_file', required=True, help='the object\'s mesh, in meters')
  parser.add_argument('--symmetry_tfs', help='text file of the object\'s symmetries in its mesh frame: 4x4 matrices, stacked')
  parser.add_argument('--est_refine_iter', type=int, default=5)
  parser.add_argument('--track_refine_iter', type=int, default=2)
  parser.add_argument('--min_height', type=float, default=0.004, help='height above the table for the mask, m')
  parser.add_argument('--no_tint', action='store_true', help='leave a bare mesh gray')
  parser.add_argument('--width', type=int, default=1280)
  parser.add_argument('--height', type=int, default=720)
  parser.add_argument('--fps', type=int, default=30)
  parser.add_argument('--serial', help='the RealSense to use (default: the first)')
  parser.add_argument('--box', help='x,y,w,h: register on the first frame with this box instead of asking')
  parser.add_argument('--save_dir', help='write each tracked frame\'s pose (ob_in_cam/) and picture (track_vis/)')
  parser.add_argument('--max_frames', type=int, help='stop after this many tracked frames')
  parser.add_argument('--no_display', action='store_true', help='no window (needs --box)')
  parser.add_argument('--debug', type=int, default=0)
  parser.add_argument('--debug_dir', default=f'{code_dir}/debug_realsense')
  parser.add_argument('--verbose', action='store_true', help='FoundationPose\'s own logging')
  args = parser.parse_args()
  if args.no_display and not args.box:
    parser.error('--no_display needs --box')

  set_logging_format(logging.INFO if args.verbose else logging.WARNING)
  set_seed(0)

  mesh = trimesh.load(args.mesh_file, force='mesh')
  if mesh.extents.max() > 2:
    print(f'warning: the mesh is {mesh.extents.max():.0f} units across; it should be in meters')
  bare = mesh.visual.kind is None and not args.no_tint
  symmetry_tfs = np.loadtxt(args.symmetry_tfs).reshape(-1, 4, 4) if args.symmetry_tfs else None
  to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
  bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
  axis_len = max(0.02, 0.6 * extents.max())

  est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, symmetry_tfs=symmetry_tfs,
                       mesh=mesh, scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                       glctx=dr.RasterizeCudaContext(), debug=args.debug, debug_dir=args.debug_dir)
  cam = RealSense(args.width, args.height, args.fps, args.serial)
  print(f'{cam.name}, {args.width}x{args.height}; mesh {os.path.basename(args.mesh_file)}, '
        f'{extents.max() * 100:.1f} cm{", tinted from the mask" if bare else ""}')
  if args.save_dir:
    os.makedirs(f'{args.save_dir}/ob_in_cam', exist_ok=True)
    os.makedirs(f'{args.save_dir}/track_vis', exist_ok=True)

  def register(rgb, depth, mask):
    """The pose from this mask and its score, or (None, None) if the mask is too small."""
    if mask.sum() < 50:
      print(f'the mask has {mask.sum()} pixels: draw the box around one object, on a table')
      return None, None
    if bare:
      tint(est, rgb, mask)
    t0 = time.time()
    pose = est.register(K=cam.K, rgb=rgb, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
    score = float(est.scores[0])
    print(f'registered in {time.time() - t0:.1f} s, score {score:.1f}, position (m, camera frame) '
          f'{np.round(pose[:3, 3], 3)}')
    return pose, score

  pose, score = None, None
  pending = tuple(int(v) for v in args.box.split(',')) if args.box else None
  tracked, fps, last = 0, 0.0, time.time()
  try:
    while True:
      rgb, depth = cam.read()
      if pending is not None:
        pose, score = register(rgb, depth, box_mask(depth, cam.K, pending, args.min_height))
        pending = None
        if pose is None and args.no_display:
          break
      elif pose is not None:
        pose = est.track_one(rgb=rgb, depth=depth, K=cam.K, iteration=args.track_refine_iter)

      now = time.time()
      fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
      last = now
      if pose is not None:
        vis = draw_pose(rgb, cam.K, pose, to_origin, bbox, axis_len)
        if args.save_dir:
          np.savetxt(f'{args.save_dir}/ob_in_cam/{tracked:06d}.txt', pose.reshape(4, 4))
          imageio.imwrite(f'{args.save_dir}/track_vis/{tracked:06d}.png', vis)
        tracked += 1
        if args.max_frames and tracked >= args.max_frames:
          break
        status = [f'tracking  {fps:4.1f} fps  (registration score {score:.1f})', 'SPACE: pick again   q: quit']
      else:
        vis = rgb
        status = ['SPACE: draw a box around the object   q: quit']
      if args.no_display:
        continue

      show(vis, status)
      key = cv2.waitKey(1) & 0xFF
      if key in (ord('q'), ESC):
        break
      if key in (ord('r'), SPACE):
        box = cv2.selectROI(WINDOW, np.ascontiguousarray(rgb[..., ::-1]), showCrosshair=True, fromCenter=False)
        if box[2] > 0 and box[3] > 0:
          mask = box_mask(depth, cam.K, box, args.min_height)
          show(with_mask(rgb, mask), [f'mask: {mask.sum()} pixels', 'ENTER or SPACE: register   other key: cancel'])
          if cv2.waitKey(0) & 0xFF in (ENTER, SPACE):
            show(with_mask(rgb, mask), ['registering...'])
            cv2.waitKey(1)
            new_pose, new_score = register(rgb, depth, mask)
            if new_pose is not None:
              pose, score = new_pose, new_score
        last = time.time()
  finally:
    cam.stop()
    cv2.destroyAllWindows()
