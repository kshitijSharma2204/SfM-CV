# Structure from Motion

Recovers camera poses and a sparse 3D point cloud from five photos of a building.
RANSAC, the 8-point algorithm, triangulation and the bundle adjustment cost and Jacobian
are written with NumPy. OpenCV provides SIFT and the PnP RANSAC solver, and SciPy provides
the least-squares optimizer.

![Reconstructed points and cameras, in perspective and from above](outputs/reconstruction.png)

*The two brick wings and the glass corner between them are visible from above. A few distant
background points are left out of the figure but kept in the point cloud file.*

## Results

All five cameras are registered, with **1,761 points** and a mean reprojection error of
**0.37 px** on 800 × 600 images.

| Camera | Before bundle adjustment | After | Observations |
|---:|---:|---:|---:|
| 1 | 0.56 px | 0.33 px | 746 |
| 2 | 0.30 px | 0.29 px | 1,078 |
| 3 | 0.42 px | 0.43 px | 1,144 |
| 4 | 0.38 px | 0.39 px | 1,161 |
| 5 | 0.39 px | 0.40 px | 883 |

"Before" is measured just after camera 1, the last one, is added. The other cameras had
already been adjusted by then, so most of the gain is in camera 1. "Observations" are those
in the final model, which leaves out any with an error above 3 px.

As a check, the pipeline can also run on the supplied match files instead of SIFT. The two
sets of camera poses agree to within 0.16° in rotation and 1.5% of the camera path length
in position.

| Matches | Points | Observations | Mean error |
|---|---:|---:|---:|
| SIFT | 1,761 | 5,012 | 0.37 px |
| Supplied files | 1,241 | 3,502 | 0.37 px |

## Run it

Tested with Python 3.12.

```bash
pip install -r requirements.txt
python main.py                    # SIFT matches
python main.py --matches files    # supplied match files
python -m pytest                  # tests
```

A run takes a few seconds. `--seed` changes the RANSAC seed, and `--output_path` changes where
results go (`outputs/` by default). See `python main.py --help` for the rest.

To use your own photos, put undistorted images named `1.png`, `2.png`, … in `images/` and the
3 × 3 camera matrix in `calibration.txt` inside a folder, then pass it with `--data_path` and
set `--num_images`.

## How it works

1. **Match.** SIFT features are matched between every pair of images with a ratio test and a
   mutual nearest-neighbour check.
2. **Verify.** RANSAC with the normalized 8-point algorithm fits a fundamental matrix to each
   pair. Inliers are within 1.5 px in Sampson distance, and the matrix is re-estimated from
   all of them.
3. **Link.** Verified matches are joined into tracks across images. A track that reaches two
   different points in one image is discarded.
4. **Start.** The pair with the most well-conditioned points gives the first two cameras,
   through the essential matrix and a check that points lie in front of both cameras.
5. **Grow.** The image that sees the most existing points is added next: PnP with RANSAC,
   refinement on the inliers, then triangulation of new points from all their views.
6. **Refine.** After each new image, bundle adjustment optimizes all cameras and points with a
   soft-L1 loss and the first camera held fixed. Points behind a camera, with a large error or
   with too small a viewing angle are then removed.

| Epipolar lines, images 1 and 2 | Reprojection errors, image 5 (drawn 10× longer) |
|---|---|
| ![Points lying on their epipolar lines](outputs/epipolar_lines_1_2.jpg) | ![Observed points with short error lines](outputs/reprojection_errors_5.jpg) |

## Outputs

| File | Contents |
|---|---|
| `reconstruction.png` | Point cloud and cameras |
| `point_cloud.ply` | Coloured points, for MeshLab, CloudCompare or Blender |
| `metrics.json` | Poses, point count, and errors per camera before and after each bundle adjustment |
| `feature_matches_i_j.jpg` | Verified matches between two images (up to 120 drawn) |
| `epipolar_lines_i_j.jpg` | Epipolar lines for a sample of matches |
| `reprojection_errors_i.jpg` | Observed points, with errors drawn 10× longer |

## Code

```
main.py                              command line, metrics and saving
src/
  feature_extraction.py              SIFT matching, match file reader
  estimation_utils.py                8-point algorithm, Sampson distance, RANSAC
  fundamental_matrix_estimation.py   verification of each image pair
  tracks.py                          linking matches across images
  essential_matrix_estimation.py     essential matrix from F and K
  camera_pose_estimation.py          relative pose of the first two cameras
  triangulation.py                   linear and non-linear triangulation
  pnp_estimation.py                  pose of each new camera
  bundle_adjustment.py               joint refinement
  reconstruction.py                  the incremental loop
  geometry.py                        projection, and the camera convention
utils/                               loading, saving and figures
tests/                               synthetic scene with known cameras and points
```

A camera is stored as `(R, C)`, where `C` is its centre in world coordinates, so a point
projects as `x ~ K R (X - C)`. All projection code follows this convention.

## Limitations

- The scale is arbitrary, as in any reconstruction from images alone. The first two cameras
  used are set one unit apart.
- Lens distortion is not modelled, so images must be undistorted first.
- Every pair of images is matched, which suits small sets of photos.
- The point cloud is sparse. There is no dense reconstruction or meshing.
