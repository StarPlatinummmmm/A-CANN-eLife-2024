"""Gaussian weights from CANNs navigation distances on the published T-maze mask."""
import numpy as np
from canns.task.navigation_base import NUMBA_AVAILABLE
from canns.task.open_loop_navigation import OpenLoopNavigationTask


def boundary_polygon(mask):
    """Trace the pixel edges of the maze in cell units, with y increasing upward."""
    lower, upper = [], []
    for col in np.flatnonzero(mask.any(axis=0)):
        rows = np.flatnonzero(mask[:, col])
        if rows.size != rows[-1] - rows[0] + 1:
            raise ValueError("Expected a single accessible interval in each T-maze column")
        for edge, y in ((lower, -rows[-1]-.5), (upper, -rows[0]+.5)):
            if edge and edge[-1][1] == y:
                edge[-1][0] = col+.5
            else:
                edge.extend(([col-.5, y], [col+.5, y]))
    return np.array(lower + upper[::-1], dtype=float).tolist()


def gaussian_weights(mask, spacing, width, peak):
    if not NUMBA_AVAILABLE:
        raise RuntimeError("CANNs 1.5.0 uses eight neighbours with Numba; install numba for this comparison.")
    row, col = np.nonzero(mask)
    task = OpenLoopNavigationTask(boundary=boundary_polygon(mask), grid_dx=1., grid_dy=1.,
                                  dx=1., start_pos=(float(col[0]), float(-row[0])),
                                  duration=0., dt=.001, rng_seed=0, progress_bar=False)
    grid = task.build_movement_cost_grid()
    rr, cc = grid.accessible_indices.T
    np.testing.assert_array_equal(grid.x_centers[cc], col)
    np.testing.assert_array_equal(grid.y_centers[rr], -row)
    result = task.compute_geodesic_distance_matrix()
    np.testing.assert_array_equal(result.accessible_indices, grid.accessible_indices)
    distances = result.distances
    if not np.isfinite(distances).all() or np.any(np.diag(distances) != 0):
        raise ValueError("Disconnected grid or invalid self-distance")
    # Check an interior diagonal before converting grid steps into angular units.
    idx = np.full(mask.shape, -1, dtype=int)
    idx[row, col] = np.arange(len(row))
    r, c = np.argwhere(mask[:-1, :-1] & mask[1:, 1:])[0]
    np.testing.assert_allclose(distances[idx[r,c], idx[r+1,c+1]], np.sqrt(2.))
    distances *= spacing / width
    np.square(distances, out=distances)
    distances *= -.5
    np.exp(distances, out=distances)
    distances *= peak
    return distances
