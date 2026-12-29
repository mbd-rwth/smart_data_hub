import numpy as np
import pyvista as pv
from smart_data_hub.generate_geomodel import export_gempy2grid
from smart_data_hub.generate_geomodel import generate_geomodel_for_site


def test_exported_grid_has_right_handed_cells_with_gempy_lithology(tmp_path):
    # a resolution with different sizes per axis, so that swapped axes would show
    geo_model = generate_geomodel_for_site("DE_Rocksalt", refinement=3, resolution=[6, 5, 4])
    export_gempy2grid(geo_model, tmp_path, output_filename="model.vtk")
    grid = pv.read(tmp_path / "model.vtk")

    assert grid.dimensions == (7, 6, 5)
    volumes = grid.compute_cell_sizes(length=False, area=False)["Volume"]
    assert (volumes > 0).all()

    # every cell keeps the lithology GemPy computed at its centre
    gempy_centers = geo_model.grid.regular_grid.values
    gempy_lithology = geo_model.solutions.raw_arrays.lith_block
    centers = grid.cell_centers().points
    order_gempy = np.lexsort(gempy_centers.T[::-1])
    order_grid = np.lexsort(centers.T[::-1])
    np.testing.assert_allclose(centers[order_grid], gempy_centers[order_gempy])
    np.testing.assert_array_equal(np.asarray(grid["Lithology"])[order_grid], gempy_lithology[order_gempy])
