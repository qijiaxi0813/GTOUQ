import os.path
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from sklearn.neighbors import KDTree

import torch
from torch.utils.data import Dataset

import pyvista as pv

def centoirds(polydata):
    cell_centers = vtk.vtkCellCenters()
    cell_centers.SetInputData(polydata)
    cell_centers.Update()
    numpy_cell_centers = vtk_to_numpy(cell_centers.GetOutput().GetPoints().GetData()).astype(np.float32)
    return numpy_cell_centers

def read_vtk(file_path):

    mesh: pv.PolyData = pv.read(file_path)

    node_pos = mesh.points.astype(np.float32)

    pressure = None

    for k in ("p", "P", "pressure", "Pressure"):
        if k in mesh.point_data:
            pressure = np.asarray(mesh.point_data[k], dtype=np.float32)
            break
    if pressure is None:
        raise ValueError(f"pressure field not found in point_data, "
                         f"available keys: {list(mesh.point_data.keys())}")

    if pressure.shape[0] != node_pos.shape[0]:
        raise ValueError(
            f"pressure length {pressure.shape[0]} != n_points {node_pos.shape[0]}"
        )

    edges_pd = mesh.extract_all_edges()
    if edges_pd.n_lines > 0:

        lines = edges_pd.lines.reshape(-1, 3)[:, 1:]
        undirected = np.sort(lines, axis=1)
        edges = np.unique(undirected, axis=0).astype(np.int64)
    else:

        edges = np.empty((0, 2), dtype=np.int64)

    centers = mesh.cell_centers().points.astype(np.float32)

    mesh2 = mesh.copy()
    mesh2.cell_data.clear()
    mesh2.cell_data["centroid"] = centers

    mapped = mesh2.cell_data_to_point_data(pass_cell_data=False)
    centroid = np.asarray(mapped.point_data["centroid"], dtype=np.float32)

    if centroid.shape[0] != node_pos.shape[0]:
        raise ValueError(
            f"centroid length {centroid.shape[0]} != n_points {node_pos.shape[0]}"
        )

    node_pos_t = torch.from_numpy(node_pos).float()
    edges_t    = torch.from_numpy(edges).long()
    pressure_t = torch.from_numpy(pressure).float()
    centroid_t = torch.from_numpy(centroid).float()

    return node_pos_t, edges_t, pressure_t, centroid_t

def get_data(file_path):

    node_pos, edges, pressure, centroids = read_vtk(file_path)

    return node_pos, edges, pressure, centroids

class DrivAerNet_Dataset_v(Dataset):
    def __init__(self, data_path, mode="train", N_target = 5000, E_target = 15000, adj_num=15, sample = True, sample_times = 1):
        super(DrivAerNet_Dataset_v, self).__init__()
        assert mode in ["train", "test", "cali", "shot","all"]

        self.dataloc = []
        self.mode = mode
        self.fn = data_path
        self.N_target = N_target
        self.E_target = E_target
        self.adj_num = adj_num
        self.sample = sample
        self.sample_times = sample_times

        if mode == "train":
            data_dir = os.path.join(self.fn, "train")
        elif mode == "cali":
            data_dir = os.path.join(self.fn, "cali")
        elif mode == "test":
            data_dir = os.path.join(self.fn, "test")
        elif mode == "shot":
            data_dir = os.path.join(self.fn, "shot")
        elif mode == "all":
            data_dir = os.path.join(self.fn, "all")

        self.dataloc = sorted([
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith(".vtk")
        ])
        self.dataloc = np.array(self.dataloc, dtype=str)

    def __len__(self):
        return len(self.dataloc) * self.sample_times

    def sample_node(self, nodes, N_target):
        N = nodes.shape[0]
        indices = torch.randperm(N)[:N_target]
        sampled_nodes = nodes[indices]
        return sampled_nodes, indices

    def knn_edges(self, node_pos, adj_num):
        node_pos_np = node_pos.numpy()

        tree = KDTree(node_pos_np)
        dists, indices = tree.query(node_pos_np, k=adj_num + 1)

        N = node_pos_np.shape[0]

        i_indices = np.repeat(np.arange(N), adj_num)
        j_indices = indices[:, 1:].reshape(-1)
        edges = np.stack([i_indices, j_indices], axis=1)

        return torch.tensor(edges, dtype=torch.long)

    def sample_edges(self, edges, node_indices):

        node_indices = node_indices.cpu().numpy()

        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(node_indices)}

        mask = np.isin(edges[:, 0], node_indices) & np.isin(edges[:, 1], node_indices)
        sampled_edges = edges[mask]

        sampled_edges = np.vectorize(index_map.get)(sampled_edges)

        return torch.tensor(sampled_edges, dtype=torch.int32)

    def sample_edges2(self, edges, E_target):
        sampled_edges = edges[torch.randperm(edges.shape[0])[:E_target]]
        return sampled_edges

    def get_singel(self, item):
        node_pos, edges, pressure, centroid = get_data(self.dataloc[item])

        if self.sample:

            sampled_node_pos, node_indices = self.sample_node(node_pos, self.N_target)

            knn_edges = self.knn_edges(node_pos, self.adj_num)

            combined_edges = torch.cat([edges, knn_edges], dim=0)

            edges = self.sample_edges(combined_edges, node_indices)

            sampled_edges = self.sample_edges2(edges, self.E_target)

            sampled_velocity = pressure[node_indices]

            sampled_centroid = centroid[node_indices]

        else:
            sampled_node_pos = node_pos
            sampled_velocity = pressure
            sampled_centroid = centroid

            knn_edges = self.knn_edges(sampled_node_pos, self.adj_num)
            sampled_edges = torch.cat([edges, knn_edges], dim=0)

        all_pos = torch.cat([sampled_node_pos, sampled_centroid], dim=-1)

        input = {
            'node_pos': all_pos,
            'pressure': sampled_velocity,
            'edges': sampled_edges
        }

        return input, self.dataloc[item]

    def scale_pos(self, pos):

        pos_max = torch.tensor([4.203220, 1.190730, 1.469980]).to(pos.device)
        pos_min = torch.tensor([ -1.056510, -1.190730, 0.000000]).to(pos.device)

        node_pos = (pos - pos_min.reshape(-1,3)) / (pos_max.reshape(-1,3) - pos_min.reshape(-1,3))

        return node_pos

    def scale_centroid(self, centroid):
        pos_max = torch.tensor([4.202627, 1.189788, 1.469913]).to(centroid.device)
        pos_min = torch.tensor([-1.056437, -1.189788, 0.001710]).to(centroid.device)

        centroid = torch.nan_to_num(centroid, nan=0.0)

        scale_range = pos_max - pos_min
        scale_range[scale_range == 0] = 1.0

        centroid = (centroid - pos_min) / scale_range

        return centroid

    def unscale_pos(self, node_pos):
        pos_max = torch.tensor([4.203220, 1.190730, 1.469980]).to(node_pos.device)
        pos_min = torch.tensor([ -1.056510, -1.190730, 0.000000]).to(node_pos.device)

        centroid_max = torch.tensor([4.202627, 1.189788, 1.469913]).to(node_pos.device)
        centroid_min = torch.tensor([ -1.056437, -1.189788, 0.001710]).to(node_pos.device)

        pos_part = node_pos[... , :3]
        centroid_part = node_pos[... , 3:]

        pos_part = pos_part * (pos_max - pos_min) + pos_min
        centroid_part = centroid_part * (centroid_max - centroid_min) + centroid_max

        noscale_node_pos = torch.cat([pos_part, centroid_part], dim=-1)

        return noscale_node_pos

    def __getitem__(self, item):
        true_idx = item % len(self.dataloc)
        input, name = self.get_singel(true_idx)
        return input, name
