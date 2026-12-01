"""Train EAGLE directly from the packaged firm-year graph."""

import argparse
from array import array
from contextlib import contextmanager, nullcontext
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import ArpackNoConvergence, eigsh
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import Batch, Data

from model import EAGLE, info_nce


HERE = Path(__file__).resolve().parent
SPLITS = {"train": "train_mask", "validation": "val_mask", "test": "test_mask"}

# Motif index for the six possible arcs in order 0→1, 0→2, 1→0,
# 1→2, 2→0, 2→1. The channel order is 030C, 120C, 210, 300, 030T,
# 120U, 120D, 021D, 021C, 021U, 111D, 111U, 201. -1 is disconnected.
TRIAD_CHANNEL = (
    -1, -1, -1, 7, -1, -1, 8, 10, -1, 8, 9, 4, 7, 10, 4, 6,
    -1, 8, -1, 10, 9, 11, 11, 12, 8, 0, 11, 1, 4, 1, 5, 2,
    -1, 9, 8, 4, 8, 11, 0, 1, -1, 11, 11, 5, 10, 12, 1, 2,
    7, 4, 10, 6, 4, 5, 1, 2, 10, 1, 12, 2, 6, 2, 2, 3,
)


def read_graph(path):
    with np.load(path, allow_pickle=False) as archive:
        graph = {name: archive[name] for name in archive.files}
    src, dst = graph["edge_index"]
    n = len(graph["x"])
    centers = graph["center_nodes"]
    if src.min() < 0 or dst.min() < 0 or src.max() >= n or dst.max() >= n:
        raise ValueError("Edge endpoint outside the graph")
    if not np.array_equal(graph["year"][src], graph["year"][dst]):
        raise ValueError("Expected a graph with edges within reporting years")
    if not all(np.isfinite(graph[field]).all() for field in ("x", "edge_attr", "edge_weight")):
        raise ValueError("Nonfinite financial or edge input")
    if not np.array_equal(centers, np.flatnonzero(graph["center_mask"])):
        raise ValueError("Center rows and center mask disagree")
    masks = [graph[name] for name in SPLITS.values()]
    if not np.array_equal(np.stack(masks).sum(0), graph["center_mask"]):
        raise ValueError("Split masks must partition the center nodes")
    for name, years in zip(SPLITS.values(), ((2018, 2019, 2020, 2021), (2022,), (2023,))):
        mask = graph[name]
        if tuple(np.unique(graph["year"][mask])) != years or set(graph["y"][mask]) != {0, 1}:
            raise ValueError(f"Unexpected years or class labels in {name}")
    return graph


class FullTwoHop:
    def __init__(self, graph):
        self.graph = graph
        self.src, self.dst = graph["edge_index"]
        n = len(graph["x"])
        order = np.argsort(self.src, kind="stable")
        ptr = np.r_[0, np.bincount(self.src, minlength=n).cumsum()]
        # Store one entry per original edge, including parallel edges.
        self.outgoing = sparse.csr_matrix((order, self.dst[order], ptr), shape=(n, n))
        weak = sparse.csr_matrix((np.ones(len(order), dtype=np.int32), (self.src, self.dst)), shape=(n, n))
        self.weak = (weak + weak.T).tocsr()
        self.cache = {}

    def indices(self, center):
        ptr = self.weak.indptr
        first = self.weak.indices[ptr[center]:ptr[center + 1]]
        nodes = np.union1d(np.r_[center, first], self.weak[first].indices)
        candidates = self.outgoing[nodes].data
        edge_ids = np.sort(candidates[np.isin(self.dst[candidates], nodes)])
        return nodes, edge_ids

    def __getitem__(self, center):
        if center in self.cache:
            return self.cache[center]
        nodes, edge_ids = self.indices(center)
        edges = np.searchsorted(nodes, self.graph["edge_index"][:, edge_ids])
        c = int(np.searchsorted(nodes, center))
        n = len(nodes)
        adj = sparse.csr_matrix((np.ones(len(edge_ids)), (edges[0], edges[1])), shape=(n, n))
        distances = [
            shortest_path(a, directed=True, unweighted=True, indices=c)
            for a in (adj.T.tocsr(), adj)
        ]
        roles = [np.where(np.isfinite(d), np.minimum(d, 6), -1).astype(np.int8) for d in distances]
        pos = np.zeros((n, 32), dtype=np.float32)
        width = min(n - 2, pos.shape[1])
        if width > 0:
            weak = adj + adj.T
            degree = np.asarray(weak.sum(axis=1)).ravel().clip(1) ** -0.5
            scale = sparse.diags(degree)
            try:
                _, vectors = eigsh(scale @ weak @ scale, k=width, which="LA",
                                   v0=np.random.default_rng(center).standard_normal(n))
            except ArpackNoConvergence as error:
                vectors = error.eigenvectors
            if vectors is not None and vectors.size:
                norms = np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-12)
                pos[:, :vectors.shape[1]] = vectors / norms
        result = Data(
            num_nodes=n, edge_index=torch.from_numpy(edges), pos=torch.from_numpy(pos),
            inward=torch.from_numpy(roles[0]), outward=torch.from_numpy(roles[1]),
            center=torch.arange(n) == c, node_type=torch.from_numpy(self.graph["node_type"][nodes]),
            edge_attr=torch.from_numpy(self.graph["edge_attr"][edge_ids]),
        )
        self.cache[center] = result
        return result


def key_view(query):
    keep_node = (torch.rand(query.num_nodes) >= 0.1) | query.center
    src, dst = query.edge_index
    keep_edge = keep_node[src] & keep_node[dst] & (torch.rand(src.numel()) >= 0.1)
    new_ids = keep_node.long().cumsum(0) - 1
    return Data(
        num_nodes=int(keep_node.sum()), edge_index=new_ids[query.edge_index[:, keep_edge]],
        edge_attr=query.edge_attr[keep_edge], pos=query.pos[keep_node],
        inward=query.inward[keep_node], outward=query.outward[keep_node],
        center=query.center[keep_node], node_type=query.node_type[keep_node],
    )


def motif_matrices(graph, centers):
    """Compute the original normalized weighted co-occurrence operators."""
    years = graph["year"]
    src, dst = graph["edge_index"]
    weight = graph["edge_weight"]
    if weight.max() > 1:
        weight = weight / np.float32(100)
    weight = weight.clip(0, 1)
    valid = np.isin(years[src], np.unique(years[centers])) & (src != dst) & (weight > 0)
    outgoing = [{} for _ in years]
    neighbors = [set() for _ in years]
    for u, v, w in zip(src[valid].tolist(), dst[valid].tolist(), weight[valid].tolist()):
        outgoing[u][v] = max(w, outgoing[u].get(v, 0))
        neighbors[u].add(v)
        neighbors[v].add(u)
    center_index = {int(node): i for i, node in enumerate(centers)}
    indices = [array("i") for _ in range(13)]
    columns = [array("i") for _ in range(13)]
    values = [array("d") for _ in range(13)]
    for u, adjacent in enumerate(neighbors):
        if len(adjacent) < 2:
            continue
        for v, w in itertools.combinations(sorted(adjacent), 2):
            listed = u in center_index, v in center_index, w in center_index
            if sum(listed) < 2 or (u > v and w in neighbors[v]):
                continue
            arcs = (outgoing[u].get(v, 0), outgoing[u].get(w, 0),
                    outgoing[v].get(u, 0), outgoing[v].get(w, 0),
                    outgoing[w].get(u, 0), outgoing[w].get(v, 0))
            code = sum(1 << i for i, edge in enumerate(arcs) if edge)
            channel = TRIAD_CHANNEL[code]
            observed = [edge for edge in arcs if edge]
            score = math.prod(observed) ** (1 / len(observed))
            if not all(listed):
                mediator = (u, v, w)[listed.index(False)]
                score /= max(1, len(neighbors[mediator])) ** 0.5
            found = [center_index[node] for node in (u, v, w) if node in center_index]
            for i, j in itertools.permutations(found, 2):
                indices[channel].append(i)
                columns[channel].append(j)
                values[channel].append(score)

    operators = []
    for i, j, w in zip(indices, columns, values):
        a = sparse.coo_matrix((np.asarray(w), (np.asarray(i), np.asarray(j))),
                              shape=(len(centers), len(centers))).tocsr()
        degree = np.asarray(a.sum(axis=1)).ravel()
        norm = np.zeros_like(degree)
        np.power(degree, -0.5, out=norm, where=degree > 0)
        scale = sparse.diags(norm)
        # The established implementation returns -D^-1/2 A D^-1/2.
        operators.append((-scale @ a.T @ scale).tocsr().astype(np.float32))
    return operators


def to_torch(matrix, device):
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr), torch.from_numpy(matrix.indices),
        torch.from_numpy(matrix.data), size=matrix.shape, device=device,
    )


@contextmanager
def replay_batch_norm(module):
    """Keep checkpoint replay from updating running statistics a second time."""
    buffers = []
    for layer in module.modules():
        if isinstance(layer, nn.BatchNorm1d):
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                value = getattr(layer, name)
                buffers.append((layer, name, value))
                setattr(layer, name, value.clone())
    try:
        yield
    finally:
        for layer, name, original in buffers:
            setattr(layer, name, original)


def encode(model, neighborhoods, centers, batch_size, device, contrastive=False):
    def encode_batch(rows):
        query = [neighborhoods[i] for i in rows.tolist()]
        primary = model.local(Batch.from_data_list(query).to(device))
        if contrastive:
            view = Batch.from_data_list([key_view(graph) for graph in query]).to(device)
            return primary, model.local(view)
        return primary

    positions = torch.as_tensor(centers, device=device)
    batches = list(positions.split(batch_size))
    if contrastive and len(batches) > 1 and batches[-1].numel() == 1:
        batches[-2:] = [torch.cat(batches[-2:])]
    if not contrastive:
        return torch.cat([encode_batch(rows) for rows in batches])
    results = [
        checkpoint(encode_batch, rows, use_reentrant=False,
                   context_fn=lambda: (nullcontext(), replay_batch_norm(model.local)))
        for rows in batches
    ]
    return tuple(torch.cat(parts) for parts in zip(*results))


def validation_threshold(y, p):
    order = np.argsort(-p, kind="stable")
    thresholds = np.unique(np.r_[0.0, 0.5, 1.0, p])
    selected = np.searchsorted(-p[order], -thresholds, side="right")
    tp = np.r_[0, y[order].cumsum()][selected]
    fp = selected - tp
    fn, tn = y.sum() - tp, len(y) - y.sum() - fp
    scores = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    best = thresholds[scores == scores.max()]
    return float(best[np.argmin(np.abs(best - 0.5))])


def evaluate(y, p, threshold):
    labels = p >= threshold
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "f1_macro": f1_score(y, labels, average="macro"),
        "auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "mcc": matthews_corrcoef(y, labels),
        "ks": float((tpr - fpr).max()),
    }


def train_seed(seed, args, graph, splits, neighborhoods, device):
    torch.manual_seed(seed)
    output = args.out / f"seed_{seed}"
    output.mkdir(parents=True)
    model = EAGLE(financial_dim=graph["x"].shape[1], edge_dim=graph["edge_attr"].shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    train, val, test = (splits[name] for name in SPLITS)
    centers, financial, y, motifs = train
    targets = torch.as_tensor(y, dtype=torch.float32, device=device)
    pos_weight = ((targets == 0).sum() / targets.sum()).float()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best = None

    @torch.no_grad()
    def probability(partition):
        model.eval()
        nodes, finance, _, operators = partition
        vectors = encode(model, neighborhoods, nodes, args.batch_size, device)
        return model(finance, vectors, operators).sigmoid().cpu().numpy()

    checkpoint_path = output / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        q, k = encode(model, neighborhoods, centers, args.batch_size, device, contrastive=True)
        classification = criterion(model(financial, q, motifs), targets)
        regularization = info_nce(q, k)
        loss = classification + 0.001 * regularization
        if not torch.isfinite(loss):
            raise FloatingPointError("The training loss is nonfinite")
        loss.backward()
        optimizer.step()
        schedule.step()

        p = probability(val)
        threshold = validation_threshold(val[2], p)
        metrics = evaluate(val[2], p, threshold)
        print(f"seed={seed} epoch={epoch:03d} loss={loss.item():.5f} "
              f"validation_f1_macro={metrics['f1_macro']:.5f}", flush=True)
        if epoch >= min(10, args.epochs) and (best is None or metrics["f1_macro"] > best["validation"]["f1_macro"]):
            best = {"seed": seed, "selected_epoch": epoch, "validation_threshold": threshold,
                    "validation": metrics}
            torch.save(model.state_dict(), checkpoint_path)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    p = probability(test)
    best["test"] = evaluate(test[2], p, best["validation_threshold"])
    (output / "metrics.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(output / "test_predictions.npz", node_id=test[0], labels=test[2], probabilities=p)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "graph.npz")
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32, help="Number of ego graphs per encoder batch")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Validate packaged graph data only")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.threads < 1:
        parser.error("Use --epochs >= 1, --batch-size >= 2, and --threads >= 1")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    torch.set_num_threads(args.threads)
    graph = read_graph(args.data)
    print(f"Graph: {len(graph['x']):,} nodes, {graph['edge_index'].shape[1]:,} directed edges", flush=True)
    for name, mask_name in SPLITS.items():
        labels = graph["y"][graph[mask_name]]
        print(f"{name}: {len(labels):,} centers ({int(labels.sum()):,} positive)", flush=True)
    if args.check:
        return

    for seed in args.seeds:
        if (args.out / f"seed_{seed}").exists():
            parser.error(f"Output already exists for seed {seed}; choose a new --out")
    device = torch.device("cpu")
    splits = {}
    neighborhoods = FullTwoHop(graph)
    with threadpool_limits(limits=1, user_api="blas"):
        for name, mask_name in SPLITS.items():
            centers = np.flatnonzero(graph[mask_name])
            print(f"Preparing motif operators and full two-hop neighborhoods for {name}", flush=True)
            operators = [to_torch(matrix, device) for matrix in motif_matrices(graph, centers)]
            for i, center in enumerate(centers, 1):
                neighborhoods[int(center)]
                if i % 1000 == 0 or i == len(centers):
                    print(f"  {name}: {i:,}/{len(centers):,} neighborhoods", flush=True)
            splits[name] = centers, torch.from_numpy(graph["x"][centers]).to(device), graph["y"][centers], operators
    for seed in args.seeds:
        train_seed(seed, args, graph, splits, neighborhoods, device)


if __name__ == "__main__":
    main()
