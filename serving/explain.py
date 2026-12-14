"""Score reasons: the exact split of a score into parts (stage B-3, 「SPiKE 추천 이유 설명 설계서」 2.1, 4.1, 4.2).

A bundle's explain/ folder (mySPiKE tools/export_explain.py, next to export/) holds the parts its final vectors are
made of, with the model's attention weights and length factors fixed (constants of the trained model per node):

    E0 = own + text                                     every KG node (items, then aux nodes)
    E_k[h] = sum over the edges e = (h, t, r):          k = 1, 2; the channels split into H blocks (heads)
             coef[e, k] (per head) * (E_{k-1}[t] * relation[r - 1])
    item vector  I = own + E1 + E2
    user vector  U = user_own + sum_j w_j E0[j] / m1 + sum_j w_j E1[j] / m2      (j: the user's train items)

So a score U . I_b is a sum of parts, exactly (4.2):

    user_id         own (U's own vector . I_b); per liked item j its record part w_j/m1 E0[j] . I_b and per
                    edge j -> t its path part w_j/m2 msg_1(e) . I_b (t: an attribute, or an item for comics'
                    similar_book). own + records + paths = the score
    user_items      U = sum_k w_k I_k (the weighted mean, request.basis_of): per given item k its own part
                    w_k own[k] . I_b and per edge k -> t its path part w_k (msg_1(e) + msg_2(e)) . I_b. They add
                    up to the score; there is no user own part
    viewing_item    the same with the one item, weight 1
    item side       the same score split by the recommended item's parts: U . own[b] and per edge b -> t
                    U . (msg_1(e) + msg_2(e)): which of b's attributes the user's vector meets

query_vector and the score-only extra items are not split (decision 14): there is nothing to split them by.

load_parts() reads the folder and checks it before anything is split: its format, its model version and the export/
file hashes it was checked against must be the bundle's, its files must have their hashes and shapes, and the users
and items of the bundle's sample users must come back from the parts within TOLERANCE. A bundle without the folder
has no reasons (None).
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
TOLERANCE = 1e-5                  # largest |vector from the parts - the bundle's vector| (export_explain checks 1e-5)
VECTOR_FILES = ("entity_own.f32", "entity_text.f32", "entity_hop1.f32", "relation_emb.f32", "user_own.f32",
                "user_norm.f32", "edge_coef.f32")
FILES = (*VECTOR_FILES, "edges.i32", "train_items.txt")
GROUPS = ("user_own", "record_own", "record_text", "attribute_own", "attribute_text", "second_hop")   # groups()


class ExplainError(Exception):
    """The explain/ folder cannot be used with this bundle."""


def file_hash(path: Path) -> str:
    """'sha256:<hex>', as mySPiKE writes it."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


@dataclass
class Parts:
    """The explain/ files (float32 as stored; the splits compute in float64)."""
    own: np.ndarray               # [entities, dim]
    text: np.ndarray              # [entities, dim]
    hop1: np.ndarray              # [entities, dim]  E1
    edges: np.ndarray             # [edges, 3] int64: head, tail, edge type
    coef: np.ndarray              # [edges, 2, heads]
    relation: np.ndarray          # [edge types, dim]; edge type r uses row r - 1
    user_own: np.ndarray          # [users, dim]
    user_norm: np.ndarray         # [users, 2]  m1, m2
    train: list                   # user row -> (item rows, weights): each row once, weight = times listed / count
    manifest: dict

    def __post_init__(self):
        self.e0 = self.own + self.text
        self.heads = self.coef.shape[2]
        order = np.argsort(self.edges[:, 0], kind="stable")          # the edges by head node
        self.by_head = order
        self.head_start = np.searchsorted(self.edges[order, 0], np.arange(len(self.own) + 1))

    def out_edges(self, node: int) -> np.ndarray:
        """The edges whose head is `node` (the ones its E_k sums over), in file order."""
        return self.by_head[self.head_start[node]:self.head_start[node + 1]]

    def messages(self, edges: np.ndarray, k: int, source: np.ndarray | None = None) -> np.ndarray:
        """msg_k(e) for the given edges (k = 1, 2): [edges, dim] float64. `source` in place of E_{k-1} gives the
        message of that part of it (msg_1 is linear in E0 = own + text, so its own and text messages add up)."""
        e = self.edges[edges]
        if source is None:
            source = self.e0 if k == 1 else self.hop1
        v = source[e[:, 1]].astype(np.float64) * self.relation[e[:, 2] - 1]
        m, dim = v.shape
        return (v.reshape(m, self.heads, dim // self.heads)
                * self.coef[edges, k - 1, :, None]).reshape(m, dim)

    def item_vector(self, node: int) -> np.ndarray:
        e = self.out_edges(node)
        return self.own[node].astype(np.float64) + (self.messages(e, 1) + self.messages(e, 2)).sum(0)

    def user_vector(self, user: int) -> np.ndarray:
        rows, w = self.train[user]
        m1, m2 = self.user_norm[user].astype(np.float64)
        return (self.user_own[user].astype(np.float64) + (w[:, None] * self.e0[rows]).sum(0) / m1
                + (w[:, None] * self.hop1[rows]).sum(0) / m2)


def read_train(file: Path, n_users: int) -> list:
    lines = file.read_text(encoding="utf-8").splitlines()
    if len(lines) != n_users:
        raise ExplainError(f"train_items.txt가 {len(lines):,}줄입니다 (사용자 {n_users:,}명)")
    out = []
    for line in lines:
        listed = np.array([int(x) for x in line.split()], dtype=np.int64)
        rows, counts = np.unique(listed, return_counts=True)
        out.append((rows, counts / max(len(listed), 1)))
    return out


def load_parts(bundle) -> Parts | None:
    """The bundle's explain/ folder, checked (module docstring), or None when the bundle has none (ExplainError)."""
    folder = Path(bundle.folder).parent / "explain"
    if not (folder / "manifest.json").is_file():
        return None
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if m.get("formatVersion") != FORMAT_VERSION:
        raise ExplainError(f"explain/의 formatVersion이 {m.get('formatVersion')}입니다 ({FORMAT_VERSION}만 읽습니다)")
    if m.get("modelVersion") != bundle.model_version:
        raise ExplainError(f"explain/의 modelVersion {m.get('modelVersion')}이 번들의 {bundle.model_version}이 아닙니다")
    theirs = m.get("bundle", {}).get("sha256", {})
    ours = bundle.manifest.get("sha256", {})
    if not theirs or any(ours.get(name) != h for name, h in theirs.items()):
        raise ExplainError("explain/가 확인한 export/ 파일의 해시가 번들과 다릅니다 (다른 번들에서 만든 explain/)")
    for name in FILES:
        if not (folder / name).is_file() or file_hash(folder / name) != m.get("sha256", {}).get(name):
            raise ExplainError(f"explain/{name}이 없거나 manifest의 해시와 다릅니다")
    rows, dim, heads = m["rows"], m["dim"], m["heads"]
    n_items, n_users = len(bundle.item_ids), len(bundle.user_ids)
    if (rows["items"], rows["users"], dim) != (n_items, n_users, bundle.items.shape[1]):
        raise ExplainError(f"explain/의 크기 (상품 {rows['items']:,}, 사용자 {rows['users']:,}, 차원 {dim})가 번들과 다릅니다")
    if rows["aux"] != len(bundle.auxs) or rows["edgeTypes"] != 2 * len(bundle.relations):
        raise ExplainError(f"explain/의 aux {rows['aux']:,}개, 간선 종류 {rows['edgeTypes']}가 번들의 auxs.csv, "
                           f"relations.csv와 맞지 않습니다")
    shapes = {"entity_own.f32": (rows["entities"], dim), "entity_text.f32": (rows["entities"], dim),
              "entity_hop1.f32": (rows["entities"], dim), "relation_emb.f32": (rows["edgeTypes"], dim),
              "user_own.f32": (n_users, dim), "user_norm.f32": (n_users, 2), "edge_coef.f32": (rows["edges"], 2, heads)}
    arrays = {}
    for name, shape in shapes.items():
        flat = np.fromfile(folder / name, dtype="<f4")
        if flat.size != int(np.prod(shape)):
            raise ExplainError(f"explain/{name}의 크기가 {shape}와 맞지 않습니다")
        arrays[name] = flat.reshape(shape)
    edges = np.fromfile(folder / "edges.i32", dtype="<i4")
    if edges.size != rows["edges"] * 3:
        raise ExplainError("explain/edges.i32의 크기가 manifest의 간선 수와 맞지 않습니다")
    parts = Parts(arrays["entity_own.f32"], arrays["entity_text.f32"], arrays["entity_hop1.f32"],
                  edges.reshape(-1, 3).astype(np.int64), arrays["edge_coef.f32"], arrays["relation_emb.f32"],
                  arrays["user_own.f32"], arrays["user_norm.f32"], read_train(folder / "train_items.txt", n_users), m)
    check_parts(parts, bundle)
    return parts


def check_parts(parts: Parts, bundle) -> None:
    """The sample users' vectors and their top items' vectors, rebuilt from the parts, must be the bundle's."""
    users = sorted({s.user_row for s in bundle.samples}) or [0]
    items = sorted({s.item_row for s in bundle.samples}) or [0]
    worst = max([float(np.abs(parts.user_vector(u) - bundle.users[u]).max()) for u in users]
                + [float(np.abs(parts.item_vector(i) - bundle.items[i]).max()) for i in items])
    if worst > TOLERANCE:
        raise ExplainError(f"explain/의 부분으로 다시 만든 벡터가 번들과 다릅니다 (최대 차이 {worst:.2e})")


@dataclass
class Split:
    """A score split into parts (module docstring). Rows are bundle item rows; t is a KG node row (an item row, or
    the number of items + an auxs.csv row); r is the edge type."""
    item: int
    score: float
    own: float                    # user_id: the user's own vector's part; else 0
    records: dict                 # liked / given item row -> its own part (user_id: w/m1 E0 . I_b; else w own . I_b)
    paths: dict                   # (liked item row, t, r) -> its part
    item_own: float               # item side: U . own[b]
    item_paths: dict              # item side: (t, r) -> U . (msg_1 + msg_2) of the edge b -> t

    def total(self) -> float:
        return self.own + sum(self.records.values()) + sum(self.paths.values())

    def item_total(self) -> float:
        return self.item_own + sum(self.item_paths.values())

    def liked(self) -> dict:
        """Liked / given item row -> its whole part (its own part and its paths)."""
        out = dict(self.records)
        for (j, _, _), p in self.paths.items():
            out[j] = out.get(j, 0.0) + p
        return out


class Explainer:
    def __init__(self, bundle, parts: Parts):
        self.bundle, self.parts = bundle, parts

    def item_side(self, vector: np.ndarray, b: int) -> tuple:
        """(U . own[b], {(t, r): U . (msg_1 + msg_2)}) for the recommended item b."""
        p = self.parts
        e = p.out_edges(b)
        parts = (p.messages(e, 1) + p.messages(e, 2)) @ vector
        edges = p.edges[e]
        found = {}
        for (t, r), v in zip(edges[:, 1:].tolist(), parts.tolist()):
            found[(t, r)] = found.get((t, r), 0.0) + v
        return float(p.own[b].astype(np.float64) @ vector), found

    def split_user(self, user: int, b: int) -> Split:
        """A training user's score for item b (basis user_id)."""
        p = self.parts
        item = self.bundle.items[b]
        rows, w = p.train[user]
        m1, m2 = p.user_norm[user].astype(np.float64)
        records = dict(zip(rows.tolist(), (w * (p.e0[rows].astype(np.float64) @ item) / m1).tolist()))
        paths = {}
        for j, wj in zip(rows.tolist(), w.tolist()):
            e = p.out_edges(j)
            if e.size:
                values = wj / m2 * (p.messages(e, 1) @ item)
                for (t, r), v in zip(p.edges[e][:, 1:].tolist(), values.tolist()):
                    paths[(j, t, r)] = paths.get((j, t, r), 0.0) + v
        vector = self.bundle.users[user]
        item_own, item_paths = self.item_side(vector, b)
        return Split(b, float(vector @ item), float(p.user_own[user].astype(np.float64) @ item), records, paths,
                     item_own, item_paths)

    def split_items(self, rows, weights, b: int) -> Split:
        """The score of item b for the weighted mean of the given items' vectors (basis user_items; viewing_item is
        the one item with weight 1). `weights` as request.basis_of takes them (None: equal)."""
        p = self.parts
        rows = np.asarray(rows, dtype=np.int64)
        w = np.ones(len(rows)) if weights is None else np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        item = self.bundle.items[b]
        records, paths = {}, {}
        for k, wk in zip(rows.tolist(), w.tolist()):
            records[k] = records.get(k, 0.0) + wk * float(p.own[k].astype(np.float64) @ item)
            e = p.out_edges(k)
            if e.size:
                values = wk * ((p.messages(e, 1) + p.messages(e, 2)) @ item)
                for (t, r), v in zip(p.edges[e][:, 1:].tolist(), values.tolist()):
                    paths[(k, t, r)] = paths.get((k, t, r), 0.0) + v
        vector = np.average(self.bundle.items[rows], axis=0, weights=w)
        item_own, item_paths = self.item_side(vector, b)
        return Split(b, float(vector @ item), 0.0, records, paths, item_own, item_paths)

    def groups(self, b: int, user: int | None = None, rows=None, weights=None) -> dict:
        """Item b's score split into the groups of the design's 2.3 (the detail screen): the user's own vector,
        the records' own and text parts, the first hop's own and text parts (the attributes the liked items lead to),
        and the second hop (user_items, viewing_item: the given items' msg_2, not split further). For a training
        user (user) or given items (rows, weights as split_items takes them). They add up to the score."""
        p = self.parts
        item = self.bundle.items[b].astype(np.float64)
        out = dict.fromkeys(GROUPS, 0.0)
        if user is not None:
            rows, w = p.train[user]
            m1, m2 = p.user_norm[user].astype(np.float64)
            out["user_own"] = float(p.user_own[user].astype(np.float64) @ item)
            out["record_own"] = float(w @ (p.own[rows].astype(np.float64) @ item)) / m1
            out["record_text"] = float(w @ (p.text[rows].astype(np.float64) @ item)) / m1
            scale = w / m2
        else:
            rows = np.asarray(rows, dtype=np.int64)
            w = np.ones(len(rows)) if weights is None else np.asarray(weights, dtype=np.float64)
            w = w / w.sum()
            out["record_own"] = float(w @ (p.own[rows].astype(np.float64) @ item))
            scale = w
        for j, s in zip(rows.tolist(), scale.tolist()):
            e = p.out_edges(j)
            if e.size:
                out["attribute_own"] += s * float((p.messages(e, 1, p.own) @ item).sum())
                out["attribute_text"] += s * float((p.messages(e, 1, p.text) @ item).sum())
                if user is None:
                    out["second_hop"] += s * float((p.messages(e, 2) @ item).sum())
        return out
