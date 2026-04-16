"""
STING: Phương Pháp Lưới Thông Tin Thống Kê cho Khai Phá Dữ Liệu Không Gian
============================================================================
Cài đặt dựa trên:
  Wang, W., Yang, J., & Muntz, R. (1997).
  STING: A Statistical Information Grid Approach to Spatial Data Mining.
  VLDB'97, Athens, Greece.
"""

import math
import numpy as np
from scipy import stats
from collections import deque, Counter
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import warnings

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  HẰNG SỐ & CẤU TRÚC DỮ LIỆU
# ─────────────────────────────────────────────────────────────────────────────

DISTRIBUTION_NORMAL      = "normal"
DISTRIBUTION_UNIFORM     = "uniform"
DISTRIBUTION_EXPONENTIAL = "exponential"
DISTRIBUTION_NONE        = "NONE"

CONFLICT_THRESHOLD = 0.05   # ngưỡng t, Phần 3.2

# Hằng số nhỏ f dùng trong công thức khoảng cách d = max(l, sqrt(f/(π·c))).
# Bài báo gọi đây là "một hằng số nhỏ được STING thiết lập (không thay đổi
# giữa các truy vấn)". Chúng ta dùng f = 1.0 làm giá trị mặc định hợp lý.
_F_CONSTANT = 1.0


@dataclass
class CellStats:
    """
    Tóm tắt thống kê cho từng ô (Phần 3.1).

    Độc lập với thuộc tính
    ----------------------
    n    – số đối tượng trong ô này

    Phụ thuộc vào thuộc tính (một thuộc tính số)
    ---------------------------------------------
    m    – giá trị trung bình của thuộc tính
    s    – độ lệch chuẩn (tổng thể, ddof=0)
    vmin – giá trị thuộc tính nhỏ nhất
    vmax – giá trị thuộc tính lớn nhất
    dist – kiểu phân phối (NORMAL | UNIFORM | EXPONENTIAL | NONE)
    """
    n:    int   = 0
    m:    float = 0.0
    s:    float = 0.0
    vmin: float = math.inf
    vmax: float = -math.inf
    dist: str   = DISTRIBUTION_NONE


@dataclass
class GridCell:
    """Một ô hình chữ nhật trong phân cấp STING."""
    level:    int                            # 1 = gốc (thô nhất)
    row:      int                            # chỉ số hàng tại mức này
    col:      int                            # chỉ số cột tại mức này
    x_lo:     float = 0.0                   # giới hạn không gian
    x_hi:     float = 0.0
    y_lo:     float = 0.0
    y_hi:     float = 0.0
    stats:    CellStats = field(default_factory=CellStats)
    children: List["GridCell"] = field(default_factory=list)
    parent:   Optional["GridCell"] = None
    relevant: bool = False                  # được thiết lập trong quá trình xử lý truy vấn


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PHÂN CẤP STING  (Phần 3)
# ─────────────────────────────────────────────────────────────────────────────

class STINGHierarchy:
    """
    Xây dựng và lưu trữ lưới thống kê phân cấp (Phần 3).

    Tham số
    -------
    n_levels : int
        Độ sâu của phân cấp. Mức 1 = gốc (toàn bộ không gian);
        mức n_levels = lá (ô mịn nhất).
    branch : int
        Số ô trên mỗi chiều không gian mỗi bước mức (mặc định 2 → mỗi ô
        có branch² = 4 ô con, như trong bài báo).
    dist_test_alpha : float
        Mức ý nghĩa α cho kiểm định χ²-goodness-of-fit dùng để suy ra
        kiểu phân phối của các ô lá (Phần 3.2).
    """

    def __init__(self, n_levels: int = 5, branch: int = 2,
                 dist_test_alpha: float = 0.05):
        self.n_levels        = n_levels
        self.branch          = branch
        self.dist_test_alpha = dist_test_alpha
        self.root:   Optional[GridCell]    = None
        self.leaves: List[GridCell]        = []
        # _levels[0] = mức lá (mịn nhất), _levels[-1] = mức gốc (thô nhất)
        self._levels: List[List[List[GridCell]]] = []

    # ------------------------------------------------------------------ #
    # 2.1  Xây dựng khung phân cấp (phân vùng không gian)                #
    # ------------------------------------------------------------------ #

    def _build_skeleton(self,
                        x_lo: float, x_hi: float,
                        y_lo: float, y_hi: float) -> None:
        """Tạo tất cả đối tượng GridCell và liên kết cha↔con."""
        self._levels = []

        # Xây từ mịn nhất (n_levels) đến thô nhất (mức 1).
        # 'lvl' chạy từ n_levels xuống 1; side = branch^(lvl-1)
        for lvl in range(self.n_levels, 0, -1):
            side = self.branch ** (lvl - 1)   # số ô trên mỗi trục
            dx   = (x_hi - x_lo) / side
            dy   = (y_hi - y_lo) / side
            hier_level_idx = self.n_levels - lvl   # 0 = mịn nhất

            cells_at_level: List[List[GridCell]] = []
            for r in range(side):
                row_cells: List[GridCell] = []
                for c in range(side):
                    cell = GridCell(
                        level = hier_level_idx + 1,   # đánh số từ 1, 1 = gốc
                        row   = r,
                        col   = c,
                        x_lo  = x_lo + c * dx,
                        x_hi  = x_lo + (c + 1) * dx,
                        y_lo  = y_lo + r * dy,
                        y_hi  = y_lo + (r + 1) * dy,
                    )
                    row_cells.append(cell)
                cells_at_level.append(row_cells)
            self._levels.append(cells_at_level)   # chỉ số 0 = mịn nhất

        # Liên kết cha ↔ con (mịn → thô)
        for lv in range(len(self._levels) - 1):
            fine_grid   = self._levels[lv]
            coarse_grid = self._levels[lv + 1]
            fine_side   = len(fine_grid)
            coarse_side = len(coarse_grid)
            ratio       = fine_side // coarse_side   # = branch

            for pr in range(coarse_side):
                for pc in range(coarse_side):
                    parent_cell = coarse_grid[pr][pc]
                    for dr in range(ratio):
                        for dc in range(ratio):
                            child_cell = fine_grid[pr * ratio + dr][pc * ratio + dc]
                            child_cell.parent = parent_cell
                            parent_cell.children.append(child_cell)

        self.root   = self._levels[-1][0][0]
        self.leaves = [cell for row in self._levels[0] for cell in row]

    # ------------------------------------------------------------------ #
    # 2.2  Fit: tính thống kê cho mỗi ô  (Phần 3.2)                     #
    # ------------------------------------------------------------------ #

    def fit(self, X: np.ndarray, attr: np.ndarray) -> None:
        """
        Xây dựng phân cấp lưới và tính thống kê cho từng ô.

        Tham số
        -------
        X    : mảng float (N, 2) – tọa độ không gian (x, y)
        attr : mảng float (N,)   – thuộc tính số cần khai phá
        """
        x_lo, x_hi = float(X[:, 0].min()), float(X[:, 0].max())
        y_lo, y_hi = float(X[:, 1].min()), float(X[:, 1].max())
        # Bộ đệm nhỏ đảm bảo các điểm biên rơi vào trong ô lá
        eps   = 1e-9
        x_lo -= eps
        y_lo -= eps

        self._build_skeleton(x_lo, x_hi, y_lo, y_hi)

        # ---- Bước 1: thống kê lá tính trực tiếp từ dữ liệu thô ---- #
        for leaf in self.leaves:
            mask = (
                (X[:, 0] >= leaf.x_lo) & (X[:, 0] < leaf.x_hi) &
                (X[:, 1] >= leaf.y_lo) & (X[:, 1] < leaf.y_hi)
            )
            vals = attr[mask]
            st   = leaf.stats
            st.n = int(mask.sum())
            if st.n > 0:
                st.m    = float(vals.mean())
                st.s    = float(vals.std(ddof=0))   # độ lệch chuẩn tổng thể
                st.vmin = float(vals.min())
                st.vmax = float(vals.max())
                st.dist = self._infer_distribution(vals)
            else:
                st.m    = 0.0
                st.s    = 0.0
                st.vmin = math.inf
                st.vmax = -math.inf
                st.dist = DISTRIBUTION_NONE

        # ---- Bước 2: lan truyền thống kê từ dưới lên trên ---- #
        # _levels[0] = mịn nhất; lặp lên trên (_levels[1], [2], …)
        for lv in range(1, len(self._levels)):
            for row in self._levels[lv]:
                for cell in row:
                    self._aggregate_stats(cell)

    # ------------------------------------------------------------------ #
    # 2.3  Suy ra phân phối qua kiểm định χ²-goodness-of-fit (Phần 3.2) #
    # ------------------------------------------------------------------ #

    def _infer_distribution(self, vals: np.ndarray) -> str:
        """
        Kiểm định từng phân phối ứng viên bằng kiểm định χ²-GoF.
        Trả về phân phối đầu tiên không bị bác bỏ tại
        self.dist_test_alpha; trả về NONE nếu không có phân phối nào đạt.
        """
        if len(vals) < 8:
            return DISTRIBUTION_NONE

        for dist_name in (DISTRIBUTION_NORMAL,
                          DISTRIBUTION_UNIFORM,
                          DISTRIBUTION_EXPONENTIAL):
            p_value = self._chi2_gof(vals, dist_name)
            if p_value >= self.dist_test_alpha:
                return dist_name
        return DISTRIBUTION_NONE

    @staticmethod
    def _chi2_gof(vals: np.ndarray, dist_name: str,
                  n_bins: int = 10) -> float:
        """
        Kiểm định χ²-goodness-of-fit theo Pearson.

        Bậc tự do = (số bin đã gộp − 1) − số_tham_số_ước_lượng
        (chuẩn: 2 tham số μ,σ; mũ: 1 tham số λ; đều: 0).
        Đây là bậc tự do thống kê đúng khi các tham số được ước lượng
        từ dữ liệu.
        """
        n = len(vals)
        if n < n_bins:
            return 0.0

        observed, bin_edges = np.histogram(vals, bins=n_bins)

        if dist_name == DISTRIBUTION_NORMAL:
            mu    = vals.mean()
            sigma = vals.std(ddof=1) + 1e-12
            cdf   = lambda x: stats.norm.cdf(x, mu, sigma)   # noqa: E731
            n_params = 2   # μ và σ ước lượng từ dữ liệu
        elif dist_name == DISTRIBUTION_UNIFORM:
            lo  = float(vals.min())
            hi  = float(vals.max()) + 1e-12
            cdf = lambda x: stats.uniform.cdf(x, lo, hi - lo)   # noqa: E731
            n_params = 0   # min/max không phải tham số tự do trong ý nghĩa GoF
        elif dist_name == DISTRIBUTION_EXPONENTIAL:
            if vals.min() < 0:
                return 0.0
            scale = vals.mean() + 1e-12
            cdf   = lambda x: stats.expon.cdf(x, scale=scale)   # noqa: E731
            n_params = 1   # tỉ lệ λ = 1/mean ước lượng từ dữ liệu
        else:
            return 0.0

        expected = np.diff([cdf(e) for e in bin_edges]) * n

        # Gộp các bin có tần suất kỳ vọng < 5 (yêu cầu tiêu chuẩn)
        obs_m: List[float] = []
        exp_m: List[float] = []
        buf_o, buf_e = 0.0, 0.0
        for o, e in zip(observed, expected):
            buf_o += o
            buf_e += e
            if buf_e >= 5.0:
                obs_m.append(buf_o)
                exp_m.append(buf_e)
                buf_o, buf_e = 0.0, 0.0
        if buf_e > 0.0:
            if obs_m:
                obs_m[-1] += buf_o
                exp_m[-1] += buf_e
            else:
                return 0.0   # tất cả bin đã gộp nhưng vẫn < 5

        k = len(obs_m)
        if k < 2:
            return 0.0

        # Bậc tự do đúng: (k - 1) - n_params
        df = k - 1 - n_params
        if df < 1:
            df = 1   # bảo vệ khỏi các trường hợp suy biến

        chi2_stat = float(sum((o - e) ** 2 / e
                              for o, e in zip(obs_m, exp_m)))
        return float(stats.chi2.sf(chi2_stat, df))

    # ------------------------------------------------------------------ #
    # 2.4  Tổng hợp thống kê từ dưới lên trên  (Phần 3.2)               #
    # ------------------------------------------------------------------ #

    def _aggregate_stats(self, parent: GridCell) -> None:
        """
        Tính CellStats của ô cha từ các ô con bằng công thức chính xác
        trong Phần 3.2:

            n    = Σ nᵢ
            m    = Σ(mᵢ·nᵢ) / n
            s    = sqrt( Σ(sᵢ²+mᵢ²)·nᵢ/n  −  m² )
            min  = min(minᵢ)
            max  = max(maxᵢ)
            dist xác định theo các quy tắc 1–4

        Quy tắc xác định dist (Phần 3.2)
        ----------------------------------
        Gọi dist là kiểu phân phối được theo bởi NHIỀU điểm nhất.
        Với mỗi ô con i:
          Quy tắc 1: distᵢ ≠ dist  VÀ  mᵢ≈m  VÀ  sᵢ≈s  → confl += nᵢ
          Quy tắc 2: distᵢ ≠ dist  VÀ (mᵢ≉m  HOẶC  sᵢ≉s)  → confl = n (buộc NONE)
          Quy tắc 3: distᵢ = dist  VÀ  mᵢ≈m  VÀ  sᵢ≈s  → confl += 0
          Quy tắc 4: distᵢ = dist  VÀ (mᵢ≉m  HOẶC  sᵢ≉s)  → confl = n (buộc NONE)
        Nếu confl/n > t (=0.05) → dist = NONE; ngược lại giữ dist chiếm ưu thế.

        GHI CHÚ: Khác với bản thảo gốc, phương thức này KHÔNG dừng sớm
        khi dominant_dist == NONE; thủ tục xung đột luôn chạy đầy đủ, như
        bài báo mô tả.
        """
        children = parent.children
        if not children:
            return

        ns    = np.array([c.stats.n    for c in children], dtype=float)
        ms    = np.array([c.stats.m    for c in children], dtype=float)
        ss    = np.array([c.stats.s    for c in children], dtype=float)
        vmins = np.array([c.stats.vmin for c in children], dtype=float)
        vmaxs = np.array([c.stats.vmax for c in children], dtype=float)
        dists = [c.stats.dist for c in children]

        n_total = float(ns.sum())
        st      = parent.stats
        st.n    = int(n_total)

        if n_total == 0:
            st.m    = 0.0
            st.s    = 0.0
            st.vmin = math.inf
            st.vmax = -math.inf
            st.dist = DISTRIBUTION_NONE
            return

        # ---- n, m, s, min, max (công thức trong bài báo) ---- #
        st.m = float((ms * ns).sum() / n_total)
        st.s = float(np.sqrt(
            max(0.0, ((ss ** 2 + ms ** 2) * ns).sum() / n_total - st.m ** 2)
        ))
        active = ns > 0
        st.vmin = float(vmins[active].min()) if active.any() else math.inf
        st.vmax = float(vmaxs[active].max()) if active.any() else -math.inf

        # ---- Xác định kiểu phân phối (Phần 3.2, quy tắc 1-4) ---- #
        # Bước 1: tìm phân phối được theo bởi nhiều điểm nhất.
        # (Không bỏ qua khi dominant là NONE — bài báo chạy đầy đủ
        #  thủ tục xung đột bất kể dominant type là gì.)
        cnt: Counter = Counter()
        for d, n_i in zip(dists, ns):
            cnt[d] += n_i
        dominant_dist, _ = cnt.most_common(1)[0]

        # Dung sai tuyệt đối để so sánh mᵢ≈m và sᵢ≈s.
        # Bài báo không chỉ định dung sai chính xác; tuy nhiên, ví dụ
        # trong Bảng 1 (Phần 3.2) chỉ tái tạo kết quả kỳ vọng
        # dist=NORMAL với confl=10 khi dung sai ít nhất bằng một
        # độ lệch chuẩn của cha. Dùng tol = st.s cho cả hai so sánh
        # là lựa chọn tối thiểu thỏa mãn ví dụ.
        tol = st.s + 1e-12   # dung sai tuyệt đối = σ của cha

        confl = 0.0
        for child, n_i in zip(children, ns):
            if n_i == 0:
                continue
            mi_ok = abs(child.stats.m - st.m) <= tol
            si_ok = abs(child.stats.s - st.s) <= tol
            di    = child.stats.dist

            if di != dominant_dist:
                if mi_ok and si_ok:        # Quy tắc 1
                    confl += n_i
                else:                       # Quy tắc 2 → buộc NONE ngay lập tức
                    confl = n_total
                    break
            else:                           # di == dominant_dist
                if not (mi_ok and si_ok):  # Quy tắc 4 → buộc NONE ngay lập tức
                    confl = n_total
                    break
                # Quy tắc 3: confl += 0 (không làm gì)

        if confl / n_total > CONFLICT_THRESHOLD:
            st.dist = DISTRIBUTION_NONE
        else:
            st.dist = dominant_dist


# ─────────────────────────────────────────────────────────────────────────────
# 3.  BỘ XỬ LÝ TRUY VẤN  (Phần 4 & 5)
# ─────────────────────────────────────────────────────────────────────────────

class STINGQueryProcessor:
    """
    Trả lời các truy vấn theo vùng sử dụng phân cấp STING.

    Dạng truy vấn được hỗ trợ (Phần 5):
        SELECT REGION
        FROM   <map>
        WHERE  DENSITY IN [c, ∞)
          AND  attr RANGE [a, b] WITH PERCENT [β, 1]
          AND  AREA [A, ∞)
          AND  WITH CONFIDENCE (1 − α)
    """

    def __init__(self, hierarchy: STINGHierarchy):
        self.H = hierarchy

    # ------------------------------------------------------------------ #
    # 3.1  Điểm vào chính của truy vấn  (thuật toán Hình 2)              #
    # ------------------------------------------------------------------ #

    def query(self,
              density_min: float,
              attr_range:  Tuple[float, float],
              percent_min: float,
              area_min:    float,
              confidence:  float = 0.9) -> List[List[GridCell]]:
        """
        Thực thi một truy vấn vùng.

        Tham số
        -------
        density_min : số đối tượng tối thiểu trên đơn vị diện tích (c trong bài báo)
        attr_range  : (a, b) — khoảng giá trị thuộc tính yêu cầu
        percent_min : phần trăm tối thiểu β ∈ (0,1] của đối tượng có attr∈[a,b]
        area_min    : diện tích tối thiểu A của một vùng đủ điều kiện
        confidence  : mức tin cậy (1−α)

        Trả về
        ------
        Danh sách các vùng; mỗi vùng là danh sách các đối tượng GridCell ở mức dưới cùng.
        """
        alpha = 1.0 - confidence
        a, b  = attr_range

        # SỬA: đặt lại cờ liên quan trên TẤT CẢ các mức phân cấp trước
        # mỗi truy vấn, để cờ cũ từ truy vấn trước không gây nhiễu.
        for level_grid in self.H._levels:
            for row in level_grid:
                for cell in row:
                    cell.relevant = False

        # ---- Hình 2, Bước 1–5: lượt đánh nhãn từ trên xuống dưới ---- #
        # _levels[-1] = gốc (thô nhất), _levels[0] = lá (mịn nhất)
        n_levels = len(self.H._levels)
        for lv_idx in range(n_levels - 1, -1, -1):   # gốc → lá
            level_grid = self.H._levels[lv_idx]
            is_root    = (lv_idx == n_levels - 1)

            for row in level_grid:
                for cell in row:
                    # Gốc luôn được xét; tất cả ô khác chỉ khi cha
                    # được đánh nhãn liên quan (Hình 2, Bước 5).
                    if not is_root:
                        if cell.parent is None or not cell.parent.relevant:
                            cell.relevant = False
                            continue

                    cell.relevant = self._label_cell(
                        cell, a, b, percent_min, density_min, alpha
                    )

        # ---- Hình 2, Bước 6–8: hình thành vùng từ các lá liên quan ---- #
        leaf_side = self.H.leaves[0].x_hi - self.H.leaves[0].x_lo
        regions   = self._form_regions(density_min, area_min, leaf_side)
        return regions

    # ------------------------------------------------------------------ #
    # 3.2  Đánh nhãn một ô là liên quan / không liên quan  (Phần 5)     #
    # ------------------------------------------------------------------ #

    def _label_cell(self,
                    cell:      GridCell,
                    a:         float,
                    b:         float,
                    beta:      float,
                    density_c: float,
                    alpha:     float) -> bool:
        """
        Đánh nhãn ô là liên quan nếu CẢ HAI điều kiện có thể thỏa mãn:

        Điều kiện 1 (mật độ):   n / cell_area >= density_c
            — ô phải chứa ít nhất số đối tượng trên đơn vị diện tích
              mà truy vấn yêu cầu. Nếu không, ô không thể đóng góp vào
              bất kỳ vùng nào đủ điều kiện và bị cắt tỉa ngay lập tức.

        Điều kiện 2 (tỉ lệ + mật độ kết hợp, từ Phần 5):
            p2 * n  >=  cell_area * density_c * beta
            trong đó [p1, p2] là khoảng tin cậy (hoặc cận Chebyshev)
            cho tỉ lệ đối tượng có attr ∈ [a, b].

        Cả hai điều kiện phải thỏa mãn để ô được đánh nhãn liên quan.
        """
        st = cell.stats
        if st.n == 0:
            return False

        cell_area = (cell.x_hi - cell.x_lo) * (cell.y_hi - cell.y_lo)

        # ---- Điều kiện 1: kiểm tra mật độ (độc lập, Phần 5) ---- #
        # Nếu mật độ ô nhỏ hơn mật độ yêu cầu, không thỏa mãn truy vấn → cắt tỉa.
        if st.n / cell_area < density_c:
            return False

        # ---- Ước tính tỉ lệ [p1, p2] của attr trong [a, b] ---- #
        if st.dist != DISTRIBUTION_NONE:
            p_hat      = self._p_hat(st, a, b)
            p1, p2     = self._confidence_interval(st.n, p_hat, alpha)
        else:
            p1, p2 = self._chebyshev_bounds(st, a, b)

        # ---- Điều kiện 2: quy tắc tỉ lệ + mật độ kết hợp ---- #
        # Bài báo (Phần 5): "Nếu p2 × n < S × c × β%, đánh nhãn KHÔNG liên quan"
        required = cell_area * density_c * beta
        return p2 * st.n >= required

    # ------------------------------------------------------------------ #
    # 3.3  Xác suất điểm theo phân phối giả định                        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _p_hat(st: CellStats, a: float, b: float) -> float:
        """
        Tính P(a ≤ attr ≤ b) cho kiểu phân phối của ô và
        các tham số m, s (và vmin, vmax cho phân phối đều).
        """
        if st.s < 1e-12:   # suy biến: tất cả giá trị bằng m
            return 1.0 if a <= st.m <= b else 0.0

        if st.dist == DISTRIBUTION_NORMAL:
            # Φ((b-m)/s) − Φ((a-m)/s)  (bài báo Phần 5, công thức chính)
            p = (stats.norm.cdf(b, st.m, st.s) -
                 stats.norm.cdf(a, st.m, st.s))

        elif st.dist == DISTRIBUTION_UNIFORM:
            # Phần [vmin, vmax] chồng lên [a, b]
            lo   = max(a, st.vmin)
            hi   = min(b, st.vmax)
            span = st.vmax - st.vmin
            p    = max(0.0, hi - lo) / span if span > 0 else 0.0

        elif st.dist == DISTRIBUTION_EXPONENTIAL:
            # Hàm mũ với mean = m  (tỉ lệ λ = 1/m)
            scale = st.m + 1e-12
            p = (stats.expon.cdf(b,         scale=scale) -
                 stats.expon.cdf(max(a, 0.0), scale=scale))

        else:
            p = 0.5   # dự phòng bảo thủ cho phân phối không xác định

        return float(np.clip(p, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # 3.4  Khoảng tin cậy cho tỉ lệ  (Phần 5, trường hợp 1–4)          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _confidence_interval(n:     int,
                              p_hat: float,
                              alpha: float) -> Tuple[float, float]:
        """
        Trả về khoảng tin cậy (1−α) [p1, p2] cho tỉ lệ
        đối tượng có thuộc tính trong [a, b], dùng phân tích bốn trường hợp
        từ Phần 5 của bài báo.

        TH 1  n ≤ 30              → nhị thức chính xác
        TH 2  n > 30, n·p̂ ≥ 5,
              n·(1−p̂) ≥ 5        → xấp xỉ chuẩn
        TH 3  n > 30, n·p̂ < 5    → Poisson với λ = n·p̂
        TH 4  n > 30, n·(1−p̂)<5  → Poisson trên phần bù, λ = n·(1−p̂)
        """
        z   = stats.norm.ppf(1.0 - alpha / 2.0)
        n_p = n * p_hat
        n_q = n * (1.0 - p_hat)

        if n <= 30:
            # TH 1: khoảng nhị thức chính xác
            lo = float(stats.binom.ppf(alpha / 2.0,       n, p_hat)) / n
            hi = float(stats.binom.ppf(1.0 - alpha / 2.0, n, p_hat)) / n
            return float(np.clip(lo, 0.0, 1.0)), float(np.clip(hi, 0.0, 1.0))

        if n_p >= 5.0 and n_q >= 5.0:
            # TH 2: xấp xỉ chuẩn  p̂ ± z_{α/2} · sqrt(p̂(1−p̂)/n)
            se = math.sqrt(p_hat * (1.0 - p_hat) / n)
            p1 = p_hat - z * se
            p2 = p_hat + z * se

        elif n_p < 5.0:
            # TH 3: Poisson  λ = n·p̂
            lam  = max(n_p, 1e-12)
            lo_c = float(stats.poisson.ppf(alpha / 2.0,       lam))
            hi_c = float(stats.poisson.ppf(1.0 - alpha / 2.0, lam))
            p1   = lo_c / n
            p2   = hi_c / n

        else:
            # TH 4: Poisson trên phần bù  λ = n·(1−p̂)
            lam  = max(n_q, 1e-12)
            lo_c = float(stats.poisson.ppf(alpha / 2.0,       lam))
            hi_c = float(stats.poisson.ppf(1.0 - alpha / 2.0, lam))
            p1   = 1.0 - hi_c / n
            p2   = 1.0 - lo_c / n

        return float(np.clip(p1, 0.0, 1.0)), float(np.clip(p2, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # 3.5  Cận Chebyshev cho ô NONE  (Phần 5)                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _chebyshev_bounds(st: CellStats,
                          a: float,
                          b: float) -> Tuple[float, float]:
        """
        Ước tính [p1, p2] qua bất đẳng thức Chebyshev khi dist == NONE.
        Ba trường hợp từ Phần 5:

        TH A  m ∉ [a, b]:
            p_out ≤ s² / max(a−m, m−b)²
            → [p1, p2] = [0, min(1, s²/d²)]   trong đó d = khoảng cách từ m đến [a,b]

        TH B  m = a hoặc m = b:
            [p1, p2] = [0, 1]

        TH C  m ∈ (a, b):
            p_out ≤ s² / min(m−a, b−m)²
            → [p1, p2] = [max(0, 1 − s²/d²), 1]
        """
        if st.s < 1e-12:
            within = 1.0 if a <= st.m <= b else 0.0
            return within, within

        s2 = st.s ** 2

        if st.m == a or st.m == b:
            # TH B
            return 0.0, 1.0

        if st.m < a or st.m > b:
            # TH A: m nằm ngoài [a, b]
            d = (a - st.m) if st.m < a else (st.m - b)
            p_out = min(1.0, s2 / (d ** 2 + 1e-300))
            return 0.0, float(1.0 - p_out)

        else:
            # TH C: m nằm hoàn toàn bên trong (a, b)
            d = min(st.m - a, b - st.m)    # khoảng cách đến biên gần nhất
            p_out = min(1.0, s2 / (d ** 2 + 1e-300))
            p1    = max(0.0, 1.0 - p_out)
            return float(p1), 1.0

    # ------------------------------------------------------------------ #
    # 3.6  Hình thành vùng BFS từ các lá liên quan  (Phần 5)            #
    # ------------------------------------------------------------------ #

    def _form_regions(self,
                      density_c: float,
                      area_min:  float,
                      leaf_side: float) -> List[List[GridCell]]:
        """
        BFS để xác định các vùng liên thông trong số các ô lá liên quan.

        Khoảng cách kết nối (Phần 5):
            d = max(l, sqrt(f / (π·c)))
        trong đó l = độ dài cạnh của ô mức dưới cùng, c = density_c,
        và f = _F_CONSTANT (một hằng số hệ thống nhỏ).

        Hai ô liên quan được kết nối nếu khoảng cách Euclide giữa
        tâm của chúng ≤ d. Cài đặt này trung thực với kết nối dựa trên
        khoảng cách của bài báo thay vì lưới 8-láng giềng cố định.

        Chỉ các vùng có tổng diện tích ≥ area_min mới được trả về.
        """
        # Tính khoảng cách xét d theo công thức Phần 5
        d = max(leaf_side,
                math.sqrt(_F_CONSTANT / (math.pi * density_c + 1e-300)))

        # Xây dựng tra cứu: (row, col) → ô
        relevant_map: dict = {(c.row, c.col): c
                              for c in self.H.leaves if c.relevant}
        if not relevant_map:
            return []

        # Tính trước tâm ô để kiểm tra khoảng cách
        def centre(cell: GridCell) -> Tuple[float, float]:
            return (
                (cell.x_lo + cell.x_hi) / 2.0,
                (cell.y_lo + cell.y_hi) / 2.0,
            )

        # Xác định offset hàng/cột tối đa có thể nằm trong d
        max_offset = max(1, int(math.ceil(d / leaf_side)) + 1)

        visited: set = set()
        regions: List[List[GridCell]] = []

        for key, start_cell in relevant_map.items():
            if key in visited:
                continue

            # BFS
            region: List[GridCell] = []
            queue: deque           = deque([key])
            visited.add(key)
            cx0, cy0 = centre(start_cell)

            while queue:
                r, c = queue.popleft()
                cell = relevant_map[(r, c)]
                region.append(cell)
                cx, cy = centre(cell)

                # Xét tất cả láng giềng ứng viên trong hộp giới hạn
                for dr in range(-max_offset, max_offset + 1):
                    for dc in range(-max_offset, max_offset + 1):
                        nb = (r + dr, c + dc)
                        if nb in relevant_map and nb not in visited:
                            nb_cell       = relevant_map[nb]
                            nx, ny        = centre(nb_cell)
                            dist_to_nb    = math.hypot(nx - cx, ny - cy)
                            if dist_to_nb <= d:
                                visited.add(nb)
                                queue.append(nb)

            cell_area   = leaf_side ** 2
            region_area = len(region) * cell_area
            if region_area >= area_min:
                regions.append(region)

        return regions


# ─────────────────────────────────────────────────────────────────────────────
# 4.  STING  –  API CÔNG KHAI
# ─────────────────────────────────────────────────────────────────────────────

class STING:
    """
    STING: Khai phá dữ liệu không gian dựa trên Lưới Thông Tin Thống Kê.

    Tham số
    -------
    n_levels : int
        Độ sâu của phân cấp lưới (gốc = mức 1, lá = mức n_levels).
        Mặc định 5 → 2^(5-1) = 16 ô lá trên mỗi trục → 256 ô lá tổng cộng.
    branch : int
        Hệ số phân nhánh theo mỗi chiều không gian (mặc định 2 → 4 ô con mỗi ô,
        như mô tả trong bài báo).
    dist_test_alpha : float
        Mức ý nghĩa cho kiểm định χ²-goodness-of-fit (mặc định 0.05).

    Ví dụ
    -----
    >>> import numpy as np
    >>> from sting import STING
    >>> rng   = np.random.default_rng(0)
    >>> X     = rng.uniform(0, 10, (500, 2))
    >>> price = rng.normal(300_000, 50_000, 500)
    >>> model = STING(n_levels=5).fit(X, price)
    >>> regions = model.query(density_min=2.0,
    ...                       attr_range=(250_000, 350_000),
    ...                       percent_min=0.6,
    ...                       area_min=1.0,
    ...                       confidence=0.9)
    >>> labels = model.get_labels(X, regions)
    """

    def __init__(self,
                 n_levels:       int   = 5,
                 branch:         int   = 2,
                 dist_test_alpha: float = 0.05):
        self.n_levels        = n_levels
        self.branch          = branch
        self.dist_test_alpha = dist_test_alpha
        self._hierarchy: Optional[STINGHierarchy]      = None
        self._processor: Optional[STINGQueryProcessor] = None

    # ------------------------------------------------------------------ #
    # 4.1  fit                                                            #
    # ------------------------------------------------------------------ #

    def fit(self,
            X:    np.ndarray,
            attr: Optional[np.ndarray] = None) -> "STING":
        """
        Xây dựng phân cấp STING từ dữ liệu.

        Tham số
        -------
        X    : mảng (N, 2) tọa độ không gian
        attr : thuộc tính số (N,) cần khai phá;
               nếu None, mặc định là khoảng cách Euclide từ gốc tọa độ.

        Trả về
        ------
        self  (để nối chuỗi phương thức)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError("X phải có dạng (N, 2).")
        if attr is None:
            attr = np.linalg.norm(X, axis=1)
        attr = np.asarray(attr, dtype=float)
        if attr.shape[0] != X.shape[0]:
            raise ValueError("attr phải có cùng độ dài với X.")

        self._hierarchy = STINGHierarchy(
            n_levels        = self.n_levels,
            branch          = self.branch,
            dist_test_alpha = self.dist_test_alpha,
        )
        self._hierarchy.fit(X, attr)
        self._processor = STINGQueryProcessor(self._hierarchy)
        return self

    # ------------------------------------------------------------------ #
    # 4.2  query                                                          #
    # ------------------------------------------------------------------ #

    def query(self,
              density_min: float,
              attr_range:  Tuple[float, float],
              percent_min: float,
              area_min:    float,
              confidence:  float = 0.9) -> List[List[GridCell]]:
        """
        Thực thi một truy vấn vùng (xem STINGQueryProcessor.query để biết đầy đủ).

        Trả về
        ------
        Danh sách các vùng; mỗi vùng là danh sách các đối tượng GridCell ở mức dưới cùng.
        """
        if self._processor is None:
            raise RuntimeError("Gọi fit() trước query().")
        return self._processor.query(
            density_min = density_min,
            attr_range  = attr_range,
            percent_min = percent_min,
            area_min    = area_min,
            confidence  = confidence,
        )

    # ------------------------------------------------------------------ #
    # 4.3  get_labels                                                     #
    # ------------------------------------------------------------------ #

    def get_labels(self,
                   X:       np.ndarray,
                   regions: List[List[GridCell]]) -> np.ndarray:
        """
        Gán nhãn cụm nguyên cho mọi điểm trong X.

        Tham số
        -------
        X       : tọa độ không gian (N, 2) (giống như truyền vào fit)
        regions : đầu ra của query()

        Trả về
        ------
        labels : mảng int (N,); −1 = nhiễu / chưa gán, 0,1,… = id cụm
        """
        X      = np.asarray(X, dtype=float)
        labels = np.full(X.shape[0], -1, dtype=int)

        for cluster_id, region in enumerate(regions):
            for cell in region:
                mask = (
                    (X[:, 0] >= cell.x_lo) & (X[:, 0] < cell.x_hi) &
                    (X[:, 1] >= cell.y_lo) & (X[:, 1] < cell.y_hi)
                )
                labels[mask] = cluster_id

        return labels

    # ------------------------------------------------------------------ #
    # 4.4  Thuộc tính tiện ích                                           #
    # ------------------------------------------------------------------ #

    @property
    def hierarchy(self) -> Optional[STINGHierarchy]:
        """Trả về STINGHierarchy bên dưới để kiểm tra."""
        return self._hierarchy