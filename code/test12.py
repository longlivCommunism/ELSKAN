import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.patches as mpatches
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.interpolate import griddata
from pyDOE2 import lhs


def plot(X, pred_vals=None, analy_vals=None, error=None, plot_type="2d", title="pred", title_pred="", title_analy="", title_error="",
         save_name='result', save_dir='result_pic'):
    """绘图工具。只输出 pred 图，使用 turbo 色图。"""
    import os
    os.makedirs(save_dir, exist_ok=True)
    if X.ndim == 1:
        x_coord = X
    else:
        if X.ndim == 2:
            x_coord, y_coord = X[:, 0], X[:, 1]
        elif X.ndim == 3:
            x_coord, y_coord, z_coord = X[:, 0], X[:, 1], X[:, 2]

    if plot_type == '1d':
        # 预测与真实的对比
        plt.figure(num=1, figsize=(10, 8))
        plt.plot(x_coord, pred_vals.squeeze(), label="pred_vals", color="blue", linewidth=3)
        plt.legend()
        plt.savefig(os.path.join(save_dir, f"{save_name}_pred.png"), bbox_inches='tight', dpi=150)
        plt.close()

    if plot_type == '2d':
        # 1. 建立极其细致的正方形目标网格 (公共网格)
        fine_grid_res = 1000
        gx = np.linspace(-1, 1, fine_grid_res)
        gy = np.linspace(-1, 1, fine_grid_res)
        GX, GY = np.meshgrid(gx, gy)

        # 2. 定义精确的星形顶点和路径 (公共裁剪路径)
        vertices = np.array([
            [0, 1], [-1 / 3, 1 / 2], [-1, 1 / 2], [-2 / 3, 0], [-1, -1 / 2], [-1 / 3, -1 / 2],
            [0, -1], [1 / 3, -1 / 2], [1, -1 / 2], [2 / 3, 0], [1, 1 / 2], [1 / 3, 1 / 2], [0, 1]
        ])
        star_path = mpath.Path(vertices)

        # 定义一个辅助函数，专门用于在指定的 ax 上画图
        def draw_star_contour(ax, data, cmap='turbo'):
            if data is None:
                return

            # ax.set_title(current_title)
            ax.set_xlabel('x', fontsize=18)
            ax.set_ylabel('y', fontsize=18)

            # 插值 (使用你指定的 linear)
            grid_data = griddata((x_coord, y_coord), data.squeeze(), (GX, GY), method='linear')

            # 创建裁剪 Patch
            patch = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
            ax.add_patch(patch)

            # 绘制等高线 - 使用 turbo 色图
            contour = ax.contourf(GX, GY, grid_data, levels=25, cmap=cmap, extend='both')

            # 路径裁剪兼容性写法
            try:
                contour.set_clip_path(patch)
            except AttributeError:
                for collection in contour.collections:
                    collection.set_clip_path(patch)

            # 绘制黑色物理边界轮廓线
            ax.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)

            # 格式与坐标轴设置
            plt.colorbar(contour, ax=ax)
            ax.axis('equal')
            # ax.set_xlim(-1.05, 1.05)
            # ax.set_ylim(-1.05, 1.05)

        # ==========================================
        # 需求 1：将“exact solution”作为单独的一个图输出出来
        # ==========================================
        if analy_vals is not None:
            fig1, ax1 = plt.subplots(num=1, figsize=(6, 4.8))
            title_1 = title_analy if title_analy else "Exact Solution"
            draw_star_contour(ax1, analy_vals, title_1)

        # ==========================================
        # 需求 2：将“prediction”和“error”垂直排列在一张图里
        # ==========================================
        if pred_vals is not None:
            fig, ax = plt.subplots(figsize=(6, 4.8))
            draw_star_contour(ax, pred_vals, cmap='turbo')
            fig.savefig(os.path.join(save_dir, f"{save_name}_pred.png"), bbox_inches='tight', dpi=150)
            plt.close(fig)

    print(f"[plot] Figure saved to '{save_dir}' with prefix '{save_name}'.")


def plot_log_error(X, error, save_name='result', save_dir='result_pic'):
    """对数色标误差图（1e-8到1范围），使用 hot 色图。"""
    import os
    import matplotlib.colors as mcolors
    os.makedirs(save_dir, exist_ok=True)
    
    x_coord, y_coord = X[:, 0], X[:, 1]
    
    # 建立极其细致的正方形目标网格（保持1000高精度用于星形裁剪）
    fine_grid_res = 1000
    gx = np.linspace(-1, 1, fine_grid_res)
    gy = np.linspace(-1, 1, fine_grid_res)
    GX, GY = np.meshgrid(gx, gy)
    
    # 定义精确的星形顶点和路径
    vertices = np.array([
        [0, 1], [-1 / 3, 1 / 2], [-1, 1 / 2], [-2 / 3, 0], [-1, -1 / 2], [-1 / 3, -1 / 2],
        [0, -1], [1 / 3, -1 / 2], [1, -1 / 2], [2 / 3, 0], [1, 1 / 2], [1 / 3, 1 / 2], [0, 1]
    ])
    star_path = mpath.Path(vertices)
    
    # 插值
    error_plot = error.squeeze()
    grid_error = griddata((x_coord, y_coord), error_plot, (GX, GY), method='linear')
    
    # 对数色标设置
    e_min, e_max = 1e-8, 1
    error_clipped = np.clip(grid_error, e_min, e_max)
    norm = mcolors.LogNorm(vmin=e_min, vmax=e_max)
    levels = np.logspace(np.log10(e_min), np.log10(e_max), 100)  # 100个平滑填充
    
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=120)  # 提高dpi
    ax.set_xlabel('x', fontsize=18)
    ax.set_ylabel('y', fontsize=18)
    
    # 使用 hot 色图
    cs = ax.contourf(GX, GY, error_clipped, levels=levels, cmap='hot', norm=norm, alpha=1)
    
    # 创建裁剪 Patch
    patch = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    ax.add_patch(patch)
    try:
        cs.set_clip_path(patch)
    except AttributeError:
        for collection in cs.collections:
            collection.set_clip_path(patch)
    
    # 绘制黑色物理边界轮廓线
    ax.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    
    # 稀疏colorbar刻度
    cbar_ticks = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]
    cbar = plt.colorbar(cs, ax=ax, ticks=cbar_ticks, format='%.0e')
    cbar.set_label('Absolute Error (log scale)', fontsize=14)
    cbar.ax.set_ylim(e_min, e_max)
    for label in cbar.ax.get_yticklabels():
        label.set_rotation(0)
        label.set_fontsize(10)
    
    # 添加统计信息
    ax.text(0.02, 0.98, f'Max: {np.max(error_plot):.2e}\nMean: {np.mean(error_plot):.2e}', 
            transform=ax.transAxes, fontsize=11, 
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.axis('equal')
    
    fig.savefig(os.path.join(save_dir, f"{save_name}_error_log.png"), bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"[plot_log_error] Log-scale error figure saved: '{os.path.join(save_dir, save_name)}_error_log.png'.")


def hexagon_sampler(x_inter=921, x_bc=200):
    # 保持你原有的采样逻辑不变
    x = np.linspace(-1, 1, num=100)
    y = np.linspace(-1, 1, num=100)
    X, Y = np.meshgrid(x, y, indexing='ij')
    XY = np.c_[X.ravel(), Y.ravel()]

    y1 = lambda x: -3 / 2 * x - 1
    y2 = lambda x: 3 / 2 * x - 1
    y3 = lambda x: -3 / 2 * x + 1
    y4 = lambda x: 3 / 2 * x + 1

    mask1 = (XY[:, 0] >= 2 / 3) & (XY[:, 0] <= 1) & (XY[:, 1] <= y2(XY[:, 0])) & (XY[:, 1] >= y3(XY[:, 0]))
    XY1 = XY[~mask1]
    mask2 = (XY1[:, 0] >= 0) & (XY1[:, 0] <= 1 / 3) & ((XY1[:, 1] >= y3(XY1[:, 0])) | (XY1[:, 1] <= y2(XY1[:, 0])))
    XY2 = XY1[~mask2]
    mask3 = (XY2[:, 0] >= 1 / 3) & (XY2[:, 0] <= 1) & ((XY2[:, 1] >= 1 / 2) | (XY2[:, 1] <= -1 / 2))
    XY3 = XY2[~mask3]
    mask4 = (XY3[:, 0] >= -1) & (XY3[:, 0] <= -2 / 3) & (XY3[:, 1] >= y4(XY3[:, 0])) & (XY3[:, 1] <= y1(XY3[:, 0]))
    XY4 = XY3[~mask4]
    mask5 = (XY4[:, 0] >= -1 / 3) & (XY4[:, 0] <= 0) & ((XY4[:, 1] >= y4(XY4[:, 0])) | (XY4[:, 1] <= y1(XY4[:, 0])))
    XY5 = XY4[~mask5]
    mask6 = (XY5[:, 0] >= -1) & (XY5[:, 0] <= -1 / 3) & ((XY5[:, 1] <= -1 / 2) | (XY5[:, 1] >= 1 / 2))
    XY6 = XY5[~mask6]
    XY_interfior = XY6[np.random.choice(len(XY6), size=x_inter, replace=False)]

    n_points_per_edge = 100
    bcx1 = np.linspace(2 / 3, 1, num=n_points_per_edge)
    bcx11 = np.linspace(0, 1 / 3, num=n_points_per_edge)
    bcy1 = y2(bcx1)
    bcy2 = y3(bcx1)
    bcy11 = y2(bcx11)
    bcy22 = y3(bcx11)
    bc_xy1 = np.vstack([bcx1, bcy1]).T
    bc_xy2 = np.vstack([bcx1, bcy2]).T
    bc_xy11 = np.vstack([bcx11, bcy11]).T
    bc_xy22 = np.vstack([bcx11, bcy22]).T

    bcx2 = np.linspace(1 / 3, 1, num=n_points_per_edge)
    bcy3 = np.full_like(bcx2, 1 / 2)
    bcy4 = np.full_like(bcx2, -1 / 2)
    bc_xy3 = np.vstack([bcx2, bcy3]).T
    bc_xy4 = np.vstack([bcx2, bcy4]).T

    bcx3 = np.linspace(-1, -2 / 3, num=n_points_per_edge)
    bcx33 = np.linspace(-1 / 3, 0, num=n_points_per_edge)
    bcy5 = y4(bcx3)
    bcy6 = y1(bcx3)
    bcy55 = y4(bcx33)
    bcy66 = y1(bcx33)
    bc_xy5 = np.vstack([bcx3, bcy5]).T
    bc_xy6 = np.vstack([bcx3, bcy6]).T
    bc_xy55 = np.vstack([bcx33, bcy55]).T
    bc_xy66 = np.vstack([bcx33, bcy66]).T

    bcx4 = np.linspace(-1, -1 / 3, num=n_points_per_edge)
    bcy7 = np.full_like(bcx4, 1 / 2)
    bcy8 = np.full_like(bcx4, -1 / 2)
    bc_xy7 = np.vstack([bcx4, bcy7]).T
    bc_xy8 = np.vstack([bcx4, bcy8]).T

    b_XY = np.vstack(
        [bc_xy1, bc_xy2, bc_xy3, bc_xy4, bc_xy5, bc_xy6, bc_xy7, bc_xy8, bc_xy11, bc_xy22, bc_xy55, bc_xy66])
    XY_boundary = b_XY[np.random.choice(len(b_XY), size=x_bc, replace=False)]
    return XY_interfior, XY_boundary


class KANLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0,
                 scale_spline=1.0, enable_standalone_scale_spline=True, base_activation=torch.nn.SiLU,
                 grid_eps=0.02, grid_range=[-1, 1],):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = ((torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]).expand(in_features, -1).contiguous())
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(torch.Tensor(out_features, in_features))

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_normal_(self.base_weight, gain=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = ((torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 1 / 2) * self.scale_noise / self.grid_size)
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(self.grid.T[self.spline_order: -self.spline_order], noise)
            )
            if self.enable_standalone_scale_spline:
                torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (self.grid)  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (x - grid[:, : -(k + 1)]) / (grid[:, k:-1] - grid[:, : -(k + 1)]) * bases[:, :, :-1] + (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:(-k)]) * bases[:, :, 1:]

        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(0, 1)  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution = torch.linalg.lstsq(A, B).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(2, 0, 1)  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        x = x.reshape(-1, self.in_features)

        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(self.b_splines(x).view(x.size(0), -1), self.scaled_spline_weight.view(self.out_features, -1))
        output = base_output + spline_output

        output = output.reshape(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=1e-8):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(1, 0, 2)  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[torch.linspace(0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device)]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (torch.arange(self.grid_size + 1, dtype=torch.float32, device=x.device).unsqueeze(1) * uniform_step + x_sorted[0] - margin)

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate([grid[:1] - uniform_step * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                                  grid,
                                  grid[-1:] + uniform_step * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1)], dim=0)

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
                regularize_activation * regularization_loss_activation
                + regularize_entropy * regularization_loss_entropy
        )


class efficentKAN(torch.nn.Module):
    def __init__(
            self,
            layers_hidden,
            grid_size=5,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            base_activation=torch.nn.SiLU,
            grid_eps=0.02,
            grid_range=[-1, 1],
    ):
        super(efficentKAN, self).__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order

        self.layers = nn.ModuleList()
        self.layers_norm_gamma = []
        self.layers_norm_beta = []

        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
            gamma = nn.Parameter(torch.ones(in_features), requires_grad=True)
            beta = nn.Parameter(torch.zeros(in_features), requires_grad=True)
            self.layers_norm_gamma.append(gamma)
            self.layers_norm_beta.append(beta)
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x: torch.Tensor, update_grid=False, batch_norm=False):
        for i in range(len(self.layers)):
            if batch_norm:
                x_std = torch.std(x, dim=0, keepdim=True)
                x_mean = torch.mean(x, dim=0, keepdim=True)
                x_norm = (x - x_mean) / x_std
                x = x_norm * self.layers_norm_gamma[i][None, :].to(x.device) + self.layers_norm_beta[i][None, :].to(x.device)
            # x = F.tanh(x)
            x = self.layers[i](x)
        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers if type(layer) is KANLinear
        )


def solve_2d_diffusion_pikan(x_interfior=921, x_boundary=240, bc_weight=100.):
    # 定义超参
    width = [2, 10, 10, 1]

    # 对star shape域进行采样
    xf, xbc = hexagon_sampler(x_interfior, x_boundary)
    xf_ori = np.concatenate([xf, xbc], axis=0)

    def RHS(X):
        Uxx = np.exp(-(2 * X[:, 0] ** 2 + 4 * X[:, 1] ** 2)) * 16 * X[:, 0] ** 2 - 4 * np.exp(
            -(2 * X[:, 0] ** 2 + 4 * X[:, 1] ** 2))
        Uyy = np.exp(-(2 * X[:, 0] ** 2 + 4 * X[:, 1] ** 2)) * 64 * X[:, 1] ** 2 - 8 * np.exp(
            -(2 * X[:, 0] ** 2 + 4 * X[:, 1] ** 2))
        return Uxx + Uyy

    rhs = RHS(xf)[:, np.newaxis]
    T_bc = (1 / 2 + np.exp(-(2 * xbc[:, 0] ** 2 + 4 * xbc[:, 1] ** 2)))[:, np.newaxis]
    analy_xf = 1 / 2 + np.exp(-(2 * xf_ori[:, 0] ** 2 + 4 * xf_ori[:, 1] ** 2))[:, np.newaxis]

    # 制作torch类型数据
    xf_t = torch.from_numpy(xf).to(device=device, dtype=dtype).requires_grad_(True)
    xbc_t = torch.from_numpy(xbc).to(device=device, dtype=dtype)
    rhs_t = torch.from_numpy(rhs).to(device=device, dtype=dtype)
    T_bc_t = torch.from_numpy(T_bc).to(device=device, dtype=dtype)
    analy_xf_t = torch.from_numpy(analy_xf).to(device=device, dtype=dtype)
    xf_ori_t = torch.from_numpy(xf_ori).to(device=device, dtype=dtype)

    # 获取模型: 关键修复 -> spline_order=5
    model = efficentKAN(width,
                        grid_size=20,  # 网格不需要太大，容易过拟合
                        spline_order=5,
                        scale_noise=0.1,
                        scale_base=1.0,
                        scale_spline=1.0,
                        base_activation=torch.nn.Tanh,  # 物理场用 Tanh 比 SiLU 的二阶导更稳定
                        grid_eps=0.02,
                        grid_range=[-1, 1]).to(device=device, dtype=dtype)

    param = sum(p.numel() for p in model.parameters())
    criterion = nn.MSELoss()
    start_time = time.time()

    # ================= 阶段 1：Adam 全局寻优 =================
    adam_iteration = 3000
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    print("Starting Phase 1: Adam Optimization...")
    for i in range(adam_iteration):
        optimizer_adam.zero_grad()

        y_xf = model(xf_t)
        df = torch.autograd.grad(y_xf.sum(), xf_t, create_graph=True)[0]
        dxx = torch.autograd.grad(df[:, 0].sum(), xf_t, create_graph=True)[0][:, 0]
        dyy = torch.autograd.grad(df[:, 1].sum(), xf_t, create_graph=True)[0][:, 1]
        lapd = (dxx + dyy)[:, None]

        pde_loss = criterion(lapd, rhs_t)
        y_bc = model(xbc_t)
        bc_loss = criterion(y_bc, T_bc_t)

        # 移除 L1 正则化，纯物理约束
        total_loss = pde_loss + bc_weight * bc_loss

        total_loss.backward()
        optimizer_adam.step()

        if i % 500 == 0:
            with torch.no_grad():
                pred = model(xf_ori_t)
                relative_error = torch.linalg.norm(pred - analy_xf_t) / torch.linalg.norm(analy_xf_t)
            print(
                f"Adam Epoch: {i:04d}, pde_loss: {pde_loss.item():.4e}, bc_loss: {bc_loss.item():.4e}, relative_error: {relative_error:.4e}")

    # ================= 阶段 2：L-BFGS 局部高精度收敛 =================
    print("\nStarting Phase 2: L-BFGS Optimization...")
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=5000,
        max_eval=50000,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer_lbfgs.zero_grad()
        y_xf = model(xf_t)
        df = torch.autograd.grad(y_xf.sum(), xf_t, create_graph=True)[0]
        dxx = torch.autograd.grad(df[:, 0].sum(), xf_t, create_graph=True)[0][:, 0]
        dyy = torch.autograd.grad(df[:, 1].sum(), xf_t, create_graph=True)[0][:, 1]
        lapd = (dxx + dyy)[:, None]

        pde_loss = criterion(lapd, rhs_t)
        y_bc = model(xbc_t)
        bc_loss = criterion(y_bc, T_bc_t)

        total_loss = pde_loss + bc_weight * bc_loss
        total_loss.backward()
        return total_loss

    optimizer_lbfgs.step(closure)
    elapsed_time = time.time() - start_time

    # ================= 测试误差与绘图 =================
    model.eval()
    with torch.no_grad():
        pred = model(xf_ori_t).detach().cpu().numpy()
        relative_error = np.linalg.norm(pred - analy_xf) / np.linalg.norm(analy_xf)
        mse = mean_squared_error(analy_xf, pred)
        mae = mean_absolute_error(analy_xf, pred)
        error = np.abs(pred - analy_xf)

    print(f"\nOptimization Finished!")
    print(
        f"relative_error: {relative_error:.6e}, MAE: {mae:.6e}, mse: {mse:.6e}, parameter: {param}, time: {elapsed_time:.4f}s")

    # ==========================================
    # 需求 1: "Exact Solution" 直接单独输出
    # ==========================================
    from scipy.interpolate import griddata
    import matplotlib.path as mpath
    import matplotlib.patches as mpatches
    
    # 建立细致的正方形目标网格
    fine_grid_res = 1000
    gx = np.linspace(-1, 1, fine_grid_res)
    gy = np.linspace(-1, 1, fine_grid_res)
    GX, GY = np.meshgrid(gx, gy)
    
    # 定义星形顶点和路径（12点星形）
    vertices = np.array([
        [0, 1], [-1/3, 1/2], [-1, 1/2], [-2/3, 0], [-1, -1/2], [-1/3, -1/2],
        [0, -1], [1/3, -1/2], [1, -1/2], [2/3, 0], [1, 1/2], [1/3, 1/2], [0, 1]
    ])
    star_path = mpath.Path(vertices)
    
    fig1, ax1 = plt.subplots(num=1, figsize=(6, 4.8))
    ax1.set_xlabel("x", fontsize=18)
    ax1.set_ylabel("y", fontsize=18)
    
    # 插值并绘制
    analy_grid = griddata((xf_ori[:, 0], xf_ori[:, 1]), analy_xf.squeeze(), (GX, GY), method='linear')
    contour1 = ax1.contourf(GX, GY, analy_grid, cmap="rainbow", levels=25, alpha=1)
    
    # 添加星形域边界裁剪
    patch1 = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    ax1.add_patch(patch1)
    try:
        contour1.set_clip_path(patch1)
    except AttributeError:
        for collection in contour1.collections:
            collection.set_clip_path(patch1)
    
    # 绘制黑色物理边界
    ax1.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    
    fig1.colorbar(contour1, ax=ax1)
    ax1.axis('equal')
    # 输出预测图(turbo)和对数误差图(hot)
    import matplotlib.colors as mcolors
    
    # 预测图 - turbo
    fig_pred = plt.figure(figsize=(6, 4.8), dpi=120)
    ax_pred = fig_pred.add_subplot(111)
    ax_pred.set_xlabel('x', fontsize=18)
    ax_pred.set_ylabel('y', fontsize=18)
    
    pred_grid = griddata((xf_ori[:, 0], xf_ori[:, 1]), pred.squeeze(), (GX, GY), method='linear')
    contour_turbo = ax_pred.contourf(GX, GY, pred_grid, cmap='turbo', levels=100, alpha=1)
    
    patch_pred = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    ax_pred.add_patch(patch_pred)
    try:
        contour_turbo.set_clip_path(patch_pred)
    except AttributeError:
        for collection in contour_turbo.collections:
            collection.set_clip_path(patch_pred)
    ax_pred.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    ax_pred.axis('equal')
    fig_pred.colorbar(contour_turbo, ax=ax_pred)
    plt.tight_layout()
    plt.show()
    
    # 对数误差图 - hot
    fig_log = plt.figure(figsize=(6, 4.8), dpi=120)
    ax_log = fig_log.add_subplot(111)
    ax_log.set_xlabel('x', fontsize=18)
    ax_log.set_ylabel('y', fontsize=18)
    
    error_plot = error.squeeze()
    e_min, e_max = 1e-8, 1
    
    grid_error = griddata((xf_ori[:, 0], xf_ori[:, 1]), error_plot, (GX, GY), method='linear')
    error_clipped = np.clip(grid_error, e_min, e_max)
    
    norm = mcolors.LogNorm(vmin=e_min, vmax=e_max)
    levels = np.logspace(np.log10(e_min), np.log10(e_max), 100)
    
    patch_log = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    ax_log.add_patch(patch_log)
    
    cs = ax_log.contourf(GX, GY, error_clipped, levels=levels, cmap='hot', norm=norm, alpha=1)
    
    try:
        cs.set_clip_path(patch_log)
    except AttributeError:
        for collection in cs.collections:
            collection.set_clip_path(patch_log)
    
    ax_log.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    
    cbar_ticks = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]
    cbar = plt.colorbar(cs, ax=ax_log, ticks=cbar_ticks, format='%.0e')
    cbar.set_label('Absolute Error (log scale)', fontsize=14)
    cbar.ax.set_ylim(e_min, e_max)
    for label in cbar.ax.get_yticklabels():
        label.set_rotation(0)
        label.set_fontsize(10)
    
    ax_log.text(0.02, 0.98, f'Max: {np.max(error_plot):.2e}\nMean: {np.mean(error_plot):.2e}', 
                transform=ax_log.transAxes, fontsize=11, 
                verticalalignment='top', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax_log.axis('equal')
    plt.tight_layout()
    plt.show()



def solve_2d_advection_pikan(x_interfior=921, x_boundary=240, bc_weight=1., l2_reg=0.):
    # 定义超参
    width = [2, 10, 1]
    coef_a, coef_b = 1., 1/2

    # 对star shape域进行采样
    xf, xbc = hexagon_sampler(x_interfior, x_boundary)
    xf_ori = np.concatenate([xf, xbc], axis=0)
    rhs = (coef_a * -1/2 * np.pi * np.sin(np.pi * xf[:, 0]) * np.sin(np.pi * xf[:, 1]) + coef_b * 1/2 * np.pi * np.cos(np.pi * xf[:, 0]) * np.cos(np.pi * xf[:, 1]))[:, np.newaxis]
    T_bc = (1/2 * np.cos(np.pi * xbc[:, 0]) * np.sin(np.pi * xbc[:, 1]))[:, np.newaxis]
    analy_xf = (1/2 * np.cos(np.pi * xf_ori[:, 0]) * np.sin(np.pi * xf_ori[:, 1]))[:, np.newaxis]

    # 制作torch类型数据
    xf_t = torch.from_numpy(xf).to(device=device, dtype=dtype).requires_grad_(True)
    xbc_t = torch.from_numpy(xbc).to(device=device, dtype=dtype)
    rhs_t = torch.from_numpy(rhs).to(device=device, dtype=dtype)
    T_bc_t = torch.from_numpy(T_bc).to(device=device, dtype=dtype)
    xf_ori_t = torch.from_numpy(xf_ori).to(device=device, dtype=dtype)

    # 获取模型
    model = efficentKAN(width,
                        grid_size=20,  # 网格不需要太大，容易过拟合
                        spline_order=3,
                        scale_noise=0.1,
                        scale_base=1.0,
                        scale_spline=1.0,
                        base_activation=nn.Tanh,  # 物理场用 Tanh 比 SiLU 的二阶导更稳定
                        grid_eps=0.02,
                        grid_range=[-1, 1]).to(device=device, dtype=dtype)
    param = sum(p.numel() for p in model.parameters())

    # 训练
    iteration = 3000
    criterion = nn.MSELoss()
    optimizer_Adam = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    start_time = time.time()
    print("Start phase 1 to train on AdamW...")
    for i in range(iteration):
        y_f = model(xf_t)
        dH = torch.autograd.grad(y_f.sum(), xf_t, create_graph=True)[0]
        Hx, Hy = dH[:, 0][:, None], dH[:, 1][:, None]
        pde_loss = criterion(coef_a * Hx + coef_b * Hy, rhs_t)
        y_bc = model(xbc_t)
        bc_loss = criterion(y_bc, T_bc_t)
        total_loss = pde_loss + bc_loss * bc_weight

        optimizer_Adam.zero_grad()
        total_loss.backward()
        optimizer_Adam.step()

        if i % 500 == 0:
            with torch.no_grad():
                pred = model(xf_ori_t).detach().cpu().numpy()
                relative_error = np.linalg.norm(pred - analy_xf) / np.linalg.norm(analy_xf)
            print(f"It: {i:04d}, pde_loss: {pde_loss:.4e}, bc_loss: {bc_loss:.4e}, total_loss: {total_loss:.4e}, relative_error: {relative_error:.4e}")

    print("Start phase 2 to optimize on LBFGS...")
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=5000,
        max_eval=50000,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer_Adam.zero_grad()
        y_f = model(xf_t)
        dH = torch.autograd.grad(y_f.sum(), xf_t, create_graph=True)[0]
        Hx, Hy = dH[:, 0][:, None], dH[:, 1][:, None]
        pde_loss = criterion(coef_a * Hx + coef_b * Hy, rhs_t)

        y_bc = model(xbc_t)
        bc_loss = criterion(y_bc, T_bc_t)

        total_loss = pde_loss + bc_loss * bc_weight
        total_loss.backward()
        return total_loss

    optimizer_lbfgs.step(closure)
    elapsed_time = time.time() - start_time

    # ================= 测试误差与绘图 =================
    model.eval()
    with torch.no_grad():
        pred = model(xf_ori_t).detach().cpu().numpy()
        relative_error = np.linalg.norm(pred - analy_xf) / np.linalg.norm(analy_xf)
        mse = mean_squared_error(analy_xf, pred)
        mae = mean_absolute_error(analy_xf, pred)
        error = np.abs(pred - analy_xf)

    print(f"\nOptimization Finished!")
    print(
        f"relative_error: {relative_error:.6e}, MAE: {mae:.6e}, mse: {mse:.6e}, parameter: {param}, time: {elapsed_time:.4f}s")

    # ==========================================
    # 需求 1: "Exact Solution" 直接单独输出
    # ==========================================
    from scipy.interpolate import griddata
    import matplotlib.path as mpath
    import matplotlib.patches as mpatches
    
    # 建立细致的正方形目标网格
    fine_grid_res = 1000
    gx = np.linspace(-1, 1, fine_grid_res)
    gy = np.linspace(-1, 1, fine_grid_res)
    GX, GY = np.meshgrid(gx, gy)
    
    # 定义星形顶点和路径（12点星形）
    vertices = np.array([
        [0, 1], [-1/3, 1/2], [-1, 1/2], [-2/3, 0], [-1, -1/2], [-1/3, -1/2],
        [0, -1], [1/3, -1/2], [1, -1/2], [2/3, 0], [1, 1/2], [1/3, 1/2], [0, 1]
    ])
    star_path = mpath.Path(vertices)
    
    fig1, ax1 = plt.subplots(num=1, figsize=(6, 4.8))
    ax1.set_xlabel("x", fontsize=18)
    ax1.set_ylabel("y", fontsize=18)
    
    # 插值并绘制
    analy_grid = griddata((xf_ori[:, 0], xf_ori[:, 1]), analy_xf.squeeze(), (GX, GY), method='linear')
    contour1 = ax1.contourf(GX, GY, analy_grid, cmap="rainbow", levels=25, alpha=1)
    
    # 添加星形域边界裁剪
    patch1 = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    ax1.add_patch(patch1)
    try:
        contour1.set_clip_path(patch1)
    except AttributeError:
        for collection in contour1.collections:
            collection.set_clip_path(patch1)
    
    # 绘制黑色物理边界
    ax1.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    
    fig1.colorbar(contour1, ax=ax1)
    ax1.axis('equal')
    plt.show()

    # ==========================================
    # 需求 2: "Prediction" 和 "Error" 垂直拼接
    # ==========================================
    fig2, axes = plt.subplots(nrows=2, ncols=1, num=2, figsize=(6, 9.6))

    # ---- 上半部分：Prediction ----
    axes[0].set_xlabel("x", fontsize=18)
    axes[0].set_ylabel("y", fontsize=18)
    pred_grid = griddata((xf_ori[:, 0], xf_ori[:, 1]), pred.squeeze(), (GX, GY), method='linear')
    contour_pred = axes[0].contourf(GX, GY, pred_grid, cmap="rainbow", levels=25, alpha=1)
    
    patch_pred = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    axes[0].add_patch(patch_pred)
    try:
        contour_pred.set_clip_path(patch_pred)
    except AttributeError:
        for collection in contour_pred.collections:
            collection.set_clip_path(patch_pred)
    axes[0].plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    axes[0].axis('equal')
    fig2.colorbar(contour_pred, ax=axes[0])

    # ---- 下半部分：Absolute Error ----
    axes[1].set_xlabel("x", fontsize=18)
    axes[1].set_ylabel("y", fontsize=18)
    error_grid = griddata((xf_ori[:, 0], xf_ori[:, 1]), error.squeeze(), (GX, GY), method='linear')
    contour_err = axes[1].contourf(GX, GY, error_grid, cmap="rainbow", levels=25, alpha=1)
    
    patch_err = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    axes[1].add_patch(patch_err)
    try:
        contour_err.set_clip_path(patch_err)
    except AttributeError:
        for collection in contour_err.collections:
            collection.set_clip_path(patch_err)
    axes[1].plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    axes[1].axis('equal')
    fig2.colorbar(contour_err, ax=axes[1])

    # 输出预测图(turbo)和对数误差图(hot)
    import matplotlib.colors as mcolors
    
    # 预测图 - turbo
    fig_pred = plt.figure(figsize=(6, 4.8), dpi=120)
    ax_pred = fig_pred.add_subplot(111)
    ax_pred.set_xlabel('x', fontsize=18)
    ax_pred.set_ylabel('y', fontsize=18)
    
    pred_grid = griddata((xf_ori[:, 0], xf_ori[:, 1]), pred.squeeze(), (GX, GY), method='linear')
    contour_turbo = ax_pred.contourf(GX, GY, pred_grid, cmap='turbo', levels=100, alpha=1)
    
    patch_pred = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    ax_pred.add_patch(patch_pred)
    try:
        contour_turbo.set_clip_path(patch_pred)
    except AttributeError:
        for collection in contour_turbo.collections:
            collection.set_clip_path(patch_pred)
    ax_pred.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    ax_pred.axis('equal')
    fig_pred.colorbar(contour_turbo, ax=ax_pred)
    plt.tight_layout()
    plt.show()
    
    # 对数误差图 - hot
    fig_log = plt.figure(figsize=(6, 4.8), dpi=120)
    ax_log = fig_log.add_subplot(111)
    ax_log.set_xlabel('x', fontsize=18)
    ax_log.set_ylabel('y', fontsize=18)
    
    error_plot = error.squeeze()
    e_min, e_max = 1e-8, 1
    
    grid_error = griddata((xf_ori[:, 0], xf_ori[:, 1]), error_plot, (GX, GY), method='linear')
    error_clipped = np.clip(grid_error, e_min, e_max)
    
    norm = mcolors.LogNorm(vmin=e_min, vmax=e_max)
    levels = np.logspace(np.log10(e_min), np.log10(e_max), 100)
    
    patch_log = mpatches.PathPatch(star_path, facecolor='none', edgecolor='none')
    ax_log.add_patch(patch_log)
    
    cs = ax_log.contourf(GX, GY, error_clipped, levels=levels, cmap='hot', norm=norm, alpha=1)
    
    try:
        cs.set_clip_path(patch_log)
    except AttributeError:
        for collection in cs.collections:
            collection.set_clip_path(patch_log)
    
    ax_log.plot(vertices[:, 0], vertices[:, 1], 'k-', lw=0.5)
    
    cbar_ticks = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0]
    cbar = plt.colorbar(cs, ax=ax_log, ticks=cbar_ticks, format='%.0e')
    cbar.set_label('Absolute Error (log scale)', fontsize=14)
    cbar.ax.set_ylim(e_min, e_max)
    for label in cbar.ax.get_yticklabels():
        label.set_rotation(0)
        label.set_fontsize(10)
    
    ax_log.text(0.02, 0.98, f'Max: {np.max(error_plot):.2e}\nMean: {np.mean(error_plot):.2e}', 
                transform=ax_log.transAxes, fontsize=11, 
                verticalalignment='top', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax_log.axis('equal')
    plt.tight_layout()
    plt.show()


def solve_1d_unsteady_advection_diffusion_pikan(x_inferior=100, t_inferior=50, bc_weight=1., ic_weight=1., l2_reg=1e-5):
    width = [2, 10, 1]
    v = 0.005
    a = 1

    x = np.linspace(0., 1, x_inferior)
    t = np.linspace(0, 0.5, t_inferior)
    xx, tt = np.meshgrid(x, t, indexing='ij')
    xt_ori = np.c_[xx.ravel(), tt.ravel()]
    analy_xtf = (1 / np.sqrt(4 * xt_ori[:, 1] + 1) * np.exp(-(1 / (v * (4 * xt_ori[:, 1] + 1))) * (xt_ori[:, 0] - 0.2 - a * xt_ori[:, 1]) ** 2))[:, np.newaxis]

    # 拉丁超立方采样
    bounds = [(0, 1), (0, 0.5)]  # 不包含边界的
    samples = lhs(2, samples=2000, criterion='center')
    scaled_samples = np.zeros_like(samples)
    for i, (low, high) in enumerate(bounds):
        scaled_samples[:, i] = low + (high - low) * samples[:, i]
    xtf = scaled_samples

    x_bc_left = np.column_stack([np.zeros(300), np.linspace(0, 0.5, 300)])[np.random.choice(300, 100, False)]
    x_bc_right = np.column_stack([np.ones(300), np.linspace(0, 0.5, 300)])[np.random.choice(300, 100, False)]
    x_bc = np.vstack([x_bc_left, x_bc_right])
    T_bc = 1 / np.sqrt(4 * x_bc[:, 1] + 1) * np.exp(
        -(1 / (v * (4 * x_bc[:, 1] + 1))) * (x_bc[:, 0] - 0.2 - a * x_bc[:, 1]) ** 2)
    x_ic = np.column_stack([np.linspace(0, 1, 600), np.zeros(600)])[np.random.choice(600, 200, False)]
    T_ic = 1 / np.sqrt(4 * x_ic[:, 1] + 1) * np.exp(
        -(1 / (v * (4 * x_ic[:, 1] + 1))) * (x_ic[:, 0] - 0.2 - a * x_ic[:, 1]) ** 2)

    xtf_t = torch.from_numpy(xtf).to(device=device, dtype=dtype).requires_grad_(True)
    xbc_t = torch.from_numpy(x_bc).to(device=device, dtype=dtype)
    xic_t = torch.from_numpy(x_ic).to(device=device, dtype=dtype)
    Tbc_t = torch.from_numpy(T_bc[:, np.newaxis]).to(device=device, dtype=dtype)
    Tic_t = torch.from_numpy(T_ic[:, np.newaxis]).to(device=device, dtype=dtype)
    xt_ori_t = torch.from_numpy(xt_ori).to(device=device, dtype=dtype)

    # 获取模型
    model = efficentKAN(width,
                        grid_size=20,  # 网格不需要太大，容易过拟合
                        spline_order=3,
                        scale_noise=0.1,
                        scale_base=1.0,
                        scale_spline=1.0,
                        base_activation=nn.Tanh,  # 物理场用 Tanh 比 SiLU 的二阶导更稳定
                        grid_eps=0.02,
                        grid_range=[-1, 1]).to(device=device, dtype=dtype)
    param = sum(p.numel() for p in model.parameters())

    # 训练
    iteration = 3000
    criterion = nn.MSELoss()
    optimizer_Adam = torch.optim.Adam(model.parameters(), lr=1e-3)

    start_time = time.time()
    print("Start phase 1 to train on Adam...")
    for i in range(iteration):
        y_f = model(xtf_t)
        dH = torch.autograd.grad(y_f.sum(), xtf_t, create_graph=True)[0]
        Hx, Ht = dH[:, 0][:, None], dH[:, 1][:, None]
        Hxx = torch.autograd.grad(Hx.sum(), xtf_t, create_graph=True)[0][:, 0][:, None]
        pde_loss = torch.mean((Ht + a * Hx - v * Hxx) ** 2)

        y_bc = model(xbc_t)
        bc_loss = criterion(y_bc, Tbc_t)

        y_ic = model(xic_t)
        ic_loss = criterion(y_ic, Tic_t)

        total_loss = pde_loss + bc_loss * bc_weight + ic_loss * ic_weight

        optimizer_Adam.zero_grad()
        total_loss.backward()
        optimizer_Adam.step()

        if i % 500 == 0:
            with torch.no_grad():
                pred = model(xt_ori_t).detach().cpu().numpy()
                relative_error = np.linalg.norm(pred - analy_xtf) / np.linalg.norm(analy_xtf)
            print(
                f"It: {i:04d}, pde_loss: {pde_loss:.4e}, bc_loss: {bc_loss:.4e}, total_loss: {total_loss:.4e}, relative_error: {relative_error:.4e}")

    print("\nStart phase 2 to optimize on LBFGS...")
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=5000,
        max_eval=50000,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer_Adam.zero_grad()
        y_f = model(xtf_t)
        dH = torch.autograd.grad(y_f.sum(), xtf_t, create_graph=True)[0]
        Hx, Ht = dH[:, 0][:, None], dH[:, 1][:, None]
        Hxx = torch.autograd.grad(Hx.sum(), xtf_t, create_graph=True)[0][:, 0][:, None]
        pde_loss = torch.mean((Ht + a * Hx - v * Hxx) ** 2)

        y_bc = model(xbc_t)
        bc_loss = criterion(y_bc, Tbc_t)

        y_ic = model(xic_t)
        ic_loss = criterion(y_ic, Tic_t)

        total_loss = pde_loss + bc_loss * bc_weight + ic_loss * ic_weight
        total_loss.backward()
        return total_loss

    optimizer_lbfgs.step(closure)
    elapsed_time = time.time() - start_time

    # ================= 测试误差与绘图 =================
    model.eval()
    with torch.no_grad():
        pred = model(xt_ori_t).detach().cpu().numpy()
        relative_error = np.linalg.norm(pred - analy_xtf) / np.linalg.norm(analy_xtf)
        mse = mean_squared_error(analy_xtf, pred)
        mae = mean_absolute_error(analy_xtf, pred)
        error = np.abs(pred - analy_xtf)

    print(f"\nOptimization Finished!")
    print(
        f"relative_error: {relative_error:.4e}, MAE: {mae:.4e}, mse: {mse:.4e}, parameter: {param}, time: {elapsed_time:.4f}s")

    # 绘图
    # 绘图
    plot(xt_ori, pred, analy_xtf, error, "2d")


if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    torch.set_default_dtype(dtype)
    torch.manual_seed(1024)
    np.random.seed(1024)

    solve_2d_diffusion_pikan()  
    # solve_2d_advection_pikan()  
    # solve_1d_unsteady_advection_diffusion_pikan()
#
 #
