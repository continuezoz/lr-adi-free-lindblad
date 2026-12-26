function plot_all_figures(fig_dir)
%PLOT_ALL_FIGURES Export all 5 publication-ready vector PDF + 300-dpi PNG figures.
%   Reads JSON outputs from results/ and writes to fig_dir (default: figures/).
%   Example:
%     plot_all_figures               % writes to <repo>/figures/
%     plot_all_figures('../figures') % writes to manuscript figures/ folder

scripts_dir = fileparts(mfilename('fullpath'));
root = fileparts(scripts_dir);
res_dir = fullfile(root, 'results');
if nargin < 1 || isempty(fig_dir)
    fig_dir = fullfile(root, 'figures');
end
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

% Okabe-Ito colorblind-safe palette
col_free = [0.07, 0.07, 0.07];
col_adi  = [0.00, 0.45, 0.70];
col_lree = [0.84, 0.37, 0.00];
col_trap = [0.80, 0.47, 0.65];
col_mid  = [0.00, 0.62, 0.45];
col_gl2  = [0.90, 0.62, 0.00];
col_sky  = [0.34, 0.71, 0.91];
col_gray = [0.35, 0.35, 0.35];

make_fig1(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_gray);
make_fig2(res_dir, fig_dir, col_adi, col_sky, col_lree, col_mid, col_trap, col_gray);
make_fig3(res_dir, fig_dir, col_adi, col_lree, col_mid, col_trap, col_gray);
make_fig4(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2);
make_fig5(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_gray);
fprintf('All 5 MATLAB figures exported to %s\n', fig_dir);
end

function s = load_json(path)
s = jsondecode(fileread(path));
end

function style_ax(ax)
set(ax, 'Box', 'on', 'LineWidth', 0.8, 'FontName', 'Times New Roman', ...
    'FontSize', 9, 'TitleFontWeight', 'normal', 'TickDir', 'out', ...
    'XGrid', 'on', 'YGrid', 'on', 'XMinorGrid', 'on', 'YMinorGrid', 'on', ...
    'GridAlpha', 0.22, 'MinorGridAlpha', 0.12, 'Layer', 'top');
end

function export_fig(fig, fig_dir, stem)
pdf_path = fullfile(fig_dir, [stem, '.pdf']);
png_path = fullfile(fig_dir, [stem, '.png']);
exportgraphics(fig, pdf_path, 'ContentType', 'vector');
exportgraphics(fig, png_path, 'Resolution', 300);
close(fig);
fprintf('  Saved %s.{pdf,png}\n', stem);
end

function make_fig1(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_gray)
d2a = load_json(fullfile(res_dir, 'exp2a_cavity.json'));
d2b = load_json(fullfile(res_dir, 'exp2b_chain1d.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 9.6, 3.85]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): 1D chain m=256 error vs tau
ax1 = nexttile(tl, 1);
rows_b = d2b.convergence_m256;
if ~iscell(rows_b), rows_b = num2cell(rows_b); end
taus_b = cellfun(@(r) r.tau, rows_b);
f_mask = cellfun(@(r) ~isempty(r.FREE), rows_b);
free_t = taus_b(f_mask);
free_e = cellfun(@(r) r.FREE.err1, rows_b(f_mask));
adi_e  = cellfun(@(r) r.LR_ADI_FREE.err1, rows_b);
lree_e = cellfun(@(r) r.baselines.LREE.err1, rows_b);
trap_e = cellfun(@(r) r.baselines.LREE_Trap.err1, rows_b);
mid_e  = cellfun(@(r) r.baselines.LREE_Mid.err1, rows_b);
gl2_e  = cellfun(@(r) r.baselines.LREE_GL2.err1, rows_b);

h1 = loglog(ax1, free_t, free_e, ':s', 'Color', col_free, 'MarkerFaceColor', 'w', 'LineWidth', 1.5, 'MarkerSize', 7.0, 'DisplayName', 'FREE'); hold(ax1, 'on');
h2 = loglog(ax1, taus_b, adi_e,  '-o', 'Color', col_adi,  'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.8, 'DisplayName', 'LR-ADI-FREE');
h3 = loglog(ax1, taus_b, lree_e, '--^', 'Color', col_lree, 'LineWidth', 1.4, 'MarkerSize', 5.5, 'DisplayName', 'LREE');
h4 = loglog(ax1, taus_b, trap_e, '-.v', 'Color', col_trap, 'LineWidth', 1.4, 'MarkerSize', 5.5, 'DisplayName', 'LREE-Trap');
h5 = loglog(ax1, taus_b, mid_e,  '--d', 'Color', col_mid,  'LineWidth', 1.4, 'MarkerSize', 5.0, 'DisplayName', 'LREE-Mid');
h6 = loglog(ax1, taus_b, gl2_e,  '-.p', 'Color', col_gl2,  'LineWidth', 1.4, 'MarkerSize', 6.0, 'DisplayName', 'LREE-GL2');
tau_ref = [0.025, 0.12];
h7 = loglog(ax1, tau_ref, 0.09 * (tau_ref / 0.025), ':', 'Color', col_gray, 'LineWidth', 1.3, 'DisplayName', '$O(\tau)$');
xlabel(ax1, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax1, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax1, '(a) 1D dissipative chain ($m=256$)', 'Interpreter', 'latex');
ylim(ax1, [0.06, 1.3]);
xlim(ax1, [0.02, 0.5]);
style_ax(ax1);

% Panel (b): Thermal cavity trace drift vs tau
ax2 = nexttile(tl, 2);
rows_a = d2a.rows;
if ~iscell(rows_a), rows_a = num2cell(rows_a); end
taus_a = cellfun(@(r) r.tau, rows_a);
adi_d  = max(cellfun(@(r) r.LR_ADI_FREE.max_tr_drift, rows_a), 1e-16);
lree_d = max(cellfun(@(r) r.baselines.LREE.max_tr_drift, rows_a), 1e-16);
trap_d = max(cellfun(@(r) r.baselines.LREE_Trap.max_tr_drift, rows_a), 1e-16);
mid_d  = max(cellfun(@(r) r.baselines.LREE_Mid.max_tr_drift, rows_a), 1e-16);
gl2_d  = max(cellfun(@(r) r.baselines.LREE_GL2.max_tr_drift, rows_a), 1e-16);

loglog(ax2, taus_a, adi_d,  '-o', 'Color', col_adi,  'LineWidth', 1.9, 'MarkerSize', 5.8); hold(ax2, 'on');
loglog(ax2, taus_a, lree_d, '--^', 'Color', col_lree, 'LineWidth', 1.4, 'MarkerSize', 5.5);
loglog(ax2, taus_a, trap_d, '-.v', 'Color', col_trap, 'LineWidth', 1.4, 'MarkerSize', 5.5);
loglog(ax2, taus_a, mid_d,  '--d', 'Color', col_mid,  'LineWidth', 1.4, 'MarkerSize', 5.0);
loglog(ax2, taus_a, gl2_d,  '-.p', 'Color', col_gl2,  'LineWidth', 1.4, 'MarkerSize', 6.0);
xlabel(ax2, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax2, 'Max pre-norm. trace drift $|s_n - 1|$', 'Interpreter', 'latex');
title(ax2, '(b) Thermal bosonic cavity ($m=64$)', 'Interpreter', 'latex');
ylim(ax2, [1e-6, 20]);
xlim(ax2, [0.01, 0.5]);
style_ax(ax2);

lgd = legend(ax1, [h1, h2, h3, h4, h5, h6, h7], ...
    {'FREE', 'LR-ADI-FREE', 'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2', '$O(\tau)$'}, ...
    'Orientation', 'horizontal', 'Interpreter', 'latex', 'FontSize', 8.5, 'Box', 'on');
lgd.Layout.Tile = 'north';

export_fig(fig, fig_dir, 'fig1_cavity_convergence');
end

function make_fig2(res_dir, fig_dir, col_adi, col_sky, col_lree, col_mid, col_trap, col_gray)
d2b = load_json(fullfile(res_dir, 'exp2b_chain1d.json'));
d3  = load_json(fullfile(res_dir, 'exp3_jc_longtime.json'));
d4  = load_json(fullfile(res_dir, 'exp4_ising_regimes.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 9.6, 3.7]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): LU nonzeros
ax1 = nexttile(tl, 1);
sc = d2b.scaling; if ~iscell(sc), sc = num2cell(sc); end
cc = d3.cavity_lu_scaling; if ~iscell(cc), cc = num2cell(cc); end
jc = d3.jc_lu_scaling; if ~iscell(jc), jc = num2cell(jc); end
is = d4.ising_nn_lu_scaling; if ~iscell(is), is = num2cell(is); end

loglog(ax1, cellfun(@(r) r.m, is), cellfun(@(r) r.lu_nnz, is), '-s', 'Color', col_lree, 'LineWidth', 1.6, 'MarkerSize', 5.5, 'DisplayName', 'Ising nn (hypercube)'); hold(ax1, 'on');
loglog(ax1, cellfun(@(r) r.m, jc), cellfun(@(r) r.lu_nnz, jc), '-d', 'Color', col_mid,  'LineWidth', 1.6, 'MarkerSize', 5.0, 'DisplayName', 'Jaynes-Cummings');
loglog(ax1, cellfun(@(r) r.m, sc), cellfun(@(r) r.lu_nnz, sc), '-o', 'Color', col_adi,  'LineWidth', 1.6, 'MarkerSize', 5.5, 'DisplayName', '1D dissipative chain');
loglog(ax1, cellfun(@(r) r.m, cc), cellfun(@(r) r.lu_nnz, cc), '--^', 'Color', col_trap, 'LineWidth', 1.5, 'MarkerSize', 5.5, 'DisplayName', 'Thermal cavity');
mr1 = [256, 4096];
loglog(ax1, mr1, 2.2 * mr1, ':', 'Color', col_gray, 'LineWidth', 1.2, 'DisplayName', '$O(m)$');
mr2 = [128, 2048];
loglog(ax1, mr2, 0.22 * (mr2.^1.98), '--', 'Color', [0.55, 0.55, 0.55], 'LineWidth', 1.1, 'DisplayName', '$O(m^{1.98})$');
xlabel(ax1, 'Hilbert space dimension $m$', 'Interpreter', 'latex');
ylabel(ax1, 'Sparse LU nonzeros $\mathrm{nnz}(L+U)$', 'Interpreter', 'latex');
title(ax1, '(a) Sparse LU fill-in scaling', 'Interpreter', 'latex');
ylim(ax1, [2e2, 2e7]);
legend(ax1, 'Location', 'northwest', 'Interpreter', 'latex', 'FontSize', 7.8, 'Box', 'on');
style_ax(ax1);

% Panel (b): 1D chain runtime scaling
ax2 = nexttile(tl, 2);
m_ch = cellfun(@(r) r.m, sc);
t_on = cellfun(@(r) r.t_online_adi, sc);
t_off = cellfun(@(r) r.t_offline, sc);
t_mid = cellfun(@(r) r.t_online_lree_mid, sc);

loglog(ax2, m_ch, t_on,  '-o', 'Color', col_adi, 'LineWidth', 1.7, 'MarkerSize', 5.5, 'DisplayName', 'LR-ADI-FREE (online)'); hold(ax2, 'on');
loglog(ax2, m_ch, t_off, '--s', 'Color', col_sky, 'LineWidth', 1.6, 'MarkerSize', 5.5, 'DisplayName', 'LR-ADI-FREE (offline LU)');
loglog(ax2, m_ch, t_mid, '-.d', 'Color', col_mid, 'LineWidth', 1.5, 'MarkerSize', 5.0, 'DisplayName', 'LREE-Mid (online)');
m_r = [512, 4096];
y_min_all = min([t_on(:); t_off(:); t_mid(:)]);
y_max_all = max([t_on(:); t_off(:); t_mid(:)]);
y_r = (0.35 * y_min_all) * (m_r / 512.0);
loglog(ax2, m_r, y_r, ':', 'Color', col_gray, 'LineWidth', 1.2, 'DisplayName', '$O(m)$');
xlabel(ax2, 'Hilbert space dimension $m$', 'Interpreter', 'latex');
ylabel(ax2, 'Wall-clock time (s)', 'Interpreter', 'latex');
title(ax2, '(b) 1D chain runtime scaling ($\tau=0.1$)', 'Interpreter', 'latex');
ylim(ax2, [0.18 * y_min_all, 4.5 * y_max_all]);
legend(ax2, 'Location', 'northwest', 'Interpreter', 'latex', 'FontSize', 7.8, 'Box', 'on');
style_ax(ax2);

export_fig(fig, fig_dir, 'fig2_scaling_and_fillin');
end

function make_fig3(res_dir, fig_dir, col_adi, col_lree, col_mid, col_trap, col_gray)
d3 = load_json(fullfile(res_dir, 'exp3_jc_longtime.json'));
h = d3.adi_history;
hr = d3.ref_history;
t = h.t(:);
t_step = t(2:end);

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 11.4, 3.65]);
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): Observables
ax1 = nexttile(tl, 1);
plot(ax1, t, h.n(:), '-', 'Color', col_adi, 'LineWidth', 1.7, 'DisplayName', '$\langle\hat{n}\rangle$ (LR-ADI-FREE)'); hold(ax1, 'on');
plot(ax1, hr.t(:), hr.n(:), ':', 'Color', [0.1, 0.1, 0.1], 'LineWidth', 1.4, 'DisplayName', '$\langle\hat{n}\rangle$ (ref)');
plot(ax1, t, h.sz(:), '-', 'Color', col_lree, 'LineWidth', 1.7, 'DisplayName', '$\langle\sigma_z\rangle$ (LR-ADI-FREE)');
plot(ax1, hr.t(:), hr.sz(:), '--', 'Color', col_gray, 'LineWidth', 1.2, 'DisplayName', '$\langle\sigma_z\rangle$ (ref)');
xlabel(ax1, 'Time $t$', 'Interpreter', 'latex');
ylabel(ax1, 'Expectation value', 'Interpreter', 'latex');
title(ax1, '(a) Long-time observables', 'Interpreter', 'latex');
ylim(ax1, [min([h.sz(:); hr.sz(:)]) - 0.35, max([h.n(:); hr.n(:)]) + 0.65]);
legend(ax1, 'Location', 'northoutside', 'NumColumns', 2, 'Interpreter', 'latex', 'FontSize', 7.3, 'Box', 'on');
style_ax(ax1);

% Panel (b): Rank & pre-compression
ax2 = nexttile(tl, 2);
semilogy(ax2, t_step, h.raw_p(:), '--', 'Color', col_lree, 'LineWidth', 1.6, 'DisplayName', '$2 k_n r_n$ (raw)'); hold(ax2, 'on');
semilogy(ax2, t_step, h.rW(:), '-', 'Color', col_mid, 'LineWidth', 1.7, 'DisplayName', '$r_{W,n}$ (pre-comp.)');
semilogy(ax2, t, h.rank(:), '-', 'Color', col_adi, 'LineWidth', 1.7, 'DisplayName', '$r_n$ (state)');
xlabel(ax2, 'Time $t$', 'Interpreter', 'latex');
ylabel(ax2, 'Columns / rank', 'Interpreter', 'latex');
title(ax2, '(b) Rank and pre-compression', 'Interpreter', 'latex');
ylim(ax2, [0.7, max(h.raw_p(:)) * 3.0]);
legend(ax2, 'Location', 'northoutside', 'NumColumns', 2, 'Interpreter', 'latex', 'FontSize', 7.3, 'Box', 'on');
style_ax(ax2);

% Panel (c): Positivity & trace drift
ax3 = nexttile(tl, 3);
em = max(h.Em(:), 1e-16);
dr = max(h.tr_drift(:), 1e-16);
semilogy(ax3, t_step, dr, '-', 'Color', col_trap, 'LineWidth', 1.5, 'DisplayName', '$|s_n - 1|$'); hold(ax3, 'on');
semilogy(ax3, t_step, em, '-', 'Color', col_adi, 'LineWidth', 1.6, 'DisplayName', '$E_{-,n}$');
yline(ax3, d3.eps_cmp, ':', 'Color', [0.1, 0.1, 0.1], 'LineWidth', 1.3, 'DisplayName', '$\varepsilon_{\mathrm{cmp}}$');
xlabel(ax3, 'Time $t$', 'Interpreter', 'latex');
ylabel(ax3, 'Diagnostic magnitude', 'Interpreter', 'latex');
title(ax3, '(c) Positivity and trace control', 'Interpreter', 'latex');
em_pos = em(em > 1e-15);
if isempty(em_pos), y_lo = 1e-9; else, y_lo = max(min([min(em_pos), min(dr)]) * 0.25, 1e-9); end
ylim(ax3, [y_lo, max([max(em), max(dr), d3.eps_cmp]) * 6.0]);
legend(ax3, 'Location', 'northoutside', 'NumColumns', 3, 'Interpreter', 'latex', 'FontSize', 7.3, 'Box', 'on');
style_ax(ax3);

export_fig(fig, fig_dir, 'fig3_jc_longtime');
end

function make_fig4(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2)
d4  = load_json(fullfile(res_dir, 'exp4_ising_regimes.json'));
d2b = load_json(fullfile(res_dir, 'exp2b_chain1d.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 9.6, 3.85]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): Stiff Ising gamma=5.0
ax1 = nexttile(tl, 1);
rows_s = d4.regimes.stiff_strong.rows;
if ~iscell(rows_s), rows_s = num2cell(rows_s); end
taus_s = cellfun(@(r) r.tau, rows_s);
h1 = plot(ax1, taus_s, cellfun(@(r) r.FREE.err1, rows_s), ':s', 'Color', col_free, 'MarkerFaceColor', 'w', 'LineWidth', 1.5, 'MarkerSize', 7.0); hold(ax1, 'on');
h2 = plot(ax1, taus_s, cellfun(@(r) r.LR_ADI_FREE.err1, rows_s), '-o', 'Color', col_adi, 'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.8);
h3 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE.err1, rows_s), '--^', 'Color', col_lree, 'LineWidth', 1.4, 'MarkerSize', 5.5);
h4 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE_Trap.err1, rows_s), '-.v', 'Color', col_trap, 'LineWidth', 1.4, 'MarkerSize', 5.5);
h5 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE_Mid.err1, rows_s), '--d', 'Color', col_mid, 'LineWidth', 1.4, 'MarkerSize', 5.0);
h6 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE_GL2.err1, rows_s), '-.p', 'Color', col_gl2, 'LineWidth', 1.4, 'MarkerSize', 6.0);
set(ax1, 'XScale', 'log', 'XTick', sort(taus_s), 'XTickLabel', compose('%.2f', sort(taus_s)));
xlabel(ax1, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax1, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax1, '(a) Stiff Ising chain ($\gamma=5.0,\, m=256$)', 'Interpreter', 'latex');
ylim(ax1, [0.15, 2.3]);
xlim(ax1, [0.04, 0.48]);
style_ax(ax1);

% Panel (b): 1D chain m=2048 accuracy vs online time
ax2 = nexttile(tl, 2);
ra = d2b.acc_vs_time_m2048;
if ~iscell(ra), ra = num2cell(ra); end
loglog(ax2, cellfun(@(r) r.LR_ADI_FREE.time_online, ra), cellfun(@(r) r.LR_ADI_FREE.err1, ra), '-o', 'Color', col_adi, 'LineWidth', 1.9, 'MarkerSize', 5.8); hold(ax2, 'on');
loglog(ax2, cellfun(@(r) r.baselines.LREE.time_online, ra), cellfun(@(r) r.baselines.LREE.err1, ra), '--^', 'Color', col_lree, 'LineWidth', 1.4, 'MarkerSize', 5.5);
loglog(ax2, cellfun(@(r) r.baselines.LREE_Trap.time_online, ra), cellfun(@(r) r.baselines.LREE_Trap.err1, ra), '-.v', 'Color', col_trap, 'LineWidth', 1.4, 'MarkerSize', 5.5);
loglog(ax2, cellfun(@(r) r.baselines.LREE_Mid.time_online, ra), cellfun(@(r) r.baselines.LREE_Mid.err1, ra), '--d', 'Color', col_mid, 'LineWidth', 1.4, 'MarkerSize', 5.0);
loglog(ax2, cellfun(@(r) r.baselines.LREE_GL2.time_online, ra), cellfun(@(r) r.baselines.LREE_GL2.err1, ra), '-.p', 'Color', col_gl2, 'LineWidth', 1.4, 'MarkerSize', 6.0);
xlabel(ax2, 'Online wall-clock time (s)', 'Interpreter', 'latex');
ylabel(ax2, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax2, '(b) Accuracy vs. time (1D chain, $m=2048$)', 'Interpreter', 'latex');
ylim(ax2, [0.06, 1.3]);
style_ax(ax2);

lgd = legend(ax1, [h1, h2, h3, h4, h5, h6], ...
    {'FREE', 'LR-ADI-FREE', 'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2'}, ...
    'Orientation', 'horizontal', 'Interpreter', 'latex', 'FontSize', 8.5, 'Box', 'on');
lgd.Layout.Tile = 'north';

export_fig(fig, fig_dir, 'fig4_ising_regimes');
end

function make_fig5(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_gray)
d5 = load_json(fullfile(res_dir, 'exp5_fast_reset_jc.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 9.6, 3.85]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): m=128 convergence
ax1 = nexttile(tl, 1);
r128 = d5.m128.rows;
if ~iscell(r128), r128 = num2cell(r128); end
ts = cellfun(@(r) r.tau, r128);
fm = cellfun(@(r) ~isempty(r.FREE), r128);
am = cellfun(@(r) ~isempty(r.LR_ADI_FREE), r128);

h1 = loglog(ax1, ts(fm), cellfun(@(r) r.FREE.err1, r128(fm)), ':s', 'Color', col_free, 'MarkerFaceColor', 'w', 'LineWidth', 1.5, 'MarkerSize', 7.0); hold(ax1, 'on');
h2 = loglog(ax1, ts(am), cellfun(@(r) r.LR_ADI_FREE.err1, r128(am)), '-o', 'Color', col_adi, 'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.8);
h3 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE.err1, r128), '--^', 'Color', col_lree, 'LineWidth', 1.4, 'MarkerSize', 5.5);
h4 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE_Trap.err1, r128), '-.v', 'Color', col_trap, 'LineWidth', 1.4, 'MarkerSize', 5.5);
h5 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE_Mid.err1, r128), '--d', 'Color', col_mid, 'LineWidth', 1.4, 'MarkerSize', 5.0);
h6 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE_GL2.err1, r128), '-.p', 'Color', col_gl2, 'LineWidth', 1.4, 'MarkerSize', 6.0);
tref = [0.016, 0.22];
h7 = loglog(ax1, tref, 0.0022 * (tref / 0.016), ':', 'Color', col_gray, 'LineWidth', 1.3);
xlabel(ax1, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax1, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax1, '(a) Fast-reset JC convergence ($m=128$)', 'Interpreter', 'latex');
ylim(ax1, [5e-4, 2.5]);
xlim(ax1, [1.5e-3, 0.35]);
style_ax(ax1);

% Panel (b): m=2048 accuracy vs online time
ax2 = nexttile(tl, 2);
m2k = d5.m2048;
ar = m2k.LR_ADI_FREE; if ~iscell(ar), ar = num2cell(ar); end
lr = m2k.baselines.LREE; if ~iscell(lr), lr = num2cell(lr); end
tr = m2k.baselines.LREE_Trap; if ~iscell(tr), tr = num2cell(tr); end
mr = m2k.baselines.LREE_Mid; if ~iscell(mr), mr = num2cell(mr); end
gr = m2k.baselines.LREE_GL2; if ~iscell(gr), gr = num2cell(gr); end

loglog(ax2, cellfun(@(r) r.time_online, ar), cellfun(@(r) r.err1, ar), '-o', 'Color', col_adi, 'LineWidth', 1.9, 'MarkerSize', 5.8); hold(ax2, 'on');
loglog(ax2, cellfun(@(r) r.time_online, lr), cellfun(@(r) r.err1, lr), '--^', 'Color', col_lree, 'LineWidth', 1.4, 'MarkerSize', 5.5);
loglog(ax2, cellfun(@(r) r.time_online, tr), cellfun(@(r) r.err1, tr), '-.v', 'Color', col_trap, 'LineWidth', 1.4, 'MarkerSize', 5.5);
loglog(ax2, cellfun(@(r) r.time_online, mr), cellfun(@(r) r.err1, mr), '--d', 'Color', col_mid, 'LineWidth', 1.4, 'MarkerSize', 5.0);
loglog(ax2, cellfun(@(r) r.time_online, gr), cellfun(@(r) r.err1, gr), '-.p', 'Color', col_gl2, 'LineWidth', 1.4, 'MarkerSize', 6.0);
xlabel(ax2, 'Online wall-clock time (s)', 'Interpreter', 'latex');
ylabel(ax2, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax2, '(b) Accuracy vs. time (fast-reset JC, $m=2048$)', 'Interpreter', 'latex');
ylim(ax2, [5e-4, 2.5]);
style_ax(ax2);

lgd = legend(ax1, [h1, h2, h3, h4, h5, h6, h7], ...
    {'FREE', 'LR-ADI-FREE', 'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2', '$O(\tau)$'}, ...
    'Orientation', 'horizontal', 'Interpreter', 'latex', 'FontSize', 8.5, 'Box', 'on');
lgd.Layout.Tile = 'north';

export_fig(fig, fig_dir, 'fig5_fast_reset_jc');
end
