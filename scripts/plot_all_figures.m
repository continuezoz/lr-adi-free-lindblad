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

% Colorblind-safe Okabe-Ito extended palette
col_free = [0.07, 0.07, 0.07];
col_adi  = [0.00, 0.45, 0.70];
col_lree = [0.84, 0.37, 0.00];
col_trap = [0.80, 0.47, 0.65];
col_mid  = [0.00, 0.62, 0.45];
col_gl2  = [0.90, 0.62, 0.00];
col_lrem = [0.65, 0.08, 0.18];
col_sky  = [0.34, 0.71, 0.91];
col_gray = [0.35, 0.35, 0.35];

make_fig1(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_lrem, col_gray);
make_fig2(res_dir, fig_dir, col_adi, col_sky, col_lree, col_mid, col_trap, col_lrem, col_gray);
make_fig3(res_dir, fig_dir, col_adi, col_lree, col_mid, col_trap, col_gray);
make_fig4(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_lrem);
make_fig5(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_lrem, col_gray);
fprintf('All 5 MATLAB figures exported to %s\n', fig_dir);
end

function s = load_json(path)
s = jsondecode(fileread(path));
end

function style_ax(ax)
set(ax, 'Box', 'on', 'LineWidth', 0.8, 'FontName', 'Times New Roman', ...
    'FontSize', 11, 'TitleFontWeight', 'normal', 'TickDir', 'out', ...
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

function make_fig1(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_lrem, col_gray)
d2a = load_json(fullfile(res_dir, 'exp2a_cavity.json'));
d2b = load_json(fullfile(res_dir, 'exp2b_chain1d.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 7.6, 3.55]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): Thermal cavity trace drift vs tau
ax1 = nexttile(tl, 1);
rows_a = d2a.rows;
if ~iscell(rows_a), rows_a = num2cell(rows_a); end
taus_a = cellfun(@(r) r.tau, rows_a);
adi_d  = max(cellfun(@(r) r.LR_ADI_FREE.max_tr_drift, rows_a), 1e-16);
lree_d = max(cellfun(@(r) r.baselines.LREE.max_tr_drift, rows_a), 1e-16);
trap_d = max(cellfun(@(r) r.baselines.LREE_Trap.max_tr_drift, rows_a), 1e-16);
mid_d  = max(cellfun(@(r) r.baselines.LREE_Mid.max_tr_drift, rows_a), 1e-16);
gl2_d  = max(cellfun(@(r) r.baselines.LREE_GL2.max_tr_drift, rows_a), 1e-16);
lrem_d = max(cellfun(@(r) r.baselines.LREM.max_tr_drift, rows_a), 1e-16);

loglog(ax1, taus_a, adi_d,  '-o',  'Color', col_adi,  'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.8); hold(ax1, 'on');
loglog(ax1, taus_a, lree_d, '--^', 'Color', col_lree, 'LineWidth', 1.35, 'MarkerSize', 5.2);
loglog(ax1, taus_a, trap_d, '-.v', 'Color', col_trap, 'LineWidth', 1.35, 'MarkerSize', 5.2);
loglog(ax1, taus_a, mid_d,  '--d', 'Color', col_mid,  'LineWidth', 1.35, 'MarkerSize', 4.8);
loglog(ax1, taus_a, gl2_d,  '-.p', 'Color', col_gl2,  'LineWidth', 1.35, 'MarkerSize', 5.8);
loglog(ax1, taus_a, lrem_d, '-x',  'Color', col_lrem, 'LineWidth', 1.5,  'MarkerSize', 6.0);
xlabel(ax1, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax1, 'Max pre-norm. trace drift $|s_n - 1|$', 'Interpreter', 'latex');
title(ax1, '(a) Thermal bosonic cavity ($m=64$)', 'Interpreter', 'latex');
ylim(ax1, [3e-6, 20]);
xlim(ax1, [0.0095, 0.52]);
set(ax1, 'XTick', [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4], 'XTickLabel', {'0.0125', '0.025', '0.05', '0.1', '0.2', '0.4'});
style_ax(ax1);

% Panel (b): 1D chain m=256 error vs tau (exact reference)
ax2 = nexttile(tl, 2);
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
lrem_e = cellfun(@(r) r.baselines.LREM.err1, rows_b);

h1 = loglog(ax2, free_t, free_e, ':s',  'Color', col_free, 'MarkerFaceColor', 'w', 'LineWidth', 1.4, 'MarkerSize', 6.8); hold(ax2, 'on');
h2 = loglog(ax2, taus_b, adi_e,  '-o',  'Color', col_adi,  'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.6);
h3 = loglog(ax2, taus_b, lree_e, '--^', 'Color', col_lree, 'LineWidth', 1.35, 'MarkerSize', 5.2);
h4 = loglog(ax2, taus_b, trap_e, '-.v', 'Color', col_trap, 'LineWidth', 1.35, 'MarkerSize', 5.2);
h5 = loglog(ax2, taus_b, mid_e,  '--d', 'Color', col_mid,  'LineWidth', 1.35, 'MarkerSize', 4.8);
h6 = loglog(ax2, taus_b, gl2_e,  '-.p', 'Color', col_gl2,  'LineWidth', 1.35, 'MarkerSize', 5.8);
h7 = loglog(ax2, taus_b, lrem_e, '-x',  'Color', col_lrem, 'LineWidth', 1.5,  'MarkerSize', 6.0);
tau_ref = [0.025, 0.14];
h8 = loglog(ax2, tau_ref, 0.068 * (tau_ref / 0.025), ':', 'Color', col_gray, 'LineWidth', 1.3);
xlabel(ax2, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax2, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax2, '(b) 1D dissipative chain ($m=256$)', 'Interpreter', 'latex');
ylim(ax2, [0.025, 1.4]);
xlim(ax2, [0.019, 0.52]);
set(ax2, 'XTick', [0.025, 0.05, 0.1, 0.2, 0.4], 'XTickLabel', {'0.025', '0.05', '0.1', '0.2', '0.4'});
style_ax(ax2);

lgd = legend(ax2, [h1, h2, h3, h4, h5, h6, h7, h8], ...
    {'FREE', 'LR-ADI-FREE', 'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2', 'LREM', '$O(\tau)$'}, ...
    'NumColumns', 4, 'Interpreter', 'latex', 'FontSize', 9.2, 'Box', 'on');
lgd.Layout.Tile = 'north';

export_fig(fig, fig_dir, 'fig1_cavity_convergence');
end

function make_fig2(res_dir, fig_dir, col_adi, col_sky, col_lree, col_mid, col_trap, col_lrem, col_gray)
d2b = load_json(fullfile(res_dir, 'exp2b_chain1d.json'));
d3  = load_json(fullfile(res_dir, 'exp3_jc_longtime.json'));
d4  = load_json(fullfile(res_dir, 'exp4_ising_regimes.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 7.6, 3.85]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): LU nonzeros (northoutside legend guarantees zero curve occlusion)
ax1 = nexttile(tl, 1);
sc = d2b.scaling; if ~iscell(sc), sc = num2cell(sc); end
cc = d3.cavity_lu_scaling; if ~iscell(cc), cc = num2cell(cc); end
jc = d3.jc_lu_scaling; if ~iscell(jc), jc = num2cell(jc); end
is = d4.ising_nn_lu_scaling; if ~iscell(is), is = num2cell(is); end

is_m = cellfun(@(r) r.m, is);
is_n = cellfun(@(r) r.lu_nnz, is);
if isfield(d4, 'ising_nn_nnz_exponent')
    exp_nnz = d4.ising_nn_nnz_exponent;
else
    pf = polyfit(log(is_m(:)), log(is_n(:)), 1);
    exp_nnz = pf(1);
end
loglog(ax1, is_m, is_n, '-s',  'Color', col_lree, 'LineWidth', 1.6, 'MarkerSize', 5.2, 'DisplayName', 'Ising nn (hypercube)'); hold(ax1, 'on');
loglog(ax1, cellfun(@(r) r.m, jc), cellfun(@(r) r.lu_nnz, jc), '-d',  'Color', col_mid,  'LineWidth', 1.6, 'MarkerSize', 4.8, 'DisplayName', 'Jaynes--Cummings');
loglog(ax1, cellfun(@(r) r.m, sc), cellfun(@(r) r.lu_nnz, sc), '-o',  'Color', col_adi,  'LineWidth', 1.6, 'MarkerSize', 5.2, 'DisplayName', '1D dissipative chain');
loglog(ax1, cellfun(@(r) r.m, cc), cellfun(@(r) r.lu_nnz, cc), '--^', 'Color', col_trap, 'LineWidth', 1.4, 'MarkerSize', 5.2, 'DisplayName', 'Thermal cavity');
mr1 = [256, 4096];
loglog(ax1, mr1, 2.2 * mr1, ':', 'Color', col_gray, 'LineWidth', 1.2, 'DisplayName', '$O(m)$');
mr2 = [128, 2048];
y_anchor = 0.25 * is_n(1) * (128 / is_m(1))^exp_nnz;
loglog(ax1, mr2, y_anchor * (mr2 / 128).^exp_nnz, '--', 'Color', [0.55, 0.55, 0.55], 'LineWidth', 1.1, ...
    'DisplayName', sprintf('$O(m^{%.2f})$', exp_nnz));
xlabel(ax1, 'Hilbert space dimension $m$', 'Interpreter', 'latex');
ylabel(ax1, 'Sparse LU nonzeros $\mathrm{nnz}(L) + \mathrm{nnz}(U)$', 'Interpreter', 'latex');
title(ax1, '(a) Sparse LU fill-in scaling', 'Interpreter', 'latex');
ylim(ax1, [2.5e2, 2e7]);
xlim(ax1, [45, 1.2e4]);
legend(ax1, 'Location', 'northoutside', 'NumColumns', 2, 'Interpreter', 'latex', 'FontSize', 8.8, 'Box', 'on');
style_ax(ax1);

% Panel (b): 1D chain runtime scaling (northoutside legend for zero occlusion)
ax2 = nexttile(tl, 2);
m_ch  = cellfun(@(r) r.m, sc);
t_on  = cellfun(@(r) r.t_online_adi, sc);
t_off = cellfun(@(r) r.t_offline, sc);
t_mid = cellfun(@(r) r.t_online_lree_mid, sc);
t_lrm = cellfun(@(r) r.t_online_lrem, sc);

loglog(ax2, m_ch, t_on,  '-o',  'Color', col_adi,  'MarkerFaceColor', col_adi, 'LineWidth', 1.7, 'MarkerSize', 4.8, 'DisplayName', 'LR-ADI-FREE (online)'); hold(ax2, 'on');
loglog(ax2, m_ch, t_off, '--s', 'Color', col_sky,  'LineWidth', 1.5, 'MarkerSize', 5.2, 'DisplayName', 'LR-ADI-FREE (offline)');
loglog(ax2, m_ch, t_mid, '-.d', 'Color', col_mid,  'LineWidth', 1.4, 'MarkerSize', 4.8, 'DisplayName', 'LREE-Mid (online)');
loglog(ax2, m_ch, t_lrm, '-x',  'Color', col_lrem, 'LineWidth', 1.4, 'MarkerSize', 5.8, 'DisplayName', 'LREM (online)');
m_r = [512, 4096];
y_min_all = min([t_on(:); t_off(:); t_mid(:); t_lrm(:)]);
y_max_all = max([t_on(:); t_off(:); t_mid(:); t_lrm(:)]);
y_r = (0.35 * y_min_all) * (m_r / 512.0);
loglog(ax2, m_r, y_r, ':', 'Color', col_gray, 'LineWidth', 1.2, 'DisplayName', '$O(m)$');
xlabel(ax2, 'Hilbert space dimension $m$', 'Interpreter', 'latex');
ylabel(ax2, 'Wall-clock time (s)', 'Interpreter', 'latex');
title(ax2, '(b) 1D chain runtime scaling ($\tau=0.1$)', 'Interpreter', 'latex');
ylim(ax2, [0.22 * y_min_all, 2.5 * y_max_all]);
xlim(ax2, [190, 1.15e4]);
legend(ax2, 'Location', 'northoutside', 'NumColumns', 2, 'Interpreter', 'latex', 'FontSize', 8.8, 'Box', 'on');
style_ax(ax2);

export_fig(fig, fig_dir, 'fig2_scaling_and_fillin');
end

function make_fig3(res_dir, fig_dir, col_adi, col_lree, col_mid, col_trap, col_gray)
d3 = load_json(fullfile(res_dir, 'exp3_jc_longtime.json'));
h = d3.adi_history;
hr = d3.ref_history;
t = h.t(:);
t_step = t(2:end);

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 7.6, 3.35]);
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): Observables vs exact reference
ax1 = nexttile(tl, 1);
plot(ax1, t, h.n(:), '-',  'Color', col_adi,  'LineWidth', 1.7, 'DisplayName', '$\langle\hat{n}\rangle$'); hold(ax1, 'on');
plot(ax1, hr.t(:), hr.n(:), ':', 'Color', [0.1, 0.1, 0.1], 'LineWidth', 1.4, 'DisplayName', '$\langle\hat{n}\rangle$ exact');
plot(ax1, t, h.sz(:), '-', 'Color', col_lree, 'LineWidth', 1.7, 'DisplayName', '$\langle\sigma_z\rangle$');
plot(ax1, hr.t(:), hr.sz(:), '--', 'Color', col_gray, 'LineWidth', 1.2, 'DisplayName', '$\langle\sigma_z\rangle$ exact');
xlabel(ax1, 'Time $t$', 'Interpreter', 'latex');
ylabel(ax1, 'Expectation value', 'Interpreter', 'latex');
title(ax1, '(a) Observables', 'Interpreter', 'latex');
ylim(ax1, [min([h.sz(:); hr.sz(:)]) - 0.35, max([h.n(:); hr.n(:)]) + 0.65]);
legend(ax1, 'Location', 'northoutside', 'NumColumns', 2, 'Interpreter', 'latex', 'FontSize', 9.2, 'Box', 'on');
style_ax(ax1);

% Panel (b): Rank & pre-compression
ax2 = nexttile(tl, 2);
semilogy(ax2, t_step, h.raw_p(:), '--', 'Color', col_lree, 'LineWidth', 1.6, 'DisplayName', '$2 k_n r_n$'); hold(ax2, 'on');
semilogy(ax2, t_step, h.rW(:), '-', 'Color', col_mid, 'LineWidth', 1.7, 'DisplayName', '$r_{W,n}$');
semilogy(ax2, t, h.rank(:), '-', 'Color', col_adi, 'LineWidth', 1.7, 'DisplayName', '$r_n$');
xlabel(ax2, 'Time $t$', 'Interpreter', 'latex');
ylabel(ax2, 'Columns / rank', 'Interpreter', 'latex');
title(ax2, '(b) Rank \& pre-comp.', 'Interpreter', 'latex');
ylim(ax2, [0.7, max(h.raw_p(:)) * 3.0]);
set(ax2, 'YTick', [1, 10, 100]);
legend(ax2, 'Location', 'northoutside', 'NumColumns', 2, 'Interpreter', 'latex', 'FontSize', 9.2, 'Box', 'on');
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
title(ax3, '(c) Positivity \& trace', 'Interpreter', 'latex');
ylim(ax3, [1e-8, max([max(em), max(dr), d3.eps_cmp]) * 6.0]);
set(ax3, 'YTick', [1e-8, 1e-6, 1e-4]);
legend(ax3, 'Location', 'northoutside', 'NumColumns', 2, 'Interpreter', 'latex', 'FontSize', 9.2, 'Box', 'on');
style_ax(ax3);

export_fig(fig, fig_dir, 'fig3_jc_longtime');
end

function make_fig4(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_lrem)
d4  = load_json(fullfile(res_dir, 'exp4_ising_regimes.json'));
d2b = load_json(fullfile(res_dir, 'exp2b_chain1d.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 7.6, 3.55]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): Stiff Ising gamma=5.0
ax1 = nexttile(tl, 1);
rows_s = d4.regimes.stiff_strong.rows;
if ~iscell(rows_s), rows_s = num2cell(rows_s); end
taus_s = cellfun(@(r) r.tau, rows_s);
h1 = plot(ax1, taus_s, cellfun(@(r) r.FREE.err1, rows_s), ':s', 'Color', col_free, 'MarkerFaceColor', 'w', 'LineWidth', 1.4, 'MarkerSize', 6.8); hold(ax1, 'on');
h2 = plot(ax1, taus_s, cellfun(@(r) r.LR_ADI_FREE.err1, rows_s), '-o', 'Color', col_adi, 'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.6);
h3 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE.err1, rows_s), '--^', 'Color', col_lree, 'LineWidth', 1.35, 'MarkerSize', 5.2);
h4 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE_Trap.err1, rows_s), '-.v', 'Color', col_trap, 'LineWidth', 1.35, 'MarkerSize', 5.2);
h5 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE_Mid.err1, rows_s), '--d', 'Color', col_mid, 'LineWidth', 1.35, 'MarkerSize', 4.8);
h6 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREE_GL2.err1, rows_s), '-.p', 'Color', col_gl2, 'LineWidth', 1.35, 'MarkerSize', 5.8);
h7 = plot(ax1, taus_s, cellfun(@(r) r.baselines.LREM.err1, rows_s), '-x', 'Color', col_lrem, 'LineWidth', 1.5, 'MarkerSize', 6.0);
set(ax1, 'XScale', 'log', 'XTick', sort(taus_s), 'XTickLabel', compose('%.2f', sort(taus_s)));
xlabel(ax1, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax1, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax1, '(a) Stiff Ising chain ($\gamma=5.0,\, m=256$)', 'Interpreter', 'latex');
ylim(ax1, [0.15, 2.2]);
xlim(ax1, [0.038, 0.52]);
style_ax(ax1);

% Panel (b): 1D chain m=2048 accuracy vs online time (with LREM + generous xlim padding)
ax2 = nexttile(tl, 2);
ra = d2b.acc_vs_time_m2048;
if ~iscell(ra), ra = num2cell(ra); end
ta = cellfun(@(r) r.LR_ADI_FREE.time_online, ra);
tlr = cellfun(@(r) r.baselines.LREE.time_online, ra);
ttr = cellfun(@(r) r.baselines.LREE_Trap.time_online, ra);
tmd = cellfun(@(r) r.baselines.LREE_Mid.time_online, ra);
tgl = cellfun(@(r) r.baselines.LREE_GL2.time_online, ra);
trm = cellfun(@(r) r.baselines.LREM.time_online, ra);

loglog(ax2, ta,  cellfun(@(r) r.LR_ADI_FREE.err1, ra), '-o',  'Color', col_adi,  'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.8); hold(ax2, 'on');
loglog(ax2, tlr, cellfun(@(r) r.baselines.LREE.err1, ra), '--^', 'Color', col_lree, 'LineWidth', 1.35, 'MarkerSize', 5.2);
loglog(ax2, ttr, cellfun(@(r) r.baselines.LREE_Trap.err1, ra), '-.v', 'Color', col_trap, 'LineWidth', 1.35, 'MarkerSize', 5.2);
loglog(ax2, tmd, cellfun(@(r) r.baselines.LREE_Mid.err1, ra), '--d', 'Color', col_mid, 'LineWidth', 1.35, 'MarkerSize', 4.8);
loglog(ax2, tgl, cellfun(@(r) r.baselines.LREE_GL2.err1, ra), '-.p', 'Color', col_gl2, 'LineWidth', 1.35, 'MarkerSize', 5.8);
loglog(ax2, trm, cellfun(@(r) r.baselines.LREM.err1, ra), '-x',  'Color', col_lrem, 'LineWidth', 1.5, 'MarkerSize', 6.0);
all_t = [ta(:); tlr(:); ttr(:); tmd(:); tgl(:); trm(:)];
xlim(ax2, [0.65 * min(all_t), 1.6 * max(all_t)]);
ylim(ax2, [0.025, 1.35]);
xlabel(ax2, 'Online wall-clock time (s)', 'Interpreter', 'latex');
ylabel(ax2, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax2, '(b) 1D chain ($m=2048$)', 'Interpreter', 'latex');
style_ax(ax2);

lgd = legend(ax1, [h1, h2, h3, h4, h5, h6, h7], ...
    {'FREE', 'LR-ADI-FREE', 'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2', 'LREM'}, ...
    'NumColumns', 4, 'Interpreter', 'latex', 'FontSize', 9.2, 'Box', 'on');
lgd.Layout.Tile = 'north';

export_fig(fig, fig_dir, 'fig4_ising_regimes');
end

function make_fig5(res_dir, fig_dir, col_free, col_adi, col_lree, col_trap, col_mid, col_gl2, col_lrem, col_gray)
d5 = load_json(fullfile(res_dir, 'exp5_fast_reset_jc.json'));

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1, 1, 7.6, 3.55]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): m=128 convergence (exact reference)
ax1 = nexttile(tl, 1);
r128 = d5.m128.rows;
if ~iscell(r128), r128 = num2cell(r128); end
ts = cellfun(@(r) r.tau, r128);
fm = cellfun(@(r) ~isempty(r.FREE), r128);
am = cellfun(@(r) ~isempty(r.LR_ADI_FREE), r128);

h1 = loglog(ax1, ts(fm), cellfun(@(r) r.FREE.err1, r128(fm)), ':s', 'Color', col_free, 'MarkerFaceColor', 'w', 'LineWidth', 1.4, 'MarkerSize', 6.8); hold(ax1, 'on');
h2 = loglog(ax1, ts(am), cellfun(@(r) r.LR_ADI_FREE.err1, r128(am)), '-o', 'Color', col_adi, 'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.6);
h3 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE.err1, r128), '--^', 'Color', col_lree, 'LineWidth', 1.35, 'MarkerSize', 5.2);
h4 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE_Trap.err1, r128), '-.v', 'Color', col_trap, 'LineWidth', 1.35, 'MarkerSize', 5.2);
h5 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE_Mid.err1, r128), '--d', 'Color', col_mid, 'LineWidth', 1.35, 'MarkerSize', 4.8);
h6 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREE_GL2.err1, r128), '-.p', 'Color', col_gl2, 'LineWidth', 1.35, 'MarkerSize', 5.8);
h7 = loglog(ax1, ts, cellfun(@(r) r.baselines.LREM.err1, r128), '-x', 'Color', col_lrem, 'LineWidth', 1.5, 'MarkerSize', 6.0);
tref = [0.016, 0.22];
h8 = loglog(ax1, tref, 0.0022 * (tref / 0.016), ':', 'Color', col_gray, 'LineWidth', 1.3);
xlabel(ax1, 'Step size $\tau$', 'Interpreter', 'latex');
ylabel(ax1, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax1, '(a) Fast-reset JC ($m=128$)', 'Interpreter', 'latex');
ylim(ax1, [6e-4, 2.5]);
xlim(ax1, [1.4e-3, 0.36]);
style_ax(ax1);

% Panel (b): m=2048 accuracy vs online time (with generous xlim padding so no marker is clipped)
ax2 = nexttile(tl, 2);
m2k = d5.m2048;
ar  = m2k.LR_ADI_FREE;        if ~iscell(ar),  ar  = num2cell(ar);  end
lr  = m2k.baselines.LREE;     if ~iscell(lr),  lr  = num2cell(lr);  end
tr  = m2k.baselines.LREE_Trap;if ~iscell(tr),  tr  = num2cell(tr);  end
mr  = m2k.baselines.LREE_Mid; if ~iscell(mr),  mr  = num2cell(mr);  end
gr  = m2k.baselines.LREE_GL2; if ~iscell(gr),  gr  = num2cell(gr);  end
lrm = m2k.baselines.LREM;     if ~iscell(lrm), lrm = num2cell(lrm); end

ta   = cellfun(@(r) r.time_online, ar);
tlr  = cellfun(@(r) r.time_online, lr);
ttr  = cellfun(@(r) r.time_online, tr);
tmr  = cellfun(@(r) r.time_online, mr);
tgr  = cellfun(@(r) r.time_online, gr);
tlrm = cellfun(@(r) r.time_online, lrm);

loglog(ax2, ta,   cellfun(@(r) r.err1, ar),  '-o',  'Color', col_adi,  'MarkerFaceColor', col_adi, 'LineWidth', 1.8, 'MarkerSize', 4.8); hold(ax2, 'on');
loglog(ax2, tlr,  cellfun(@(r) r.err1, lr),  '--^', 'Color', col_lree, 'LineWidth', 1.35, 'MarkerSize', 5.2);
loglog(ax2, ttr,  cellfun(@(r) r.err1, tr),  '-.v', 'Color', col_trap, 'LineWidth', 1.35, 'MarkerSize', 5.2);
loglog(ax2, tmr,  cellfun(@(r) r.err1, mr),  '--d', 'Color', col_mid,  'LineWidth', 1.35, 'MarkerSize', 4.8);
loglog(ax2, tgr,  cellfun(@(r) r.err1, gr),  '-.p', 'Color', col_gl2,  'LineWidth', 1.35, 'MarkerSize', 5.8);
loglog(ax2, tlrm, cellfun(@(r) r.err1, lrm), '-x',  'Color', col_lrem, 'LineWidth', 1.5,  'MarkerSize', 6.0);
all_t = [ta(:); tlr(:); ttr(:); tmr(:); tgr(:); tlrm(:)];
xlim(ax2, [0.65 * min(all_t), 1.8 * max(all_t)]);
ylim(ax2, [6e-4, 2.5]);
xlabel(ax2, 'Online wall-clock time (s)', 'Interpreter', 'latex');
ylabel(ax2, 'Relative Schatten-1 error', 'Interpreter', 'latex');
title(ax2, '(b) Fast-reset JC ($m=2048$)', 'Interpreter', 'latex');
style_ax(ax2);

lgd = legend(ax1, [h1, h2, h3, h4, h5, h6, h7, h8], ...
    {'FREE', 'LR-ADI-FREE', 'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2', 'LREM', '$O(\tau)$'}, ...
    'NumColumns', 4, 'Interpreter', 'latex', 'FontSize', 9.2, 'Box', 'on');
lgd.Layout.Tile = 'north';

export_fig(fig, fig_dir, 'fig5_fast_reset_jc');
end
